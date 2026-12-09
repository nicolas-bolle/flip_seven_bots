"""Rating calculations: online Elo updates and an order-independent Bradley-Terry fit."""

from collections.abc import Sequence
from itertools import combinations
from math import exp, log
from statistics import NormalDist

import numpy as np

DEFAULT_K_FACTOR = 32.0
DEFAULT_K_HALF_LIFE = 50.0
DEFAULT_INITIAL_RATING = 1500.0
DEFAULT_CONFIDENCE = 0.95
DEFAULT_BRADLEY_TERRY_PRIOR = 0.5

ELO_SCALE = 400 / log(10)
"""Elo points per unit of natural-log strength: a 400-point gap means 10:1 odds."""


def _pairwise_score(place: int, other: int) -> float:
    return 1.0 if place < other else 0.5 if place == other else 0.0


def _validate_confidence(confidence: float) -> None:
    if not 0 < confidence < 1:
        raise ValueError('confidence must be between 0 and 1 (exclusive)')


def elo_update(
    ratings: Sequence[float],
    places: Sequence[int],
    *,
    k_factor: float | Sequence[float] = DEFAULT_K_FACTOR,
) -> list[float]:
    """Return new ratings after one game, treating it as every pairwise match.

    For each pair of players the better place wins and equal places draw. A
    player's change is their K-factor divided by ``n - 1``, times the sum over
    opponents of actual minus expected result, so two players get standard Elo.
    ``k_factor`` may give one value per player; with a single value the total
    rating is unchanged.
    """
    if len(ratings) != len(places):
        raise ValueError('ratings and places must have the same length')
    if len(ratings) < 2:
        raise ValueError('a rated game needs at least two players')
    factors = (
        [k_factor] * len(ratings)
        if isinstance(k_factor, int | float)
        else list(k_factor)
    )
    if len(factors) != len(ratings):
        raise ValueError('give one K-factor per player')
    deltas = [0.0] * len(ratings)
    for i, j in combinations(range(len(ratings)), 2):
        gap = (ratings[i] - ratings[j]) / ELO_SCALE
        odds = exp(-abs(gap))
        expected = (1.0 if gap >= 0 else odds) / (1 + odds)
        actual = _pairwise_score(places[i], places[j])
        deltas[i] += actual - expected
        deltas[j] -= actual - expected
    return [
        rating + factor / (len(ratings) - 1) * delta
        for rating, factor, delta in zip(ratings, factors, deltas)
    ]


def fit_bradley_terry(
    wins: np.ndarray,
    *,
    prior: float = DEFAULT_BRADLEY_TERRY_PRIOR,
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> np.ndarray:
    """Fit Elo-scale ratings (mean zero) to a matrix of pairwise results.

    ``wins[i, j]`` is how often player ``i`` beat ``j``, with draws counting a
    half to each. This is the model Elo assumes, fitted to all results at once
    by maximum likelihood (Newton's method). ``prior`` adds that many wins each
    way to every pair, like one drawn game per pair at the default, which keeps
    ratings finite when a player always wins or always loses.
    """
    wins = _with_prior(wins, prior)
    strength = np.zeros(len(wins))
    for _ in range(max_iterations):
        likelihood, gradient, information = _likelihood(strength, wins)
        step = np.linalg.pinv(information) @ gradient
        # Halve overlong steps so the likelihood never decreases.
        while (
            _likelihood(strength + step, wins)[0] < likelihood
            and np.abs(step).max() > tolerance
        ):
            step /= 2
        strength += step
        strength -= strength.mean()
        if np.abs(step).max() < tolerance:
            break
    return ELO_SCALE * strength


def _with_prior(wins: np.ndarray, prior: float) -> np.ndarray:
    return np.asarray(wins, dtype=float) + prior * (1 - np.eye(len(wins)))


def _likelihood(
    strength: np.ndarray, wins: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Log-likelihood of natural-log strengths, its gradient, and the information matrix.

    The information matrix is the negative Hessian; it is singular along equal
    shifts of every strength, which leave the likelihood unchanged.
    """
    gaps = strength[:, None] - strength[None, :]
    win_chance = 1 / (1 + np.exp(-gaps))
    games = wins + wins.T
    likelihood = -(wins * np.logaddexp(0, -gaps)).sum()
    gradient = (wins - games * win_chance).sum(axis=1)
    variance = games * win_chance * (1 - win_chance)
    np.fill_diagonal(variance, 0)
    return likelihood, gradient, np.diag(variance.sum(axis=1)) - variance


class PairwiseResults:
    """Pairwise outcomes grouped into independent units, for fitting with intervals.

    Each unit (a game) adds its pairwise results. Results within a unit may be
    correlated, but units are assumed independent of each other.
    """

    def __init__(self, players: Sequence[str]) -> None:
        self.players = list(players)
        self._index = {name: index for index, name in enumerate(self.players)}
        self._cells: list[int] = []
        self._scores: list[float] = []
        self._units: list[int] = []
        self._unit_ids: dict[object, int] = {}

    @property
    def unit_count(self) -> int:
        return len(self._unit_ids)

    def add(self, unit: object, players: Sequence[str], places: Sequence[int]) -> None:
        """Record every pair in one game; games with the same ``unit`` are grouped.

        Each seated player must be registered, appear once and have one place.
        """
        if len(players) != len(places):
            raise ValueError('players and places must have the same length')
        indices = [self._index[name] for name in players]
        if len(set(indices)) != len(indices):
            raise ValueError('a player cannot appear twice in the same game')
        unit_index = self._unit_ids.setdefault(unit, len(self._unit_ids))
        size = len(self.players)
        for (a, place), (b, other) in combinations(zip(indices, places), 2):
            score = _pairwise_score(place, other)
            self._cells += [a * size + b, b * size + a]
            self._scores += [score, 1 - score]
            self._units += [unit_index, unit_index]

    def wins(self) -> np.ndarray:
        """The win matrix: ``wins[i, j]`` is how often ``i`` beat ``j``, draws counting half."""
        size = len(self.players)
        flat = np.bincount(
            np.asarray(self._cells, dtype=int),
            np.asarray(self._scores),
            minlength=size * size,
        )
        return flat.reshape(size, size)

    def fit(
        self,
        *,
        confidence: float = DEFAULT_CONFIDENCE,
        prior: float = DEFAULT_BRADLEY_TERRY_PRIOR,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return Bradley-Terry ratings (mean zero) with lower and upper interval bounds.

        Intervals use the diagonal of ``fit_with_covariance`` (see
        ``rating_intervals``). They are ``NaN`` with fewer than two units.
        ``confidence`` must be in (0, 1).
        """
        _validate_confidence(confidence)
        rating, covariance = self.fit_with_covariance(prior=prior)
        return rating, *rating_intervals(rating, covariance, confidence=confidence)

    def fit_with_covariance(
        self, *, prior: float = DEFAULT_BRADLEY_TERRY_PRIOR
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return Bradley-Terry ratings (mean zero) and their covariance matrix.

        The covariance is on the Elo scale and cluster-robust (sandwich), which
        allows for correlated results within a unit. Ratings are centred, so
        they are usually negatively correlated; use ``rating_differences`` to
        compare two players rather than combining their separate intervals.
        It is all ``NaN`` with fewer than two units.
        """
        wins = self.wins()
        rating = fit_bradley_terry(wins, prior=prior)
        units = self.unit_count
        if units < 2:
            return rating, np.full((len(self.players),) * 2, np.nan)
        strength = rating / ELO_SCALE
        _, _, information = _likelihood(strength, _with_prior(wins, prior))
        bread = np.linalg.pinv(information)
        rows, columns = np.divmod(np.asarray(self._cells, dtype=int), len(strength))
        gaps = strength[rows] - strength[columns]
        # Each unit's contribution to the log-likelihood gradient.
        slopes = np.asarray(self._scores) / (1 + np.exp(gaps))
        unit_index = np.asarray(self._units, dtype=int)
        unit_gradients = np.zeros((units, len(strength)))
        np.add.at(unit_gradients, (unit_index, rows), slopes)
        np.add.at(unit_gradients, (unit_index, columns), -slopes)
        meat = unit_gradients.T @ unit_gradients * units / (units - 1)
        return rating, ELO_SCALE**2 * bread @ meat @ bread


def rating_intervals(
    rating: np.ndarray,
    covariance: np.ndarray,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return lower and upper bounds for each rating, by a normal approximation.

    These bound each rating relative to the players' mean. To compare two
    players, use ``rating_differences`` instead of checking for overlap.
    """
    _validate_confidence(confidence)
    margin = _margin(np.diag(covariance), confidence)
    return rating - margin, rating + margin


def rating_differences(
    rating: np.ndarray,
    covariance: np.ndarray,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return matrices of ``rating[i] - rating[j]`` with lower and upper interval bounds.

    Each interval uses the variance of the difference itself,
    ``covariance[i, i] + covariance[j, j] - 2 * covariance[i, j]``, so it
    accounts for the correlation between the two ratings. The diagonal is zero.
    """
    _validate_confidence(confidence)
    difference = rating[:, None] - rating[None, :]
    variance = np.diag(covariance)
    margin = _margin(variance[:, None] + variance[None, :] - 2 * covariance, confidence)
    return difference, difference - margin, difference + margin


def _margin(variance: np.ndarray, confidence: float) -> np.ndarray:
    # Rounding can leave tiny negative variances, e.g. for a self-difference.
    error = np.sqrt(np.maximum(variance, 0))
    # Use the lower tail so a confidence just below one doesn't round up.
    return -NormalDist().inv_cdf((1 - confidence) / 2) * error
