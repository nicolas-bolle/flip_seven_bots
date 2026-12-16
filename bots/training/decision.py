"""Tune DecisionBot against the other bots in the default tournament lineup."""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import optuna
import pandas as pd
from optuna.trial import FrozenTrial, TrialState

from flip_seven_bots.bots import Bot, BotSpec, DecisionBot, resolve
from flip_seven_bots.game import MAX_PLAYERS_PER_GAME, Rules
from flip_seven_bots.tournament import run_tournament

_OPPONENTS = ('threshold-20', 'threshold-30', 'expected')
_CANDIDATE = 'Decision'
_BASELINE = (0.0, 0.0)
_BASELINE_NAME = 'Baseline'
_PARAMETERS = ('losing_aggression', 'winning_conservativeness')
_SEARCH_OBJECTIVE = 'smoothed_win_margin'
_SEARCH_CONFIDENCE = 0.95
_DEFAULT_MARGIN_SCALE = 20.0
_VALIDATION_ALPHA = 0.05


@dataclass(frozen=True, kw_only=True)
class TrainingOptions:
    """Settings shared by Python callers and the command line."""

    storage: Path = Path('decision-study.sqlite3')
    trials: int = 30
    search_games: int = 1500
    validation_games: int = 10000
    finalists: int = 3
    margin_scale: float = _DEFAULT_MARGIN_SCALE
    random_state: int = 42
    validation_random_state: int = 43
    jobs: int = -1
    quiet: bool = False

    def __post_init__(self) -> None:
        for name in ('trials', 'search_games', 'validation_games', 'finalists'):
            if getattr(self, name) < 1:
                raise TrainingConfigurationError(f'{name} must be at least one')
        if not isfinite(self.margin_scale) or self.margin_scale <= 0:
            raise TrainingConfigurationError('margin_scale must be finite and positive')
        if self.finalists >= MAX_PLAYERS_PER_GAME:
            raise TrainingConfigurationError(
                f'finalists must be at most {MAX_PLAYERS_PER_GAME - 1} to leave room '
                'for the baseline'
            )
        if self.random_state == self.validation_random_state:
            raise TrainingConfigurationError(
                'search and validation must use different random states'
            )
        if self.jobs != -1 and self.jobs < 1:
            raise TrainingConfigurationError('jobs must be -1 or at least one')


class TrainingConfigurationError(ValueError):
    """Options are invalid or incompatible with the saved study."""


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


def _decision_bot(params: tuple[float, float]) -> DecisionBot:
    aggression, conservativeness = params
    return DecisionBot(
        losing_aggression=aggression, winning_conservativeness=conservativeness
    )


def _mean_interval(values: np.ndarray, *, confidence: float) -> Estimate:
    if len(values) < 2:
        raise ValueError('at least two games are required for an interval')
    mean = float(values.mean())
    se = float(values.std(ddof=1)) / sqrt(len(values))
    margin = NormalDist().inv_cdf((1 + confidence) / 2) * se
    low, high = mean - margin, mean + margin
    if not (
        isfinite(low) and isfinite(mean) and isfinite(high) and low <= mean <= high
    ):
        raise ValueError('tournament did not produce a finite estimate and interval')
    return Estimate(mean, low, high)


def smoothed_win_margin(
    games: pd.DataFrame,
    player: str,
    *,
    scale: float = _DEFAULT_MARGIN_SCALE,
    confidence: float = _SEARCH_CONFIDENCE,
) -> Estimate:
    """Mean sigmoid((player_score - best_opponent_score) / scale) across games."""
    if not isfinite(scale) or scale <= 0:
        raise ValueError('scale must be finite and positive')
    scores = games.pivot(index='game', columns='player', values='score')
    if player not in scores.columns or len(scores.columns) < 2:
        raise ValueError(f'missing score records for {player} and opponents')
    candidate = scores[player].to_numpy(dtype=float)
    best_opponent = scores.drop(columns=[player]).to_numpy(dtype=float).max(axis=1)
    scaled = (candidate - best_opponent) / scale
    positive = scaled >= 0
    smoothed = np.empty_like(scaled, dtype=float)
    smoothed[positive] = 1.0 / (1.0 + np.exp(-scaled[positive]))
    exp_negative = np.exp(scaled[~positive])
    smoothed[~positive] = exp_negative / (1.0 + exp_negative)
    return _mean_interval(smoothed, confidence=confidence)


def split_tie_wins(games: pd.DataFrame) -> pd.DataFrame:
    """Per-game win credit for each player, splitting shared 1st-place ties evenly."""
    is_first = games['place'].eq(1)
    winners = is_first.groupby(games['game']).transform('sum')
    credit = np.where(is_first, 1.0 / winners, 0.0)
    return games.assign(_win_credit=credit).pivot(
        index='game', columns='player', values='_win_credit'
    )


def paired_win_rate_difference(
    games: pd.DataFrame,
    player: str,
    baseline: str,
    *,
    confidence: float,
) -> Estimate:
    """Paired split-tie win-rate difference (player minus baseline) with a normal CI."""
    wins = split_tie_wins(games)
    if player not in wins.columns or baseline not in wins.columns:
        raise ValueError(f'missing game records for {player} or {baseline}')
    diffs = (wins[player] - wins[baseline]).to_numpy(dtype=float)
    return _mean_interval(diffs, confidence=confidence)


def evaluate(
    params: tuple[float, float],
    opponents: dict[str, BotSpec],
    *,
    games: int,
    margin_scale: float = _DEFAULT_MARGIN_SCALE,
    random_state: int,
    jobs: int,
    progress: bool,
) -> tuple[Estimate, float]:
    bots: dict[str, Bot | BotSpec] = dict(opponents)
    bots[_CANDIDATE] = _decision_bot(params)
    result = run_tournament(
        bots,
        games=games,
        rules=Rules(),
        random_state=random_state,
        jobs=jobs,
        progress=progress,
    )
    estimate = smoothed_win_margin(result.games, _CANDIDATE, scale=margin_scale)
    win_rate = float(split_tie_wins(result.games)[_CANDIDATE].mean())
    return estimate, win_rate


def _completed_score(trial: FrozenTrial) -> float:
    value = trial.value
    if value is None:
        raise ValueError(f'completed trial {trial.number} is missing its score')
    return value


def _validate_finalists(
    finalists: Sequence[tuple[float, float]], options: TrainingOptions
) -> tuple[float, float]:
    if not finalists:
        print('Validation skipped: no distinct nonbaseline finalists.')
        return _BASELINE

    candidates = {f'Finalist {i}': params for i, params in enumerate(finalists, 1)}
    lineup = {_BASELINE_NAME: _BASELINE, **candidates}
    confidence = 1 - _VALIDATION_ALPHA / len(candidates)
    print(
        f'Validation ({options.validation_games} games; '
        f'{confidence:.2%} Bonferroni-adjusted split-tie win-rate intervals vs. baseline)',
        flush=True,
    )
    for name, params in lineup.items():
        print(f'{name}: {params}', flush=True)
    result = run_tournament(
        {name: _decision_bot(params) for name, params in lineup.items()},
        games=options.validation_games,
        rules=Rules(),
        random_state=options.validation_random_state,
        confidence=confidence,
        jobs=options.jobs,
        progress=not options.quiet,
    )

    best = 0.0
    recommendation = _BASELINE
    for name, params in candidates.items():
        estimate = paired_win_rate_difference(
            result.games, name, _BASELINE_NAME, confidence=confidence
        )
        print(
            f'{name} vs. baseline: {estimate.value:+.2%} '
            f'[{estimate.low:+.2%}, {estimate.high:+.2%}]'
        )
        if estimate.low > 0 and estimate.value > best:
            best, recommendation = estimate.value, params
    return recommendation


def train(options: TrainingOptions = TrainingOptions()) -> tuple[float, float]:
    """Run the study and return the recommended (aggression, conservativeness)."""
    opponents = {name: resolve(name) for name in _OPPONENTS}
    protocol = {
        'objective': _SEARCH_OBJECTIVE,
        'margin_scale': options.margin_scale,
        'games': options.search_games,
        'random_state': options.random_state,
        'opponents': {name: bot.sha256 for name, bot in opponents.items()},
    }
    study = optuna.create_study(
        study_name='decision',
        storage=f'sqlite:///{options.storage.resolve().as_posix()}',
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=options.random_state % (2**32)),
        load_if_exists=True,
    )
    previous_protocol = study.user_attrs.get('search_protocol')
    if previous_protocol is None and not study.trials:
        study.set_user_attr('search_protocol', protocol)
    elif previous_protocol != protocol:
        raise TrainingConfigurationError(
            'search settings differ from the saved study; use a new storage file'
        )

    completed_count = len(
        study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    )

    def objective(trial: optuna.Trial) -> float:
        nonlocal completed_count
        params = (
            trial.suggest_float(_PARAMETERS[0], 0.0, 100.0),
            trial.suggest_float(_PARAMETERS[1], 0.0, 100.0),
        )
        if not options.quiet:
            print(
                f'Search trial {completed_count + 1}/{options.trials}: {params}',
                file=sys.stderr,
            )
        estimate, win_rate = evaluate(
            params,
            opponents,
            games=options.search_games,
            margin_scale=options.margin_scale,
            random_state=options.random_state,
            jobs=options.jobs,
            progress=not options.quiet,
        )
        trial.set_user_attr('smoothed_win_margin_low', estimate.low)
        trial.set_user_attr('smoothed_win_margin_high', estimate.high)
        trial.set_user_attr('split_tie_win_rate', win_rate)
        return estimate.value

    def report_completion(study: optuna.Study, trial: FrozenTrial) -> None:
        nonlocal completed_count
        if trial.state is not TrialState.COMPLETE:
            return
        completed_count += 1
        if not options.quiet:
            print(
                f'Search trial {completed_count}/{options.trials} finished: '
                f'smoothed win margin {_completed_score(trial):.4f} '
                f'(best {study.best_value:.4f})',
                file=sys.stderr,
            )

    if completed_count < options.trials:
        study.enqueue_trial(dict(zip(_PARAMETERS, _BASELINE)), skip_if_exists=True)
        verbosity = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(max(verbosity, optuna.logging.WARNING))
        try:
            study.optimize(
                objective,
                n_trials=options.trials - completed_count,
                callbacks=[report_completion],
            )
        finally:
            optuna.logging.set_verbosity(verbosity)

    ranked = sorted(
        study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)),
        key=_completed_score,
        reverse=True,
    )
    finalists: dict[tuple[float, float], None] = {}
    for trial in ranked:
        if len(finalists) == options.finalists:
            break
        params = (
            float(trial.params[_PARAMETERS[0]]),
            float(trial.params[_PARAMETERS[1]]),
        )
        if params != _BASELINE:
            finalists[params] = None
    return _validate_finalists(tuple(finalists), options)


def main(argv: Sequence[str] | None = None) -> None:
    defaults = TrainingOptions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', type=Path, default=defaults.storage)
    parser.add_argument(
        '--trials',
        type=int,
        default=defaults.trials,
        help='total completed search trials, including the baseline',
    )
    parser.add_argument('--search-games', type=int, default=defaults.search_games)
    parser.add_argument(
        '--validation-games', type=int, default=defaults.validation_games
    )
    parser.add_argument(
        '--finalists',
        type=int,
        default=defaults.finalists,
        help='number of nonbaseline settings to validate',
    )
    parser.add_argument(
        '--margin-scale',
        type=float,
        default=defaults.margin_scale,
        help='temperature (points) for the smoothed win-margin search objective',
    )
    parser.add_argument('--random-state', type=int, default=defaults.random_state)
    parser.add_argument(
        '--validation-random-state', type=int, default=defaults.validation_random_state
    )
    parser.add_argument('--jobs', type=int, default=defaults.jobs)
    parser.add_argument(
        '--quiet',
        action='store_true',
        default=defaults.quiet,
        help='hide progress bars',
    )
    args = parser.parse_args(argv)
    try:
        recommendation = train(TrainingOptions(**vars(args)))
    except TrainingConfigurationError as error:
        parser.error(str(error))
    print('\nRecommended settings:')
    print('[params]')
    for name, value in zip(_PARAMETERS, recommendation):
        print(f'{name} = {value}')


if __name__ == '__main__':
    main()
