"""Train ReinforcementBot by TD(lambda) value learning from self-play and league games."""

import argparse
import copy
import math
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import cycle, islice
from pathlib import Path
from pickle import UnpicklingError
from random import Random
from statistics import NormalDist
from tempfile import NamedTemporaryFile
from typing import Any, SupportsFloat, cast

import numpy as np
import pandas as pd
import tomli_w
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from flip_seven_bots.bots import Bot, BotSpec, ReinforcementBot, resolve
from flip_seven_bots.bots.library import number_duplicates
from flip_seven_bots.bots.policies import own_decision
from flip_seven_bots.bots.reinforcement import (
    FEATURE_NAMES,
    NUM_FEATURES,
    action_values,
    extract_features,
)
from flip_seven_bots.game import (
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    Card,
    ChooseTarget,
    Deck,
    GameView,
    HitOrStay,
    Move,
    Rules,
)
from flip_seven_bots.game.state import DrawCard
from flip_seven_bots.tournament import TournamentResult, run_tournament

_LEAGUE_PRESETS = ('decision', 'ev-bonus', 'expected', 'threshold-20', 'threshold-30')
_VALIDATION_FILLERS = (
    'threshold-20',
    'threshold-30',
    'expected',
    'ev-bonus',
    'threshold-40',
    'random',
)
_CANDIDATE = 'Reinforcement'
_BASELINE = 'Decision'
_DEFAULT_LEAGUE_SIZE = 5
_HEADLINE_SIZES = frozenset((2, _DEFAULT_LEAGUE_SIZE))
_SIGNIFICANT_DIGITS = 6
_CONFIDENCE = 0.95
_PROTOCOL_VERSION = 1
_MAX_DECISIONS = 100_000
_INIT_SCALE = 0.01
_SIZE_COUNT = MAX_PLAYERS_PER_GAME - MIN_PLAYERS_PER_GAME + 1
_ALL_SIZES = tuple(range(MIN_PLAYERS_PER_GAME, MAX_PLAYERS_PER_GAME + 1))

type Weights = dict[str, tuple[float, ...]]


class TrainingConfigurationError(ValueError):
    """Options are invalid or incompatible with the saved checkpoint."""


@dataclass(frozen=True, kw_only=True)
class TrainingOptions:
    """Settings shared by Python callers and the command line."""

    checkpoint: Path = Path('reinforcement-checkpoint.pt')
    output: Path | None = None
    updates: int = 1000
    anneal_updates: int = 1000
    games_per_update: int = 128
    td_lambda: float = 0.97
    lr: float = 0.01
    batch_size: int = 4096
    delta_l2: float = 1e-3
    ema_decay: float = 0.99
    tau_start: float = 0.06
    tau_end: float = 0.01
    snapshot_every: int = 20
    archive_size: int = 8
    checkpoint_every: int = 10
    eval_every: int = 100
    development_games: int = 200
    finalists: int = 3
    table_sizes: tuple[int, ...] = _ALL_SIZES
    validation_games: int = 10_000
    size_games: int = 2_000
    random_state: int = 42
    validation_random_state: int = 43
    jobs: int = -1
    quiet: bool = False

    def __post_init__(self) -> None:
        for name in (
            'updates',
            'anneal_updates',
            'games_per_update',
            'batch_size',
            'snapshot_every',
            'archive_size',
            'checkpoint_every',
            'finalists',
        ):
            if getattr(self, name) < 1:
                raise TrainingConfigurationError(f'{name} must be at least one')
        if self.eval_every < 0:
            raise TrainingConfigurationError('eval_every must not be negative')
        for name in ('development_games', 'validation_games', 'size_games'):
            if getattr(self, name) < 2:
                raise TrainingConfigurationError(f'{name} must be at least two')
        if not 0.0 <= self.td_lambda <= 1.0:
            raise TrainingConfigurationError('td_lambda must be between 0 and 1')
        if not 0.0 <= self.ema_decay < 1.0:
            raise TrainingConfigurationError('ema_decay must be in [0, 1)')
        for name in ('lr', 'tau_start', 'tau_end'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise TrainingConfigurationError(f'{name} must be finite and positive')
        if not math.isfinite(self.delta_l2) or self.delta_l2 < 0:
            raise TrainingConfigurationError('delta_l2 must be finite and nonnegative')
        if not self.table_sizes or any(
            not MIN_PLAYERS_PER_GAME <= size <= MAX_PLAYERS_PER_GAME
            for size in self.table_sizes
        ):
            raise TrainingConfigurationError(
                f'table_sizes must be from {MIN_PLAYERS_PER_GAME} '
                f'to {MAX_PLAYERS_PER_GAME}'
            )
        if self.random_state == self.validation_random_state:
            raise TrainingConfigurationError(
                'training and validation must use different random states'
            )
        if self.jobs != -1 and self.jobs < 1:
            raise TrainingConfigurationError('jobs must be -1 or at least one')
        if self.output is not None:
            if self.output.suffix != '.toml':
                raise TrainingConfigurationError('output must end in .toml')
            if self.output.resolve() == self.checkpoint.resolve():
                raise TrainingConfigurationError(
                    'output and checkpoint must be different files'
                )


# Value model and TD(lambda) targets.


class HierarchicalValueModel(nn.Module):
    """Win logits whose weights for each table size are ``shared + delta[size]``."""

    def __init__(self, generator: torch.Generator | None = None) -> None:
        super().__init__()
        self.shared = nn.Parameter(
            _INIT_SCALE * torch.randn(NUM_FEATURES, generator=generator)
        )
        self.delta = nn.Parameter(torch.zeros(_SIZE_COUNT, NUM_FEATURES))

    def weights(self) -> Tensor:
        """The weights of every table size, shape ``(sizes, features)``."""
        return self.shared + self.delta

    def forward(self, features: Tensor, size_index: Tensor) -> Tensor:
        """Logits for ``(states, features)`` and each state's table size minus two."""
        # Gather one logit per row rather than indexing weight rows with
        # repeated sizes, avoiding order-dependent CPU scatter-add gradients.
        logits = features @ self.weights().T
        return logits.gather(1, size_index[:, None]).squeeze(1)

    def export(self) -> list[list[float]]:
        """The folded weights of each table size, from two players up."""
        with torch.no_grad():
            return self.weights().detach().tolist()


def update_target(target: nn.Module, model: nn.Module, decay: float) -> None:
    """Move ``target`` toward ``model``: ``target = decay * target + (1 - decay) * model``."""
    with torch.no_grad():
        for slow, fast in zip(target.parameters(), model.parameters(), strict=True):
            slow.mul_(decay).add_(fast, alpha=1.0 - decay)


def td_lambda_returns(
    values: Sequence[float], terminal: float, td_lambda: float
) -> list[float]:
    """The lambda-return of each state, given the value estimates of every state.

    ``values[t]`` estimates state ``t`` of a trajectory ending in ``terminal``.
    With ``td_lambda`` of 1 every return is ``terminal``; with 0 each is the
    next state's value, and the last is ``terminal``.
    """
    returns = [0.0] * len(values)
    following = terminal
    accumulated = terminal
    for t in reversed(range(len(values))):
        accumulated = (1.0 - td_lambda) * following + td_lambda * accumulated
        returns[t] = accumulated
        following = values[t]
    return returns


# Playing training games.


@dataclass(frozen=True)
class Episode:
    """One training game: its table size, winners, and each learner's states."""

    table_size: int
    winners: tuple[int, ...]
    states: dict[int, list[tuple[float, ...]]]
    """Features of every state a learner seat could be asked to value, in order."""


def explore(view: GameView, bot: ReinforcementBot, tau: float, rng: Random) -> Move:
    """Sample a move with probability proportional to ``exp(value / tau)``."""
    decision = own_decision(view)
    if isinstance(decision, HitOrStay | ChooseTarget) and len(decision.moves) > 1:
        values = action_values(view, decision, bot.weights_for(len(view.players)))
        if values is not None:
            best = max(values)
            odds = [math.exp((value - best) / tau) for value in values]
            return rng.choices(decision.moves, odds)[0]
    return bot.choose(view)


def play_training_game(
    bots: Sequence[Bot],
    learners: Sequence[int],
    *,
    tau: float,
    random_state: int,
    rules: Rules | None = None,
) -> Episode:
    """Play a game, exploring at ``learners`` seats, which must hold ``ReinforcementBot``.

    States are recorded for every learner after each change that leaves the
    game waiting at a decision, and after each change that ends a round
    before the next opening cards are dealt. Those are the states that
    one-step lookahead values. The finished game is not recorded; its value
    is known exactly.
    """
    rules = rules or Rules()
    rng = Random(random_state)
    count = len(bots)
    deck = Deck(rules.build_deck(), Random(rng.getrandbits(64)))
    state = rules.new_state(
        count, dealer=rng.randrange(count), draw_pile=deck.remaining
    )
    views = [GameView(state, rules, seat) for seat in range(count)]
    for seat, bot in enumerate(bots):
        bot.on_game_start(seat, count, rules)
    states: dict[int, list[tuple[float, ...]]] = {seat: [] for seat in learners}

    def record() -> None:
        for seat in learners:
            states[seat].append(extract_features(views[seat], seat))

    def step(given: Move | Card) -> None:
        round_number = state.round_number
        rules.step(state, given)
        if state.round_number != round_number and not state.is_finished:
            record()

    def deal() -> None:
        while isinstance(state.waiting, DrawCard):
            if not deck:
                deck.refill(state.discard)
            step(deck.draw())

    deal()
    record()
    for _ in range(_MAX_DECISIONS):
        if state.is_finished:
            break
        seat = state.current_player
        assert seat is not None
        view = views[seat]
        mark = state.mark()
        bot = bots[seat]
        if seat in states:
            assert isinstance(bot, ReinforcementBot)
            move = explore(view, bot, tau, rng)
        else:
            move = bot.choose(view)
        state.rollback(mark)
        step(move)
        deal()
        if not state.is_finished:
            record()
    else:
        raise RuntimeError(f'game exceeded {_MAX_DECISIONS} decisions')
    for seat, bot in enumerate(bots):
        bot.on_game_end(views[seat])
    return Episode(count, state.winners, states)


def _weights_dict(by_size: Sequence[Sequence[float]]) -> Weights:
    return {
        f'weights_{size}': tuple(float(w) for w in row)
        for size, row in zip(_ALL_SIZES, by_size, strict=True)
    }


def _rounded(by_size: Sequence[Sequence[float]]) -> Weights:
    return {
        f'weights_{size}': tuple(float(f'{w:.{_SIGNIFICANT_DIGITS}g}') for w in row)
        for size, row in zip(_ALL_SIZES, by_size, strict=True)
    }


def _bot_spec(params: Weights) -> BotSpec:
    return BotSpec(_CANDIDATE, ReinforcementBot, dict(params))


def _tau(options: TrainingOptions, update: int) -> float:
    """Exploration temperature, falling linearly over ``anneal_updates``."""
    progress = min(1.0, update / max(1, options.anneal_updates - 1))
    return options.tau_start + progress * (options.tau_end - options.tau_start)


def _play_league_game(
    rng: Random,
    options: TrainingOptions,
    tau: float,
    learner_spec: BotSpec,
    league: Sequence[BotSpec],
) -> Episode:
    count = rng.choice(options.table_sizes)
    if rng.random() < 0.5:
        learner_count = rng.randint(1, min(2, count - 1))  # Mixed league table.
    else:
        learner_count = rng.randint(count // 2 + 1, count)  # Majority/full self-play.
    seats = sorted(rng.sample(range(count), learner_count))
    learner_set = set(seats)
    bots = [
        (learner_spec if seat in learner_set else rng.choice(league))(
            rng.getrandbits(64)
        )
        for seat in range(count)
    ]
    return play_training_game(bots, seats, tau=tau, random_state=rng.getrandbits(64))


def build_batch(
    episodes: Sequence[Episode], target: nn.Module, td_lambda: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Features, table-size indexes, and lambda-return targets of every state."""
    features: list[tuple[float, ...]] = []
    sizes: list[int] = []
    spans: list[tuple[int, int, float]] = []
    for episode in episodes:
        share = 1.0 / len(episode.winners)
        for seat, states in episode.states.items():
            start = len(features)
            features.extend(states)
            sizes.extend([episode.table_size - MIN_PLAYERS_PER_GAME] * len(states))
            spans.append(
                (start, len(features), share if seat in episode.winners else 0.0)
            )
    x = torch.tensor(features, dtype=torch.float32)
    size_index = torch.tensor(sizes, dtype=torch.long)
    with torch.no_grad():
        values = torch.sigmoid(target(x, size_index)).tolist()
    targets = [0.0] * len(features)
    for start, stop, outcome in spans:
        targets[start:stop] = td_lambda_returns(values[start:stop], outcome, td_lambda)
    return x, size_index, torch.tensor(targets, dtype=torch.float32)


# Checkpoint state and optimization.


@dataclass
class _Run:
    """Everything a checkpoint stores."""

    model: HierarchicalValueModel
    target: HierarchicalValueModel
    optimizer: torch.optim.AdamW
    generator: torch.Generator
    rng: Random
    archive: list[Weights] = field(default_factory=list)
    finalists: list[tuple[float, Weights]] = field(default_factory=list)
    update: int = 0


def _protocol(
    options: TrainingOptions, presets: Mapping[str, BotSpec]
) -> dict[str, Any]:
    """Settings that must not change between a checkpoint and its resumption."""
    return {
        'version': _PROTOCOL_VERSION,
        'features': list(FEATURE_NAMES),
        'anneal_updates': options.anneal_updates,
        'games_per_update': options.games_per_update,
        'td_lambda': options.td_lambda,
        'lr': options.lr,
        'batch_size': options.batch_size,
        'delta_l2': options.delta_l2,
        'ema_decay': options.ema_decay,
        'tau_start': options.tau_start,
        'tau_end': options.tau_end,
        'snapshot_every': options.snapshot_every,
        'archive_size': options.archive_size,
        'eval_every': options.eval_every,
        'development_games': options.development_games,
        'finalists': options.finalists,
        'table_sizes': list(options.table_sizes),
        'random_state': options.random_state,
        'league': {name: presets[name].sha256 for name in _LEAGUE_PRESETS},
    }


def _new_run(options: TrainingOptions) -> _Run:
    rng = Random(options.random_state)
    generator = torch.Generator().manual_seed(rng.getrandbits(64))
    model = HierarchicalValueModel(generator)
    target = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [
            {'params': [model.shared], 'weight_decay': 0.0},
            {'params': [model.delta], 'weight_decay': options.delta_l2},
        ],
        lr=options.lr,
    )
    return _Run(model, target, optimizer, generator, rng)


def _save(run: _Run, options: TrainingOptions, protocol: Mapping[str, Any]) -> None:
    payload = {
        'protocol': dict(protocol),
        'update': run.update,
        'model': run.model.state_dict(),
        'target': run.target.state_dict(),
        'optimizer': run.optimizer.state_dict(),
        'generator': run.generator.get_state(),
        'rng': run.rng.getstate(),
        'archive': run.archive,
        'finalists': run.finalists,
    }
    path = options.checkpoint
    path.parent.mkdir(parents=True, exist_ok=True)
    temp: Path | None = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            torch.save(payload, handle)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _load(options: TrainingOptions, protocol: Mapping[str, Any]) -> _Run:
    path = options.checkpoint
    try:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(payload, dict) or not isinstance(
            payload.get('protocol'), dict
        ):
            raise TypeError('missing checkpoint protocol')
        saved = payload['protocol']
        differences = sorted(
            key
            for key in saved.keys() | protocol.keys()
            if saved.get(key) != protocol.get(key)
        )
        if differences:
            raise TrainingConfigurationError(
                f'{path}: incompatible checkpoint settings: {", ".join(differences)}'
            )
        completed = payload['update']
        if type(completed) is not int or completed < 0:
            raise ValueError('invalid completed update count')
        run = _new_run(options)
        run.model.load_state_dict(payload['model'])
        run.target.load_state_dict(payload['target'])
        run.optimizer.load_state_dict(payload['optimizer'])
        run.generator.set_state(payload['generator'])
        run.rng.setstate(payload['rng'])
        run.archive = payload['archive']
        run.finalists = payload['finalists']
        run.update = completed
        return run
    except TrainingConfigurationError:
        raise
    except (
        OSError,
        EOFError,
        UnpicklingError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as error:
        raise TrainingConfigurationError(
            f'{path}: cannot resume checkpoint: {error}'
        ) from error


def _fit(
    run: _Run, options: TrainingOptions, batch: tuple[Tensor, Tensor, Tensor]
) -> float:
    """One pass over ``batch`` in shuffled minibatches; return the mean loss."""
    x, size_index, targets = batch
    order = torch.randperm(len(x), generator=run.generator)
    total = 0.0
    for start in range(0, len(x), options.batch_size):
        chosen = order[start : start + options.batch_size]
        logits = run.model(x[chosen], size_index[chosen])
        loss = F.binary_cross_entropy_with_logits(logits, targets[chosen])
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise TrainingConfigurationError('training loss is not finite')
        run.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        run.optimizer.step()
        update_target(run.target, run.model, options.ema_decay)
        total += loss_value * len(chosen)
    return total / len(x)


# Development ranking and held-out validation.


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


def _mean_interval(values: np.ndarray, *, confidence: float = _CONFIDENCE) -> Estimate:
    if len(values) < 2:
        raise ValueError('at least two games are required for an interval')
    mean = float(values.mean())
    margin = (
        NormalDist().inv_cdf((1 + confidence) / 2)
        * float(values.std(ddof=1))
        / math.sqrt(len(values))
    )
    low, high = mean - margin, mean + margin
    if not (
        math.isfinite(low)
        and math.isfinite(mean)
        and math.isfinite(high)
        and low <= mean <= high
    ):
        raise ValueError('tournament did not produce a finite estimate and interval')
    return Estimate(mean, low, high)


def split_tie_wins(games: pd.DataFrame) -> pd.DataFrame:
    """Per-game win credit for each player, splitting shared first places evenly."""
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
    confidence: float = _CONFIDENCE,
) -> Estimate:
    """Paired split-tie win-rate difference (player minus baseline) with a normal CI."""
    wins = split_tie_wins(games)
    if player not in wins.columns or baseline not in wins.columns:
        raise ValueError(f'missing game records for {player} or {baseline}')
    diffs = (wins[player] - wins[baseline]).to_numpy(dtype=float)
    return _mean_interval(diffs, confidence=confidence)


def _tournament(
    params: Weights,
    presets: Mapping[str, BotSpec],
    *,
    size: int,
    games: int,
    random_state: int,
    jobs: int,
    progress: bool = False,
) -> TournamentResult:
    fillers = list(islice(cycle(_VALIDATION_FILLERS), size - 2))
    lineup: dict[str, Bot | BotSpec] = {
        _CANDIDATE: _bot_spec(params),
        _BASELINE: presets['decision'],
        **dict(zip(number_duplicates(fillers), (presets[name] for name in fillers))),
    }
    return run_tournament(
        lineup,
        games=games,
        players_per_game=size,
        rules=Rules(),
        random_state=random_state,
        jobs=jobs,
        confidence=_CONFIDENCE,
        progress=progress,
    )


def _development_sizes(table_sizes: tuple[int, ...]) -> tuple[int, ...]:
    preferred = [size for size in (2, _DEFAULT_LEAGUE_SIZE) if size in table_sizes]
    if preferred:
        return tuple(preferred)
    return tuple(dict.fromkeys((table_sizes[0], table_sizes[-1])))


def _development_score(
    params: Weights, presets: Mapping[str, BotSpec], options: TrainingOptions
) -> float:
    """Rank candidates on fixed development schedules, never on held-out seeds."""
    rng = Random(f'reinforcement-development:{options.random_state}')
    scores: list[float] = []
    for size in _development_sizes(options.table_sizes):
        result = _tournament(
            params,
            presets,
            size=size,
            games=options.development_games,
            random_state=rng.getrandbits(64),
            jobs=options.jobs,
        )
        scores.append(
            paired_win_rate_difference(result.games, _CANDIDATE, _BASELINE).value
        )
    return sum(scores) / len(scores)


@dataclass(frozen=True)
class SizeReport:
    games: int
    win_rate_difference: Estimate
    rating_difference: Estimate


@dataclass(frozen=True)
class ValidationReport:
    """Held-out tournament results for the selected candidate across table sizes."""

    by_table_size: dict[int, SizeReport]
    gate_passed: bool


def validate(
    params: Weights, presets: Mapping[str, BotSpec], options: TrainingOptions
) -> ValidationReport:
    """Test ``params`` on held-out schedules against ``decision`` at each table size."""
    rng = Random(f'reinforcement-held-out:{options.validation_random_state}')
    by_size: dict[int, SizeReport] = {}
    gate_sizes = [size for size in options.table_sizes if size in _HEADLINE_SIZES]
    passed = True
    print('Held-out validation (95% intervals vs. Decision):', flush=True)
    for size in options.table_sizes:
        games = (
            options.validation_games if size in _HEADLINE_SIZES else options.size_games
        )
        result = _tournament(
            params,
            presets,
            size=size,
            games=games,
            random_state=rng.getrandbits(64),
            jobs=options.jobs,
            progress=not options.quiet,
        )
        wins = paired_win_rate_difference(result.games, _CANDIDATE, _BASELINE)
        pair = (_CANDIDATE, _BASELINE)
        rating, rating_low, rating_high = (
            float(cast('SupportsFloat', result.differences.at[pair, column]))
            for column in ('difference', 'difference_low', 'difference_high')
        )
        rating_est = Estimate(rating, rating_low, rating_high)
        by_size[size] = SizeReport(games, wins, rating_est)
        label = ' (default league + candidate)' if size == _DEFAULT_LEAGUE_SIZE else ''
        print(
            f'  {size} players{label} ({games:,} games): '
            f'win rate {wins.value:+.2%} [{wins.low:+.2%}, {wins.high:+.2%}]; '
            f'rating {rating_est.value:+.1f} [{rating_est.low:+.1f}, {rating_est.high:+.1f}]',
            flush=True,
        )
        if size in _HEADLINE_SIZES:
            passed = passed and wins.low > 0 and rating_est.low > 0
    if gate_sizes:
        print(
            f'Headline gate ({", ".join(f"{s}p" for s in gate_sizes)}): '
            f'{"passed" if passed else "not met"}.',
            flush=True,
        )
    return ValidationReport(by_size, passed)


def _log(options: TrainingOptions, message: str) -> None:
    if not options.quiet:
        print(message, file=sys.stderr, flush=True)


def train(options: TrainingOptions = TrainingOptions()) -> Weights:
    """Train or resume, select on development schedules, and validate on held-out seeds."""
    presets = {
        name: resolve(name)
        for name in dict.fromkeys((*_LEAGUE_PRESETS, *_VALIDATION_FILLERS))
    }
    protocol = _protocol(options, presets)
    run = _load(options, protocol) if options.checkpoint.exists() else _new_run(options)
    if options.updates < run.update:
        raise TrainingConfigurationError(
            f'updates ({options.updates}) is below the checkpoint count ({run.update})'
        )
    preset_pool = [presets[name] for name in _LEAGUE_PRESETS]

    while run.update < options.updates:
        tau = _tau(options, run.update)
        learner_spec = _bot_spec(_weights_dict(run.model.export()))
        league = [*preset_pool, *(_bot_spec(weights) for weights in run.archive)]
        episodes = [
            _play_league_game(run.rng, options, tau, learner_spec, league)
            for _ in range(options.games_per_update)
        ]
        batch = build_batch(episodes, run.target, options.td_lambda)
        loss = _fit(run, options, batch)
        run.update += 1

        if run.update % options.snapshot_every == 0:
            run.archive.append(_weights_dict(run.model.export()))
            del run.archive[: -options.archive_size]

        if options.eval_every and run.update % options.eval_every == 0:
            candidate = _rounded(run.target.export())
            score = _development_score(candidate, presets, options)
            run.finalists.append((score, candidate))
            run.finalists.sort(key=lambda item: item[0], reverse=True)
            del run.finalists[options.finalists :]
            _log(
                options,
                f'update {run.update}: development win-rate gain {score:+.2%}',
            )

        learners = sum(len(episode.states) for episode in episodes)
        _log(
            options,
            f'update {run.update}/{options.updates}: tau {tau:.3f}, '
            f'{len(batch[0])} states from {learners} learner seats, loss {loss:.4f}',
        )
        if run.update % options.checkpoint_every == 0 or run.update == options.updates:
            _save(run, options, protocol)

    final = _rounded(run.target.export())
    saved_scores = {tuple(params.items()): score for score, params in run.finalists}
    final_score = saved_scores.get(tuple(final.items()))
    if final_score is None:
        final_score = _development_score(final, presets, options)
    _, selected = max([(final_score, final), *run.finalists], key=lambda item: item[0])
    validate(selected, presets, options)
    if options.output is not None:
        _bot_spec(selected).dump(options.output)
    return selected


def main(argv: Sequence[str] | None = None) -> None:
    defaults = TrainingOptions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=defaults.checkpoint)
    parser.add_argument(
        '--output', type=Path, help='write the selected bot to this .toml file'
    )
    parser.add_argument(
        '--updates',
        type=int,
        default=defaults.updates,
        help='total updates, including any already in the checkpoint',
    )
    parser.add_argument(
        '--anneal-updates',
        type=int,
        default=defaults.anneal_updates,
        help='updates over which exploration temperature anneals from tau-start to tau-end',
    )
    parser.add_argument(
        '--games-per-update', type=int, default=defaults.games_per_update
    )
    parser.add_argument('--td-lambda', type=float, default=defaults.td_lambda)
    parser.add_argument('--lr', type=float, default=defaults.lr)
    parser.add_argument('--batch-size', type=int, default=defaults.batch_size)
    parser.add_argument('--delta-l2', type=float, default=defaults.delta_l2)
    parser.add_argument('--ema-decay', type=float, default=defaults.ema_decay)
    parser.add_argument('--tau-start', type=float, default=defaults.tau_start)
    parser.add_argument('--tau-end', type=float, default=defaults.tau_end)
    parser.add_argument('--snapshot-every', type=int, default=defaults.snapshot_every)
    parser.add_argument('--archive-size', type=int, default=defaults.archive_size)
    parser.add_argument(
        '--checkpoint-every', type=int, default=defaults.checkpoint_every
    )
    parser.add_argument(
        '--eval-every',
        type=int,
        default=defaults.eval_every,
        help='updates between development evaluations of the averaged model; 0 for none',
    )
    parser.add_argument(
        '--development-games', type=int, default=defaults.development_games
    )
    parser.add_argument('--finalists', type=int, default=defaults.finalists)
    parser.add_argument(
        '--table-sizes',
        type=int,
        nargs='+',
        default=list(defaults.table_sizes),
        help='table sizes to train and validate; others keep their initial weights',
    )
    parser.add_argument(
        '--validation-games',
        type=int,
        default=defaults.validation_games,
        help='held-out games for headline sizes (2 and 5 players)',
    )
    parser.add_argument(
        '--size-games',
        type=int,
        default=defaults.size_games,
        help='held-out games for each non-headline table size',
    )
    parser.add_argument('--random-state', type=int, default=defaults.random_state)
    parser.add_argument(
        '--validation-random-state', type=int, default=defaults.validation_random_state
    )
    parser.add_argument(
        '--jobs',
        type=int,
        default=defaults.jobs,
        help='tournament workers (-1 uses all CPUs)',
    )
    parser.add_argument(
        '--quiet', action='store_true', default=defaults.quiet, help='hide progress'
    )
    args = vars(parser.parse_args(argv))
    args['table_sizes'] = tuple(args['table_sizes'])
    try:
        params = train(TrainingOptions(**args))
    except TrainingConfigurationError as error:
        parser.error(str(error))
    print()
    print(tomli_w.dumps({'params': {k: list(v) for k, v in params.items()}}), end='')


if __name__ == '__main__':
    main()
