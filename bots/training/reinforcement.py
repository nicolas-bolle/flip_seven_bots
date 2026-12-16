"""Train one table size of ReinforcementBot by TD(lambda) from self-play and league games.

Each run trains the weights for a single player count. Run it once per table
size, optionally warm-starting from another size's trained weights.
"""

import argparse
import copy
import math
import multiprocessing
import os
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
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
from flip_seven_bots.bots.reinforcement import (
    FEATURE_NAMES,
    NUM_FEATURES,
    Episode,
    GameTask,
    explore,
    play_game_task,
    play_training_game,
)
from flip_seven_bots.game import (
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    Rules,
)
from flip_seven_bots.tournament import TournamentResult, run_tournament

__all__ = [
    'DEFAULT_GAMES_PER_UPDATE',
    'DEFAULT_TD_LAMBDA',
    'Episode',
    'Estimate',
    'GameTask',
    'TrainingConfigurationError',
    'TrainingOptions',
    'ValidationReport',
    'ValueModel',
    'build_batch',
    'explore',
    'main',
    'paired_win_rate_difference',
    'play_game_task',
    'play_training_game',
    'split_tie_wins',
    'td_lambda_returns',
    'train',
    'update_target',
    'validate',
]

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
_SIGNIFICANT_DIGITS = 6
_CONFIDENCE = 0.95
_PROTOCOL_VERSION = 2
_INIT_SCALE = 0.01
_ALL_SIZES = tuple(range(MIN_PLAYERS_PER_GAME, MAX_PLAYERS_PER_GAME + 1))

DEFAULT_TD_LAMBDA: dict[int, float] = {
    2: 0.97,
    3: 0.98,
    4: 0.985,
    5: 0.988,
    6: 0.99,
    7: 0.991,
    8: 0.992,
    9: 0.993,
    10: 0.994,
}
"""Default ``td_lambda`` by player count.

``lambda`` decays once per recorded state, and a round records about four
states per player, so these keep the ``1 / (1 - lambda)`` horizon near four
rounds at every table size: ``0.97 ** (7.8 / states_per_round)``.
"""

DEFAULT_GAMES_PER_UPDATE: dict[int, int] = {
    2: 256,
    3: 184,
    4: 144,
    5: 120,
    6: 104,
    7: 88,
    8: 80,
    9: 72,
    10: 64,
}
"""Default ``games_per_update`` by player count, about 17,500 table states each."""

COLD_TAU_START = 0.06
"""Default ``tau_start`` when training from small random weights."""

WARM_TAU_START = 0.03
"""Default ``tau_start`` when warm-starting from trained weights."""

type Weights = dict[str, tuple[float, ...]]
type Vector = tuple[float, ...]


class TrainingConfigurationError(ValueError):
    """Options are invalid or incompatible with the saved checkpoint."""


@dataclass(frozen=True, kw_only=True)
class TrainingOptions:
    """Settings shared by Python callers and the command line.

    ``None`` for ``checkpoint``, ``td_lambda``, ``games_per_update``, or
    ``tau_start`` picks a default for ``players``; see the matching
    ``effective_*`` properties.
    """

    players: int = 2
    init: Path | None = None
    """Bot file to warm-start from; requires ``init_players``."""
    init_players: int | None = None
    """Which table size's weights in ``init`` to start from."""
    checkpoint: Path | None = None
    output: Path | None = None
    """Bot file whose ``weights_{players}`` is replaced, or created if missing."""
    updates: int = 500
    anneal_updates: int = 500
    games_per_update: int | None = None
    td_lambda: float | None = None
    lr: float = 0.01
    batch_size: int = 4096
    ema_decay: float = 0.99
    tau_start: float | None = None
    tau_end: float = 0.01
    explore_flip_samples: int = 16
    snapshot_every: int = 20
    archive_size: int = 8
    checkpoint_every: int = 10
    eval_every: int = 100
    development_games: int = 1_000
    finalists: int = 3
    validation_games: int = 5_000
    random_state: int = 42
    validation_random_state: int = 43
    jobs: int = -1
    quiet: bool = False

    @property
    def effective_checkpoint(self) -> Path:
        if self.checkpoint is not None:
            return self.checkpoint
        return Path(f'reinforcement-{self.players}p.pt')

    @property
    def effective_td_lambda(self) -> float:
        if self.td_lambda is not None:
            return self.td_lambda
        return DEFAULT_TD_LAMBDA[self.players]

    @property
    def effective_games_per_update(self) -> int:
        if self.games_per_update is not None:
            return self.games_per_update
        return DEFAULT_GAMES_PER_UPDATE[self.players]

    @property
    def effective_tau_start(self) -> float:
        if self.tau_start is not None:
            return self.tau_start
        return COLD_TAU_START if self.init is None else WARM_TAU_START

    def __post_init__(self) -> None:
        for name in ('players', 'init_players'):
            value = getattr(self, name)
            if value is not None and not (
                MIN_PLAYERS_PER_GAME <= value <= MAX_PLAYERS_PER_GAME
            ):
                raise TrainingConfigurationError(
                    f'{name} must be from {MIN_PLAYERS_PER_GAME} '
                    f'to {MAX_PLAYERS_PER_GAME}'
                )
        if (self.init is None) != (self.init_players is None):
            raise TrainingConfigurationError(
                'init and init_players must be given together'
            )
        for name in (
            'updates',
            'anneal_updates',
            'games_per_update',
            'batch_size',
            'explore_flip_samples',
            'snapshot_every',
            'archive_size',
            'checkpoint_every',
            'finalists',
        ):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise TrainingConfigurationError(f'{name} must be at least one')
        if self.eval_every < 0:
            raise TrainingConfigurationError('eval_every must not be negative')
        for name in ('development_games', 'validation_games'):
            if getattr(self, name) < 2:
                raise TrainingConfigurationError(f'{name} must be at least two')
        if self.td_lambda is not None and not 0.0 <= self.td_lambda <= 1.0:
            raise TrainingConfigurationError('td_lambda must be between 0 and 1')
        if not 0.0 <= self.ema_decay < 1.0:
            raise TrainingConfigurationError('ema_decay must be in [0, 1)')
        for name in ('lr', 'tau_start', 'tau_end'):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise TrainingConfigurationError(f'{name} must be finite and positive')
        if self.random_state == self.validation_random_state:
            raise TrainingConfigurationError(
                'training and validation must use different random states'
            )
        if self.jobs != -1 and self.jobs < 1:
            raise TrainingConfigurationError('jobs must be -1 or at least one')
        if self.output is not None:
            if self.output.suffix != '.toml':
                raise TrainingConfigurationError('output must end in .toml')
            if self.output.resolve() == self.effective_checkpoint.resolve():
                raise TrainingConfigurationError(
                    'output and checkpoint must be different files'
                )


# Value model and TD(lambda) targets.


class ValueModel(nn.Module):
    """Win logits from one table size's ``NUM_FEATURES`` weights."""

    def __init__(
        self,
        generator: torch.Generator | None = None,
        initial: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if initial is None:
            weights = _INIT_SCALE * torch.randn(NUM_FEATURES, generator=generator)
        else:
            weights = torch.tensor(list(initial), dtype=torch.float32)
        self.weights = nn.Parameter(weights)

    def forward(self, features: Tensor) -> Tensor:
        """Logits for ``(states, features)``."""
        return features @ self.weights

    def export(self) -> Vector:
        with torch.no_grad():
            return tuple(self.weights.detach().tolist())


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


# Rollout task planning and batch assembly.


def _rounded(weights: Sequence[float]) -> Vector:
    return tuple(float(f'{w:.{_SIGNIFICANT_DIGITS}g}') for w in weights)


def _params(players: int, weights: Sequence[float]) -> Weights:
    """Bot parameters with ``weights`` at ``players``; other sizes are never consulted."""
    zeros = (0.0,) * NUM_FEATURES
    params = {f'weights_{size}': zeros for size in _ALL_SIZES}
    params[f'weights_{players}'] = tuple(float(w) for w in weights)
    return params


def _bot_spec(players: int, weights: Sequence[float]) -> BotSpec:
    return BotSpec(_CANDIDATE, ReinforcementBot, dict(_params(players, weights)))


def _load_bot_file(path: Path) -> BotSpec:
    try:
        spec = BotSpec.load(path)
    except ValueError as error:
        raise TrainingConfigurationError(str(error)) from error
    if spec.bot_type is not ReinforcementBot:
        raise TrainingConfigurationError(f'{path}: not a reinforcement bot file')
    return spec


def initial_weights(options: TrainingOptions) -> Vector | None:
    """The ``init_players`` weights of the ``init`` bot file, if warm-starting."""
    if options.init is None:
        return None
    spec = _load_bot_file(options.init)
    return cast('Vector', spec.params[f'weights_{options.init_players}'])


def write_output(path: Path, players: int, weights: Sequence[float]) -> None:
    """Replace ``weights_{players}`` in the bot file at ``path``, keeping other sizes.

    A missing file is created with zero weights for the other sizes.
    """
    params: dict[str, object]
    if path.exists():
        existing = _load_bot_file(path)
        name, params = existing.name, dict(existing.params)
    else:
        name, params = _CANDIDATE, dict[str, object](_params(players, weights))
    params[f'weights_{players}'] = tuple(float(w) for w in weights)
    BotSpec(name, ReinforcementBot, params).dump(path)


def _tau(options: TrainingOptions, update: int) -> float:
    """Exploration temperature, falling linearly over ``anneal_updates``."""
    progress = min(1.0, update / max(1, options.anneal_updates - 1))
    start = options.effective_tau_start
    return start + progress * (options.tau_end - start)


def _worker_count(jobs: int, games: int) -> int:
    if jobs == -1:
        workers = min(os.process_cpu_count() or 1, games)
        if sys.platform == 'win32':
            workers = min(workers, 61)
        return workers
    return min(jobs, games)


def _plan_league_game(
    rng: Random,
    options: TrainingOptions,
    tau: float,
    learner_spec: BotSpec,
    league: Sequence[BotSpec],
) -> GameTask:
    count = options.players
    if rng.random() < 0.5:
        learner_count = rng.randint(1, min(2, count - 1))  # Mixed league table.
    else:
        learner_count = rng.randint(count // 2 + 1, count)  # Majority/full self-play.
    seats = tuple(sorted(rng.sample(range(count), learner_count)))
    learner_set = set(seats)
    factories = tuple(
        learner_spec if seat in learner_set else rng.choice(league)
        for seat in range(count)
    )
    bot_random_states = tuple(rng.getrandbits(64) for _ in range(count))
    return GameTask(
        factories=factories,
        bot_random_states=bot_random_states,
        learners=seats,
        tau=tau,
        game_random_state=rng.getrandbits(64),
        flip_samples=options.explore_flip_samples,
    )


def _collect_episodes(
    rng: Random,
    options: TrainingOptions,
    tau: float,
    learner_spec: BotSpec,
    league: Sequence[BotSpec],
    pool: ProcessPoolExecutor | None,
) -> list[Episode]:
    tasks = [
        _plan_league_game(rng, options, tau, learner_spec, league)
        for _ in range(options.effective_games_per_update)
    ]
    if pool is None:
        return [play_game_task(task) for task in tasks]
    return list(pool.map(play_game_task, tasks, chunksize=1))


def build_batch(
    episodes: Sequence[Episode], target: nn.Module, td_lambda: float
) -> tuple[Tensor, Tensor]:
    """Features and lambda-return targets of every state."""
    features: list[tuple[float, ...]] = []
    spans: list[tuple[int, int, float]] = []
    for episode in episodes:
        share = 1.0 / len(episode.winners)
        for seat, states in episode.states.items():
            start = len(features)
            features.extend(states)
            spans.append(
                (start, len(features), share if seat in episode.winners else 0.0)
            )
    x = torch.tensor(features, dtype=torch.float32)
    with torch.no_grad():
        values = torch.sigmoid(target(x)).tolist()
    targets = [0.0] * len(features)
    for start, stop, outcome in spans:
        targets[start:stop] = td_lambda_returns(values[start:stop], outcome, td_lambda)
    return x, torch.tensor(targets, dtype=torch.float32)


# Checkpoint state and optimization.


@dataclass
class _Run:
    """Everything a checkpoint stores."""

    model: ValueModel
    target: ValueModel
    optimizer: torch.optim.Adam
    generator: torch.Generator
    rng: Random
    archive: list[Vector] = field(default_factory=list)
    finalists: list[tuple[float, Vector]] = field(default_factory=list)
    update: int = 0


def _protocol(
    options: TrainingOptions,
    presets: Mapping[str, BotSpec],
    initial: Vector | None,
) -> dict[str, Any]:
    """Settings that must not change between a checkpoint and its resumption."""
    return {
        'version': _PROTOCOL_VERSION,
        'features': list(FEATURE_NAMES),
        'players': options.players,
        'initial_weights': None if initial is None else list(initial),
        'anneal_updates': options.anneal_updates,
        'games_per_update': options.effective_games_per_update,
        'td_lambda': options.effective_td_lambda,
        'lr': options.lr,
        'batch_size': options.batch_size,
        'ema_decay': options.ema_decay,
        'tau_start': options.effective_tau_start,
        'tau_end': options.tau_end,
        'explore_flip_samples': options.explore_flip_samples,
        'snapshot_every': options.snapshot_every,
        'archive_size': options.archive_size,
        'eval_every': options.eval_every,
        'development_games': options.development_games,
        'finalists': options.finalists,
        'random_state': options.random_state,
        'league': {name: presets[name].sha256 for name in _LEAGUE_PRESETS},
    }


def _new_run(options: TrainingOptions, initial: Vector | None) -> _Run:
    rng = Random(options.random_state)
    generator = torch.Generator().manual_seed(rng.getrandbits(64))
    model = ValueModel(generator, initial)
    target = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=options.lr)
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
    path = options.effective_checkpoint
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


def _load(
    options: TrainingOptions, protocol: Mapping[str, Any], initial: Vector | None
) -> _Run:
    path = options.effective_checkpoint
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
        run = _new_run(options, initial)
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


def _fit(run: _Run, options: TrainingOptions, batch: tuple[Tensor, Tensor]) -> float:
    """One pass over ``batch`` in shuffled minibatches; return the mean loss."""
    x, targets = batch
    order = torch.randperm(len(x), generator=run.generator)
    total = 0.0
    for start in range(0, len(x), options.batch_size):
        chosen = order[start : start + options.batch_size]
        logits = run.model(x[chosen])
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
    weights: Sequence[float],
    presets: Mapping[str, BotSpec],
    *,
    players: int,
    games: int,
    random_state: int,
    jobs: int,
    progress: bool = False,
) -> TournamentResult:
    fillers = list(islice(cycle(_VALIDATION_FILLERS), players - 2))
    lineup: dict[str, Bot | BotSpec] = {
        _CANDIDATE: _bot_spec(players, weights),
        _BASELINE: presets['decision'],
        **dict(zip(number_duplicates(fillers), (presets[name] for name in fillers))),
    }
    return run_tournament(
        lineup,
        games=games,
        players_per_game=players,
        rules=Rules(),
        random_state=random_state,
        jobs=jobs,
        confidence=_CONFIDENCE,
        progress=progress,
    )


def _development_score(
    weights: Sequence[float], presets: Mapping[str, BotSpec], options: TrainingOptions
) -> float:
    """Rank candidates on a fixed development schedule, never on held-out seeds."""
    rng = Random(f'reinforcement-development:{options.players}:{options.random_state}')
    result = _tournament(
        weights,
        presets,
        players=options.players,
        games=options.development_games,
        random_state=rng.getrandbits(64),
        jobs=options.jobs,
    )
    return paired_win_rate_difference(result.games, _CANDIDATE, _BASELINE).value


@dataclass(frozen=True)
class ValidationReport:
    """Held-out tournament results for the selected candidate."""

    players: int
    games: int
    win_rate_difference: Estimate
    rating_difference: Estimate
    gate_passed: bool


def validate(
    weights: Sequence[float], presets: Mapping[str, BotSpec], options: TrainingOptions
) -> ValidationReport:
    """Test ``weights`` on held-out schedules against ``decision`` at ``players``."""
    rng = Random(
        f'reinforcement-held-out:{options.players}:{options.validation_random_state}'
    )
    players, games = options.players, options.validation_games
    result = _tournament(
        weights,
        presets,
        players=players,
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
    passed = wins.low > 0 and rating_est.low > 0
    print(
        f'Held-out validation vs. Decision, {players} players ({games:,} games, '
        f'95% intervals): '
        f'win rate {wins.value:+.2%} [{wins.low:+.2%}, {wins.high:+.2%}]; '
        f'rating {rating_est.value:+.1f} [{rating_est.low:+.1f}, {rating_est.high:+.1f}]; '
        f'gate {"passed" if passed else "not met"}.',
        flush=True,
    )
    return ValidationReport(players, games, wins, rating_est, passed)


def _log(options: TrainingOptions, message: str) -> None:
    if not options.quiet:
        print(message, file=sys.stderr, flush=True)


def train(options: TrainingOptions = TrainingOptions()) -> Vector:
    """Train or resume one table size, select on development games, validate held-out.

    Returns the selected ``weights_{players}`` and, with ``output``, writes them
    into that bot file.
    """
    presets = {
        name: resolve(name)
        for name in dict.fromkeys((*_LEAGUE_PRESETS, *_VALIDATION_FILLERS))
    }
    if options.output is not None and options.output.exists():
        _load_bot_file(options.output)  # Fail before training, not after.
    initial = initial_weights(options)
    protocol = _protocol(options, presets, initial)
    run = (
        _load(options, protocol, initial)
        if options.effective_checkpoint.exists()
        else _new_run(options, initial)
    )
    if options.updates < run.update:
        raise TrainingConfigurationError(
            f'updates ({options.updates}) is below the checkpoint count ({run.update})'
        )
    preset_pool = [presets[name] for name in _LEAGUE_PRESETS]
    players = options.players
    workers = _worker_count(options.jobs, options.effective_games_per_update)

    with ExitStack() as stack:
        pool: ProcessPoolExecutor | None = None
        if workers > 1 and run.update < options.updates:
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=multiprocessing.get_context('spawn'),
                )
            )

        while run.update < options.updates:
            tau = _tau(options, run.update)
            learner_spec = _bot_spec(players, run.model.export())
            league = [
                *preset_pool,
                *(_bot_spec(players, weights) for weights in run.archive),
            ]
            episodes = _collect_episodes(
                run.rng, options, tau, learner_spec, league, pool
            )
            batch = build_batch(episodes, run.target, options.effective_td_lambda)
            loss = _fit(run, options, batch)
            run.update += 1

            if run.update % options.snapshot_every == 0:
                run.archive.append(run.model.export())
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
            if (
                run.update % options.checkpoint_every == 0
                or run.update == options.updates
            ):
                _save(run, options, protocol)

    final = _rounded(run.target.export())
    saved_scores = {weights: score for score, weights in run.finalists}
    final_score = saved_scores.get(final)
    if final_score is None:
        final_score = _development_score(final, presets, options)
    _, selected = max([(final_score, final), *run.finalists], key=lambda item: item[0])
    validate(selected, presets, options)
    if options.output is not None:
        write_output(options.output, players, selected)
    return selected


def main(argv: Sequence[str] | None = None) -> None:
    defaults = TrainingOptions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--players',
        type=int,
        default=defaults.players,
        help='table size to train (default %(default)s)',
    )
    parser.add_argument(
        '--init',
        type=Path,
        help='bot file to warm-start from; requires --init-players',
    )
    parser.add_argument(
        '--init-players',
        type=int,
        help='table size whose weights in --init to start from',
    )
    parser.add_argument(
        '--checkpoint',
        type=Path,
        help='checkpoint file (default reinforcement-<players>p.pt)',
    )
    parser.add_argument(
        '--output',
        type=Path,
        help='bot .toml file whose weights_<players> to replace (created if missing)',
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
        '--games-per-update',
        type=int,
        help='games per update (default by table size: '
        + ', '.join(f'{n}p {g}' for n, g in DEFAULT_GAMES_PER_UPDATE.items())
        + ')',
    )
    parser.add_argument(
        '--td-lambda',
        type=float,
        help='TD(lambda) per recorded state (default by table size: '
        + ', '.join(f'{n}p {v}' for n, v in DEFAULT_TD_LAMBDA.items())
        + ')',
    )
    parser.add_argument('--lr', type=float, default=defaults.lr)
    parser.add_argument('--batch-size', type=int, default=defaults.batch_size)
    parser.add_argument('--ema-decay', type=float, default=defaults.ema_decay)
    parser.add_argument(
        '--tau-start',
        type=float,
        help=f'starting exploration temperature (default {COLD_TAU_START}, '
        f'or {WARM_TAU_START} with --init)',
    )
    parser.add_argument('--tau-end', type=float, default=defaults.tau_end)
    parser.add_argument(
        '--explore-flip-samples',
        type=int,
        default=defaults.explore_flip_samples,
        help='Flip Three rollout samples during Boltzmann exploration',
    )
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
        '--validation-games',
        type=int,
        default=defaults.validation_games,
        help='held-out validation games',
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
    try:
        options = TrainingOptions(**args)
        weights = train(options)
    except TrainingConfigurationError as error:
        parser.error(str(error))
    print()
    print(
        tomli_w.dumps({'params': {f'weights_{options.players}': list(weights)}}),
        end='',
    )


if __name__ == '__main__':
    main()
