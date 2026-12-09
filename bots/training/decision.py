"""Tune DecisionBot against the other bots in the default tournament lineup."""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import optuna
from optuna.trial import FrozenTrial, TrialState

from flip_seven_bots.bots import Bot, BotSpec, DecisionBot, resolve
from flip_seven_bots.game import MAX_PLAYERS, Rules
from flip_seven_bots.tournament import run_tournament

_OPPONENTS = ('threshold-20', 'threshold-30', 'expected')
_CANDIDATE = 'Decision'
_BASELINE = (0.0, 0.0)
_BASELINE_NAME = 'Baseline'
_PARAMETERS = ('losing_aggression', 'winning_conservativeness')
_VALIDATION_ALPHA = 0.05


@dataclass(frozen=True, kw_only=True)
class TrainingOptions:
    """Settings shared by Python callers and the command line."""

    storage: Path = Path('decision-study.sqlite3')
    trials: int = 30
    search_games: int = 1500
    validation_games: int = 10000
    finalists: int = 3
    random_state: int = 42
    validation_random_state: int = 43
    jobs: int = -1
    quiet: bool = False

    def __post_init__(self) -> None:
        for name in ('trials', 'search_games', 'validation_games', 'finalists'):
            if getattr(self, name) < 1:
                raise TrainingConfigurationError(f'{name} must be at least one')
        if self.finalists >= MAX_PLAYERS:
            raise TrainingConfigurationError(
                f'finalists must be at most {MAX_PLAYERS - 1} to leave room for the baseline'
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
class Rating:
    value: float
    low: float
    high: float


def _decision_bot(params: tuple[float, float]) -> DecisionBot:
    aggression, conservativeness = params
    return DecisionBot(
        losing_aggression=aggression, winning_conservativeness=conservativeness
    )


def evaluate(
    params: tuple[float, float],
    opponents: dict[str, BotSpec],
    *,
    games: int,
    random_state: int,
    jobs: int,
    progress: bool,
) -> Rating:
    bots: dict[str, Bot | BotSpec] = dict(opponents)
    bots[_CANDIDATE] = _decision_bot(params)
    summary = run_tournament(
        bots,
        games=games,
        rules=Rules(),
        random_state=random_state,
        jobs=jobs,
        progress=progress,
    ).summary
    value, low, high = summary.loc[
        _CANDIDATE, ['rating', 'rating_low', 'rating_high']
    ].to_numpy(dtype=float)
    if not (
        isfinite(low) and isfinite(value) and isfinite(high) and low <= value <= high
    ):
        raise ValueError('tournament did not produce a finite rating and interval')
    return Rating(float(value), float(low), float(high))


def _completed_rating(trial: FrozenTrial) -> float:
    value = trial.value
    if value is None:
        raise ValueError(f'completed trial {trial.number} is missing its rating')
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
        f'{confidence:.2%} Bonferroni-adjusted intervals vs. baseline)',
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
        difference, low, high = result.differences.loc[
            (name, _BASELINE_NAME), ['difference', 'difference_low', 'difference_high']
        ].to_numpy(dtype=float)
        if not (
            isfinite(low)
            and isfinite(difference)
            and isfinite(high)
            and low <= difference <= high
        ):
            raise ValueError(f'validation did not produce a finite interval for {name}')
        print(f'{name} vs. baseline: {difference:+.1f} [{low:+.1f}, {high:+.1f}]')
        if low > 0 and difference > best:
            best, recommendation = difference, params
    return recommendation


def train(options: TrainingOptions = TrainingOptions()) -> tuple[float, float]:
    """Run the study and return the recommended (aggression, conservativeness)."""
    opponents = {name: resolve(name) for name in _OPPONENTS}
    protocol = {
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
        rating = evaluate(
            params,
            opponents,
            games=options.search_games,
            random_state=options.random_state,
            jobs=options.jobs,
            progress=not options.quiet,
        )
        trial.set_user_attr('rating_low', rating.low)
        trial.set_user_attr('rating_high', rating.high)
        return rating.value

    def report_completion(study: optuna.Study, trial: FrozenTrial) -> None:
        nonlocal completed_count
        if trial.state is not TrialState.COMPLETE:
            return
        completed_count += 1
        if not options.quiet:
            print(
                f'Search trial {completed_count}/{options.trials} finished: '
                f'rating {_completed_rating(trial):.1f} (best {study.best_value:.1f})',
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
        key=_completed_rating,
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
