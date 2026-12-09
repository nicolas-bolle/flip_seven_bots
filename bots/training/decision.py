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
from flip_seven_bots.game import Rules
from flip_seven_bots.tournament import run_tournament

_OPPONENTS = ('threshold-20', 'threshold-30', 'expected')
_CANDIDATE = 'Decision'
_BASELINE = (0.0, 0.0)
_PARAMETERS = ('losing_aggression', 'winning_conservativeness')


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


def evaluate(
    params: tuple[float, float],
    opponents: dict[str, BotSpec],
    *,
    games: int,
    random_state: int,
    jobs: int,
    progress: bool,
) -> Rating:
    aggression, conservativeness = params
    bots: dict[str, Bot | BotSpec] = dict(opponents)
    bots[_CANDIDATE] = DecisionBot(
        losing_aggression=aggression, winning_conservativeness=conservativeness
    )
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
    finalists = {_BASELINE: None}
    for trial in ranked:
        if len(finalists) > options.finalists:
            break
        params = (
            float(trial.params[_PARAMETERS[0]]),
            float(trial.params[_PARAMETERS[1]]),
        )
        finalists[params] = None

    def validate(params: tuple[float, float], index: int) -> Rating:
        if not options.quiet:
            print(f'Validation {index}/{len(finalists)}: {params}', file=sys.stderr)
        rating = evaluate(
            params,
            opponents,
            games=options.validation_games,
            random_state=options.validation_random_state,
            jobs=options.jobs,
            progress=not options.quiet,
        )
        print(f'{params}: {rating.value:.1f} [{rating.low:.1f}, {rating.high:.1f}]')
        return rating

    print(f'Validation ({options.validation_games} games per candidate; 95% intervals)')
    baseline = validate(_BASELINE, 1)
    best = baseline
    recommendation = _BASELINE
    for index, params in enumerate(finalists, 1):
        if params == _BASELINE:
            continue
        rating = validate(params, index)
        if rating.low > baseline.high and rating.value > best.value:
            best, recommendation = rating, params
    return recommendation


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
