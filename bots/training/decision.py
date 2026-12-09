"""Tune DecisionBot against the other bots in the default tournament lineup."""

import argparse
import sys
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


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be at least one')
    return number


def _completed_rating(trial: FrozenTrial) -> float:
    value = trial.value
    if value is None:
        raise ValueError(f'completed trial {trial.number} is missing its rating')
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', type=Path, default=Path('decision-study.sqlite3'))
    parser.add_argument(
        '--trials',
        type=_positive,
        default=30,
        help='total completed search trials, including the baseline',
    )
    parser.add_argument('--search-games', type=_positive, default=1500)
    parser.add_argument('--validation-games', type=_positive, default=10000)
    parser.add_argument(
        '--finalists',
        type=_positive,
        default=3,
        help='number of nonbaseline settings to validate',
    )
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument('--validation-random-state', type=int, default=43)
    parser.add_argument('--jobs', type=int, default=-1)
    parser.add_argument('--quiet', action='store_true', help='hide progress bars')
    args = parser.parse_args()
    if args.random_state == args.validation_random_state:
        parser.error('search and validation must use different random states')
    if args.jobs != -1 and args.jobs < 1:
        parser.error('--jobs must be -1 or at least one')

    opponents = {name: resolve(name) for name in _OPPONENTS}
    protocol = {
        'games': args.search_games,
        'random_state': args.random_state,
        'opponents': {name: bot.sha256 for name, bot in opponents.items()},
    }
    study = optuna.create_study(
        study_name='decision',
        storage=f'sqlite:///{args.storage.resolve().as_posix()}',
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=args.random_state % (2**32)),
        load_if_exists=True,
    )
    previous_protocol = study.user_attrs.get('search_protocol')
    if previous_protocol is None and not study.trials:
        study.set_user_attr('search_protocol', protocol)
    elif previous_protocol != protocol:
        parser.error(
            'search settings differ from the saved study; use a new --storage file'
        )

    def objective(trial: optuna.Trial) -> float:
        params = (
            trial.suggest_float(_PARAMETERS[0], 0.0, 100.0),
            trial.suggest_float(_PARAMETERS[1], 0.0, 100.0),
        )
        if not args.quiet:
            print(f'Search trial {trial.number + 1}: {params}', file=sys.stderr)
        rating = evaluate(
            params,
            opponents,
            games=args.search_games,
            random_state=args.random_state,
            jobs=args.jobs,
            progress=not args.quiet,
        )
        trial.set_user_attr('rating_low', rating.low)
        trial.set_user_attr('rating_high', rating.high)
        return rating.value

    completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    if len(completed) < args.trials:
        study.enqueue_trial(dict(zip(_PARAMETERS, _BASELINE)), skip_if_exists=True)
        study.optimize(objective, n_trials=args.trials - len(completed))

    ranked = sorted(
        study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)),
        key=_completed_rating,
        reverse=True,
    )
    finalists = {_BASELINE: None}
    for trial in ranked:
        if len(finalists) > args.finalists:
            break
        params = (
            float(trial.params[_PARAMETERS[0]]),
            float(trial.params[_PARAMETERS[1]]),
        )
        finalists[params] = None

    def validate(params: tuple[float, float], index: int) -> Rating:
        if not args.quiet:
            print(f'Validation {index}/{len(finalists)}: {params}', file=sys.stderr)
        rating = evaluate(
            params,
            opponents,
            games=args.validation_games,
            random_state=args.validation_random_state,
            jobs=args.jobs,
            progress=not args.quiet,
        )
        print(f'{params}: {rating.value:.1f} [{rating.low:.1f}, {rating.high:.1f}]')
        return rating

    print(f'Validation ({args.validation_games} games per candidate; 95% intervals)')
    baseline = validate(_BASELINE, 1)
    best = baseline
    recommendation = _BASELINE
    for index, params in enumerate(finalists, 1):
        if params == _BASELINE:
            continue
        rating = validate(params, index)
        if rating.low > baseline.high and rating.value > best.value:
            best, recommendation = rating, params

    print('\nRecommended settings:')
    print('[params]')
    for name, value in zip(_PARAMETERS, recommendation):
        print(f'{name} = {value}')


if __name__ == '__main__':
    main()
