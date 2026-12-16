"""Options and terminal output for ``flip7 tournament``.

Unlike ``flip7 play``, which only has a window, a tournament runs in the
terminal or the window with the same options, so they are parsed here once and
the window receives the resulting :class:`TournamentOptions`.
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from flip_seven_bots.bots.files import BotSpec
from flip_seven_bots.bots.library import number_duplicates, resolve

from .config import TournamentOptions as TournamentOptions  # noqa: PLC0414
from .core import (
    DEFAULT_JOBS,
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    max_table_size,
)
from .ratings import (
    DEFAULT_CONFIDENCE,
    DEFAULT_INITIAL_RATING,
    DEFAULT_K_FACTOR,
    DEFAULT_K_HALF_LIFE,
)
from .storage import save_results as save_results  # noqa: PLC0414

DEFAULT_BOTS = ('threshold-20', 'threshold-30', 'expected', 'decision')
DEFAULT_GAMES = 1000
BOT_HELP = 'a bot name or .toml path (list names with flip7 bots)'


def named_bot(text: str) -> BotSpec:
    """Load ``[NAME=]BOT``, where BOT is a bot name or a ``.toml`` path."""
    try:
        return resolve(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f'{value!r} is not a whole number') from None
    if number < 1:
        raise argparse.ArgumentTypeError('must be at least one')
    return number


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f'{value!r} is not a number') from None
    if number <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def _jobs(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f'{value!r} is not a whole number') from None
    if number != -1 and number < 1:
        raise argparse.ArgumentTypeError('must be -1 or at least one')
    return number


@dataclass(frozen=True)
class TournamentLaunch:
    """Parsed ``flip7 tournament`` command: settings plus where to show them."""

    options: TournamentOptions
    gui: bool = False
    show_setup: bool = False


def parse_options(argv: Sequence[str] | None = None) -> TournamentOptions:
    """Parse tournament settings; ``None`` reads the process command line.

    Bots keep the order given and duplicate names are numbered. Without
    ``--bot`` options, the default lineup is used. ``--brutal`` implies With A
    Vengeance. Window flags are rejected; use :func:`parse_launch` for those.
    """
    parser = _parser(launch=False)
    return _options(parser, parser.parse_args(argv))


def parse_launch(argv: Sequence[str] | None = None) -> TournamentLaunch:
    """Parse the full ``flip7 tournament`` command, including window flags.

    No arguments opens the setup screen. Tournament options run in the
    terminal unless ``--gui`` is given. Use ``--gui --setup`` to prefill the
    setup screen instead of starting the configured tournament immediately.
    """
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = _parser(launch=True)
    args = parser.parse_args(args_list)
    if (args.setup or args.no_setup) and not args.gui:
        parser.error('--setup and --no-setup require --gui')
    gui = args.gui or not args_list
    options = _options(parser, args)
    settings_given = any(arg != '--gui' for arg in args_list)
    return TournamentLaunch(
        options,
        gui=gui,
        show_setup=gui and (args.setup or (not args.no_setup and not settings_given)),
    )


def _parser(*, launch: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='flip7 tournament',
        description=(
            'Open the tournament setup window with no arguments. Pass tournament '
            'options to run in the terminal, or add --gui to watch in the window.'
        ),
    )
    if launch:
        parser.add_argument(
            '--gui', action='store_true', help='use the window with tournament options'
        )
        setup = parser.add_mutually_exclusive_group()
        setup.add_argument(
            '--setup', action='store_true', help='show setup (with --gui)'
        )
        setup.add_argument(
            '--no-setup', action='store_true', help='skip setup (with --gui)'
        )
    parser.add_argument(
        '--bot',
        dest='bots',
        action='append',
        type=named_bot,
        metavar='[NAME=]BOT',
        help=f'add {BOT_HELP} (default lineup: {", ".join(DEFAULT_BOTS)})',
    )
    parser.add_argument(
        '--games',
        type=_positive_int,
        default=DEFAULT_GAMES,
        metavar='N',
        help='number of games to play (default: %(default)s)',
    )
    parser.add_argument(
        '--players-per-game',
        type=_positive_int,
        metavar='N',
        help=(
            'bots seated in each game, chosen at random '
            f'(default: all, up to {MAX_PLAYERS_PER_GAME})'
        ),
    )
    parser.add_argument(
        '--random-state', type=int, help='random state for seating, decks, and bots'
    )
    parser.add_argument(
        '--jobs',
        type=_jobs,
        default=DEFAULT_JOBS,
        metavar='N',
        help='parallel game workers; -1 uses all available CPUs (default: %(default)s)',
    )
    parser.add_argument(
        '--vengeance', action='store_true', help='play With a Vengeance'
    )
    parser.add_argument(
        '--brutal', action='store_true', help='play With a Vengeance in Brutal Mode'
    )
    parser.add_argument(
        '--k-factor',
        type=_positive_float,
        default=DEFAULT_K_FACTOR,
        metavar='K',
        help='starting Elo K-factor (default: %(default)s)',
    )
    k_schedule = parser.add_mutually_exclusive_group()
    k_schedule.add_argument(
        '--k-half-life',
        type=_positive_float,
        default=DEFAULT_K_HALF_LIFE,
        metavar='N',
        help="games after which a bot's Elo K-factor halves (default: %(default)s)",
    )
    k_schedule.add_argument(
        '--constant-k', action='store_true', help='keep the Elo K-factor constant'
    )
    parser.add_argument(
        '--initial-rating',
        type=float,
        default=DEFAULT_INITIAL_RATING,
        metavar='R',
        help='starting Elo rating (default: %(default)s)',
    )
    parser.add_argument(
        '--output',
        type=Path,
        metavar='DIR',
        help='save games.csv and summary.csv in this folder',
    )
    parser.add_argument('--quiet', action='store_true', help='hide the progress bar')
    parser.add_argument(
        '--plots', action='store_true', help='save HTML plots (requires --output)'
    )
    return parser


def _options(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> TournamentOptions:
    if args.plots and args.output is None:
        parser.error('--plots requires --output')

    try:
        loaded: list[BotSpec] = args.bots or [resolve(name) for name in DEFAULT_BOTS]
    except ValueError as error:
        parser.error(str(error))
    if len(loaded) < MIN_PLAYERS_PER_GAME:
        parser.error(f'a tournament needs at least {MIN_PLAYERS_PER_GAME} bots')
    names = number_duplicates([bot.name for bot in loaded])
    bots = dict(zip(names, loaded))
    largest = max_table_size(len(bots))
    table = args.players_per_game
    if table is not None and not MIN_PLAYERS_PER_GAME <= table <= largest:
        parser.error(
            f'--players-per-game must be between {MIN_PLAYERS_PER_GAME} and {largest}'
        )
    return TournamentOptions(
        bots=bots,
        games=args.games,
        players_per_game=args.players_per_game,
        random_state=args.random_state,
        vengeance=args.vengeance or args.brutal,
        brutal=args.brutal,
        k_factor=args.k_factor,
        initial_rating=args.initial_rating,
        output=args.output,
        k_half_life=None if args.constant_k else args.k_half_life,
        jobs=args.jobs,
        quiet=args.quiet,
        plots=args.plots,
    )


def format_summary(summary: pd.DataFrame) -> str:
    """Render a tournament summary as an aligned text table, with intervals as ranges."""
    table = summary.drop(columns=['rating_low', 'rating_high'])
    table.insert(
        list(table.columns).index('rating') + 1,
        f'{DEFAULT_CONFIDENCE:.0%} interval',
        [
            '-' if pd.isna(low) else f'{low:.0f}-{high:.0f}'
            for low, high in zip(summary['rating_low'], summary['rating_high'])
        ],
    )
    return table.to_string(
        formatters={
            'win_rate': '{:.0%}'.format,
            'mean_place': '{:.2f}'.format,
            'mean_score': '{:.1f}'.format,
            'rating': '{:.0f}'.format,
            'elo': '{:.0f}'.format,
        },
        na_rep='-',
    )


def run(options: TournamentOptions) -> None:
    """Run a tournament with a progress bar, print the summary, and optionally save CSVs."""
    print(options.describe())
    result = options.run(progress=not options.quiet)
    print(format_summary(result.summary))
    if options.output is not None:
        games, summary = save_results(result, options.output, options)
        print(f'Saved {games} and {summary}')
