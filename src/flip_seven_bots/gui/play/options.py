"""Command-line options for the game window."""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from flip_seven_bots.bots.library import number_duplicates, resolve
from flip_seven_bots.game import MAX_PLAYERS_PER_GAME, MIN_PLAYERS_PER_GAME

from .table import Seat


@dataclass(frozen=True)
class Options:
    """Parsed launch settings, including whether to show interactive setup."""

    seats: list[Seat]
    random_state: int | None
    bug_dir: Path
    vengeance: bool
    brutal: bool
    show_setup: bool


DEFAULT_BOTS = ('nile', 'decision', 'expected')


def default_seats() -> list[Seat]:
    """Create a human seat and the default bot seats.

    Raises ``ValueError`` if the default bots cannot be loaded.
    """
    return [Seat('Human'), *(bot_seat(name) for name in DEFAULT_BOTS)]


def bot_seat(text: str) -> Seat:
    """A seat for ``[NAME=]BOT``; raises ``ValueError`` for an unknown or invalid bot."""
    loaded = resolve(text)
    return Seat(loaded.name, loaded(None), loaded.source)


def _bot_seat_option(text: str) -> Seat:
    try:
        return bot_seat(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _human_seat(name: str) -> Seat:
    if not name.strip():
        raise argparse.ArgumentTypeError('a human player needs a name')
    return Seat(name.strip())


def _number_duplicates(seats: list[Seat]) -> list[Seat]:
    names = number_duplicates([seat.name for seat in seats])
    return [replace(seat, name=name) for name, seat in zip(names, seats)]


def parse_options(argv: Sequence[str] | None = None) -> Options:
    """Parse launch options; ``None`` reads the process command line.

    Seats follow option order, defaulting to a human and two bots. No
    arguments opens setup; any supplied options launch directly. ``--brutal``
    implies With a Vengeance.
    """
    parser = argparse.ArgumentParser(
        prog='flip7 play',
        description=(
            'Play Flip 7 at one screen. Seats are filled in the order the options '
            'are given; players take turns at the same keyboard and mouse. With no '
            'options, configure the game on the setup screen.'
        ),
    )
    parser.add_argument(
        '--human',
        dest='seats',
        action='append',
        type=_human_seat,
        metavar='NAME',
        help='add a human player',
    )
    parser.add_argument(
        '--bot',
        dest='seats',
        action='append',
        type=_bot_seat_option,
        metavar='[NAME=]BOT',
        help='add a bot name or .toml path (list names with flip7 bots)',
    )
    parser.add_argument(
        '--random-state',
        type=int,
        help='random state for the decks, so games can be repeated (bots stay random)',
    )
    parser.add_argument(
        '--bug-dir',
        type=Path,
        default=Path('bug_reports'),
        metavar='PATH',
        help='folder for bug and crash reports (default: %(default)s)',
    )
    parser.add_argument(
        '--vengeance', action='store_true', help='play With a Vengeance'
    )
    parser.add_argument(
        '--brutal', action='store_true', help='play With a Vengeance in Brutal Mode'
    )
    setup = parser.add_mutually_exclusive_group()
    setup.add_argument('--setup', action='store_true', help='show the setup screen')
    setup.add_argument('--no-setup', action='store_true', help='start immediately')
    args = parser.parse_args(argv)
    seats: list[Seat] | None = args.seats
    if not seats:
        try:
            seats = default_seats()
        except ValueError as error:
            parser.error(str(error))
    elif len(seats) < MIN_PLAYERS_PER_GAME:
        parser.error(f'a game needs at least {MIN_PLAYERS_PER_GAME} players')
    elif len(seats) > MAX_PLAYERS_PER_GAME:
        parser.error(f'at most {MAX_PLAYERS_PER_GAME} players fit on the screen')
    show_setup = args.setup or (
        not args.no_setup and not (sys.argv[1:] if argv is None else argv)
    )
    return Options(
        _number_duplicates(seats),
        args.random_state,
        args.bug_dir,
        args.vengeance or args.brutal,
        args.brutal,
        show_setup,
    )
