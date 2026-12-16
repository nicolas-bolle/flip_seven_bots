from pathlib import Path

import pytest

from flip_seven_bots.bots import ExpectedValueBot, RandomBot, ThresholdBot
from flip_seven_bots.gui.play.options import MAX_PLAYERS_PER_GAME, parse_options


def test_no_options_gives_the_default_table() -> None:
    options = parse_options([])
    assert options.random_state is None
    assert options.bug_dir == Path('bug_reports')
    seats = options.seats
    assert [seat.name for seat in seats] == [
        'Human',
        'Nile',
        'Decision',
        'Expected value',
    ]
    assert [seat.bot is None for seat in seats] == [True, False, False, False]
    assert [seat.source for seat in seats] == [None, 'nile', 'decision', 'expected']
    assert options.show_setup and not options.vengeance and not options.brutal


def test_seats_follow_option_order() -> None:
    seats = parse_options(
        [
            '--bot',
            'random',
            '--human',
            'Ann',
            '--bot',
            'threshold-20',
            '--human',
            'Ben',
            '--bot',
            'expected',
        ]
    ).seats
    assert [seat.name for seat in seats] == [
        'Random',
        'Ann',
        'Threshold 20',
        'Ben',
        'Expected value',
    ]
    assert isinstance(seats[0].bot, RandomBot)
    assert seats[1].bot is None
    assert isinstance(seats[2].bot, ThresholdBot) and seats[2].bot.threshold == 20
    assert isinstance(seats[4].bot, ExpectedValueBot)


def test_a_table_can_be_all_bots() -> None:
    seats = parse_options(['--bot', 'random', '--bot', 'threshold-30']).seats
    assert all(seat.bot is not None for seat in seats)


def test_duplicate_names_are_numbered() -> None:
    seats = parse_options(['--human', 'Ann', '--human', 'Ann', '--bot', 'random']).seats
    assert [seat.name for seat in seats] == ['Ann 1', 'Ann 2', 'Random']


@pytest.mark.parametrize(
    'argv',
    [
        ['--bot', 'chess'],
        ['--bot', 'threshold:30'],
        ['--bot', 'missing.toml'],
        ['--human', ' '],
        ['--bot', 'random'],
        ['--bot', 'random'] * (MAX_PLAYERS_PER_GAME + 1),
    ],
    ids=[
        'unknown',
        'old-spec',
        'missing-file',
        'blank-name',
        'too-few',
        'too-many',
    ],
)
def test_invalid_options_are_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_options(argv)


def test_seed_and_bug_folder_can_be_set() -> None:
    options = parse_options(['--random-state', '7', '--bug-dir', 'reports/flip'])
    assert options.random_state == 7
    assert options.bug_dir == Path('reports/flip')
    assert not options.show_setup


def test_setup_flags_override_the_options_given_default() -> None:
    options = parse_options(
        [
            '--setup',
            '--bot',
            'rival=threshold-20',
            '--bot',
            'random',
            '--random-state',
            '7',
        ]
    )
    assert options.show_setup
    assert options.seats[0].name == 'rival'
    assert options.seats[0].source == 'threshold-20'
    assert not parse_options(['--no-setup']).show_setup


@pytest.mark.parametrize(
    ('flag', 'brutal'), [('--vengeance', False), ('--brutal', True)]
)
def test_mode_flags_skip_setup_with_default_players(flag: str, brutal: bool) -> None:
    options = parse_options([flag])
    assert options.vengeance and options.brutal is brutal
    assert not options.show_setup
    assert [seat.name for seat in options.seats] == [
        'Human',
        'Nile',
        'Decision',
        'Expected value',
    ]
