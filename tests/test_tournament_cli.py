import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import pytest

from flip_seven_bots.bots import BotSpec, RandomBot, ThresholdBot, resolve
from flip_seven_bots.game import (
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    VengeanceRules,
)
from flip_seven_bots.tournament import TournamentResult, play_tournament, run_tournament
from flip_seven_bots.tournament.cli import (
    parse_launch,
    parse_options,
    run,
)


def test_default_lineup_and_settings() -> None:
    options = parse_options([])
    assert list(options.bots) == [
        'Threshold 20',
        'Threshold 30',
        'Expected value',
        'Decision',
    ]
    assert (options.games, options.players_per_game, options.rules) == (
        1000,
        None,
        None,
    )
    assert options.jobs == -1
    assert parse_options(['--jobs', '-1']).jobs == -1
    assert parse_options(['--jobs', '2']).jobs == 2


def test_bots_take_optional_names_and_duplicates_are_numbered() -> None:
    options = parse_options(
        [
            '--bot',
            'threshold-20',
            '--bot',
            'threshold-20',
            '--bot',
            'careful=threshold-40',
            '--bot',
            'random',
            '--brutal',
            '--games',
            '7',
            '--players-per-game',
            '3',
        ]
    )
    assert list(options.bots) == [
        'Threshold 20 1',
        'Threshold 20 2',
        'careful',
        'Random',
    ]
    careful = options.bots['careful']
    assert isinstance(careful, BotSpec) and careful.source == 'threshold-40'
    assert careful.bot_type is ThresholdBot and careful.params['threshold'] == 40
    assert isinstance(options.rules, VengeanceRules) and options.rules.brutal
    assert (
        options.describe() == '4 bots, 7 games of 3 players, With a Vengeance (Brutal)'
    )


@pytest.mark.parametrize(
    'argv',
    [
        ['--bot', 'random'],
        ['--bot', 'chess', '--bot', 'random'],
        ['--bot', 'threshold:20', '--bot', 'random'],
        ['--bot', '=random', '--bot', 'random'],
        ['--games', '0'],
        ['--jobs', '0'],
        ['--jobs', '-2'],
        ['--players-per-game', '6'],
        ['--players-per-game', '1'],
        ['--bot', 'random'] * 11 + ['--players-per-game', '11'],
        ['--k-factor', '0'],
        ['--constant-k', '--k-half-life', '5'],
    ],
    ids=[
        'one-bot',
        'unknown',
        'old-spec',
        'blank-name',
        'no-games',
        'no-workers',
        'invalid-negative-workers',
        'table-too-big',
        'table-too-small',
        'table-over-player-limit',
        'k',
        'k-schedule',
    ],
)
def test_invalid_options_are_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_options(argv)


def test_run_prints_progress_and_summary_and_saves_results(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    run(
        parse_options(
            [
                '--bot',
                'threshold-20',
                '--bot',
                'mine=threshold-30',
                '--games',
                '3',
                '--random-state',
                '1',
                '--output',
                str(tmp_path / 'out'),
                '--plots',
            ]
        )
    )
    out, err = capsys.readouterr()
    assert out.startswith('2 bots, 3 games of 2 players, Flip 7\n')
    assert 'win_rate' in out and 'mine' in out and '95% interval' in out
    assert 'Tournament' in err and '3/3' in err
    games = pd.read_csv(tmp_path / 'out' / 'games.csv')
    summary = pd.read_csv(tmp_path / 'out' / 'summary.csv', index_col='player')
    assert len(games) == 6 and len(summary) == 2
    differences = pd.read_csv(tmp_path / 'out' / 'differences.csv')
    assert len(differences) == 2
    settings = json.loads((tmp_path / 'out' / 'settings.json').read_text())
    assert settings['random_state'] == 1 and settings['games_played'] == 3
    assert settings['bots'] == {
        'Threshold 20': {
            'source': 'threshold-20',
            'sha256': resolve('threshold-20').sha256,
        },
        'mine': {'source': 'threshold-30', 'sha256': resolve('threshold-30').sha256},
    }
    assert 'git_commit' in settings
    assert (tmp_path / 'out' / 'ratings.html').exists()
    assert (tmp_path / 'out' / 'elo.html').exists()


def test_play_tournament_validates_eagerly_and_plays_lazily() -> None:
    bots = {'a': ThresholdBot(threshold=10), 'b': ThresholdBot(threshold=30)}
    with pytest.raises(ValueError, match='games'):
        play_tournament(bots, games=0)
    records = play_tournament(bots, games=3, random_state=4)
    first = next(records)
    assert first.game == 1 and sorted(first.players) == ['a', 'b']
    rest = list(records)
    rebuilt = TournamentResult.from_records(
        [first, *rest], list(bots), initial_rating=1500
    )
    direct = run_tournament(
        {'a': ThresholdBot(threshold=10), 'b': ThresholdBot(threshold=30)},
        games=3,
        random_state=4,
        progress=False,
    )
    pd.testing.assert_frame_equal(rebuilt.games, direct.games)
    pd.testing.assert_frame_equal(rebuilt.summary, direct.summary)


def test_rating_options_reach_the_tournament() -> None:
    options = parse_options(['--games', '9', '--constant-k', '--random-state', '2'])
    assert options.k_half_life is None
    assert options.describe() == '4 bots, 9 games of 4 players, Flip 7'
    assert parse_options(['--k-half-life', '20']).k_half_life == 20

    fast = replace(
        options,
        bots={
            'a': ThresholdBot(threshold=10),
            'b': ThresholdBot(threshold=30),
            'c': ThresholdBot(threshold=20),
        },
    )
    result = fast.run(progress=False)
    assert result.games['game'].max() == 9
    assert (result.summary['rating_low'] < result.summary['rating']).all()
    assert fast.result(list(fast.start())).games.equals(result.games)


def test_bots_command_lists_presets_and_user_bots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from flip_seven_bots.cli import main

    monkeypatch.chdir(tmp_path)
    BotSpec.from_bot(ThresholdBot(threshold=27), name='T27').dump(
        tmp_path / 'bots' / 't27.toml'
    )
    (tmp_path / 'bots' / 'broken.toml').write_text('kind = "nope"\nname = "Broken"')
    main(['bots'])
    listing = capsys.readouterr().out.splitlines()
    assert listing[0] == 'random  random  preset'
    assert listing[2] == 'threshold-30  threshold  preset'
    assert listing[-1] == f't27  threshold  {Path("bots", "t27.toml")}'
    broken = Path('bots', 'broken.toml')
    assert listing[-2].startswith(f'broken  {broken}  (invalid: {broken}: unknown kind')

    BotSpec.from_bot(RandomBot(), name='Random').dump(tmp_path / 'bots' / 'random.toml')
    with pytest.raises(SystemExit):
        main(['bots'])
    assert "'random' is used by both" in capsys.readouterr().err


def test_saved_settings_describe_bot_instances_and_factories(tmp_path: Path) -> None:
    from flip_seven_bots.tournament.cli import save_results

    def factory(random_state: int | None) -> RandomBot:
        return RandomBot(random_state=random_state)

    options = replace(
        parse_options(['--games', '1', '--jobs', '1']),
        bots={'t': ThresholdBot(threshold=30), 'r': factory},
    )
    save_results(options.run(progress=False), tmp_path, options)
    bots = json.loads((tmp_path / 'settings.json').read_text())['bots']
    assert bots['t'] == {'bot': 'ThresholdBot(threshold=30)'}
    assert bots['r'] == {'factory': repr(factory)}


def test_trace_reports_seeded_bot_decisions(capsys: pytest.CaptureFixture[str]) -> None:
    from flip_seven_bots.cli import main

    args = ['trace', '--bot', 'threshold-20', '--bot', 'random', '--random-state', '7']
    main(args)
    first = capsys.readouterr().out
    main(args)
    assert capsys.readouterr().out == first
    assert 'seat 0:' in first and 'Winners:' in first


@pytest.mark.parametrize(
    'count', [MIN_PLAYERS_PER_GAME - 1, MAX_PLAYERS_PER_GAME + 1], ids=['few', 'many']
)
def test_trace_rejects_out_of_range_bot_counts(
    count: int, capsys: pytest.CaptureFixture[str]
) -> None:
    from flip_seven_bots.cli import main

    with pytest.raises(SystemExit) as result:
        main(['trace', *(['--bot', 'random'] * count)])
    assert result.value.code == 2
    assert (
        f'between {MIN_PLAYERS_PER_GAME} and {MAX_PLAYERS_PER_GAME} bots'
        in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ('argv', 'usage', 'flags'),
    [
        (['play', '--help'], 'flip7 play', ('--human', '--setup')),
        (['tournament', '--help'], 'flip7 tournament', ('--gui', '--jobs')),
        (
            ['tournament', '--gui', '--help'],
            'flip7 tournament',
            ('--gui', '--setup', '--no-setup'),
        ),
    ],
)
def test_help_lists_each_commands_options(
    argv: list[str],
    usage: str,
    flags: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
) -> None:
    from flip_seven_bots.cli import main

    with pytest.raises(SystemExit) as result:
        main(argv)
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    assert f'usage: {usage}' in help_text
    assert all(flag in help_text for flag in flags)


@pytest.mark.parametrize(
    'module',
    [
        'flip_seven_bots.tournament.__main__',
        'flip_seven_bots.gui.__main__',
        'flip_seven_bots.gui.play.__main__',
        'flip_seven_bots.gui.tournament.__main__',
    ],
)
def test_packages_are_not_cli_entry_points(module: str) -> None:
    assert find_spec(module) is None


def test_unified_play_dispatches_to_game_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flip_seven_bots.cli import main
    from flip_seven_bots.gui.play import app
    from flip_seven_bots.gui.play.options import Options

    calls: list[Options] = []
    monkeypatch.setattr(app, 'main', calls.append)
    main(['play', '--bot', 'random', '--bot', 'threshold-20'])
    [options] = calls
    assert [seat.name for seat in options.seats] == ['Random', 'Threshold 20']
    assert not options.show_setup


def test_unified_tournament_dispatches_gui_and_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flip_seven_bots.cli import main
    from flip_seven_bots.gui.tournament import app
    from flip_seven_bots.tournament import cli

    calls = []
    monkeypatch.setattr(cli, 'run', lambda options: calls.append(('terminal', options)))
    monkeypatch.setattr(
        app,
        'main',
        lambda options, *, show_setup: calls.append(('gui', options, show_setup)),
    )
    main(['tournament', '--games', '2'])
    main(['tournament', '--gui', '--setup', '--games', '3'])
    main(['compare', 'random', 'threshold-20', '--gui', '--games', '4'])
    main(['tournament'])
    assert [call[0] for call in calls] == ['terminal', 'gui', 'gui', 'gui']
    assert [call[1].games for call in calls[:3]] == [2, 3, 4]
    assert calls[1][2] and not calls[2][2]
    assert list(calls[2][1].bots) == ['Random', 'Threshold 20']
    assert calls[3][2]


@pytest.mark.parametrize(
    ('argv', 'gui', 'show_setup'),
    [
        ([], True, True),
        (['--games', '5'], False, False),
        (['--gui'], True, True),
        (['--gui', '--games', '5'], True, False),
        (['--gui', '--setup', '--games', '5'], True, True),
        (['--gui', '--no-setup'], True, False),
    ],
)
def test_launch_shows_setup_only_when_requested_or_unconfigured(
    argv: list[str], gui: bool, show_setup: bool
) -> None:
    launch = parse_launch(argv)
    assert launch.show_setup == show_setup
    assert launch.gui == gui


@pytest.mark.parametrize(
    ('argv', 'message'),
    [
        (['--setup'], 'require --gui'),
        (['--gui', '--setup', '--no-setup'], 'not allowed with argument'),
    ],
)
def test_invalid_launch_flags_are_rejected(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as result:
        parse_launch(argv)
    assert result.value.code == 2
    assert message in capsys.readouterr().err


def test_settings_parser_rejects_window_flags() -> None:
    with pytest.raises(SystemExit):
        parse_options(['--gui'])
