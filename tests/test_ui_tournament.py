import queue
import time
from collections.abc import Callable, Iterator
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pygame
import pytest

from flip_seven_bots.bots import (
    BotSpec,
    DecisionBot,
    ExpectedValueBot,
    RandomBot,
    ThresholdBot,
    available,
)
from flip_seven_bots.game import (
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    Bot,
    GameView,
    Move,
)
from flip_seven_bots.gui.tournament import app, run_scene
from flip_seven_bots.gui.tournament.run_scene import (
    CHART,
    NEW_BUTTON,
    PROGRESS_BAR,
    SAVE_BUTTON,
    STANDINGS,
    STOP_BUTTON,
    TournamentScene,
)
from flip_seven_bots.gui.tournament.setup_scene import (
    ADD_BUTTON,
    GAMES_FIELD,
    JOBS_FIELD,
    MAX_BOTS,
    RANDOM_STATE_FIELD,
    START_BUTTON,
    TABLE_FIELD,
    VENGEANCE_BUTTON,
    TournamentSetupScene,
    _row_rects,
)
from flip_seven_bots.tournament import GameRecord
from flip_seven_bots.tournament.cli import (
    TournamentOptions,
    parse_launch,
    parse_options,
)


@pytest.fixture(autouse=True)
def fonts() -> Iterator[None]:
    pygame.font.init()
    yield
    pygame.font.quit()


def click(scene: TournamentSetupScene | TournamentScene, rect: pygame.Rect) -> None:
    scene.handle_event(
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center)
    )


def replace_field(scene: TournamentSetupScene, rect: pygame.Rect, value: str) -> None:
    click(scene, rect)
    scene.handle_event(
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a, mod=pygame.KMOD_CTRL)
    )
    scene.handle_event(pygame.event.Event(pygame.TEXTINPUT, text=value))


def quick_options(**changes: object) -> TournamentOptions:
    options = parse_options(
        ['--bot', 'threshold-20', '--bot', 'threshold-30', '--games', '5']
    )
    return replace(options, **({'jobs': 1} | changes))


def prototype(bot: object) -> Bot:
    assert isinstance(bot, BotSpec)
    return bot(None)


def wait_until(
    scene: TournamentScene, done: Callable[[], bool], timeout: float = 10
) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, 'tournament did not progress in time'
        scene.update(0)
        time.sleep(0.005)


def test_setup_starts_with_the_gui_defaults() -> None:
    scene = TournamentSetupScene(parse_launch([]).options)
    scene.render(pygame.Surface((1280, 900)))
    click(scene, START_BUTTON)
    assert scene.result is not None
    assert list(scene.result.bots) == [
        'Threshold 20',
        'Threshold 30',
        'Expected value',
        'Decision',
    ]
    bots = {name: prototype(bot) for name, bot in scene.result.bots.items()}
    for threshold in (20, 30):
        bot = bots[f'Threshold {threshold}']
        assert isinstance(bot, ThresholdBot) and bot.threshold == threshold
    assert isinstance(bots['Expected value'], ExpectedValueBot)
    assert isinstance(bots['Decision'], DecisionBot)
    assert scene.result.games == 1000 and scene.result.players_per_game is None
    assert scene.result.jobs == -1


def test_terminal_and_gui_share_defaults_without_overriding_explicit_options() -> None:
    terminal = parse_launch(['--random-state', '7']).options
    defaults = parse_launch([]).options
    assert terminal.games == defaults.games == 1000
    assert list(terminal.bots) == list(defaults.bots)

    gui = parse_launch(
        ['--gui', '--games', '25', '--bot', 'random', '--bot', 'threshold-20']
    ).options
    assert gui.games == 25
    assert list(gui.bots) == ['Random', 'Threshold 20']


def test_setup_edits_bots_mode_and_numbers() -> None:
    scene = TournamentSetupScene(
        parse_options(
            [
                '--k-factor',
                '16',
                '--bot',
                'random',
                '--bot',
                'threshold-30',
                '--bot',
                'expected',
            ]
        )
    )
    click(scene, VENGEANCE_BUTTON)
    replace_field(scene, GAMES_FIELD, '12')
    replace_field(scene, TABLE_FIELD, '2')
    replace_field(scene, RANDOM_STATE_FIELD, '7x')  # non-digits are ignored
    replace_field(scene, JOBS_FIELD, '2')
    click(scene, _row_rects(0)[1])  # random -> threshold-20
    replace_field(scene, _row_rects(2)[0], 'Threshold 30')
    click(scene, ADD_BUTTON)
    scene.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))

    result = scene.result
    assert result is not None
    assert list(result.bots) == [
        'Random',
        'Threshold 30 1',
        'Threshold 30 2',
        'Threshold 30 3',
    ]
    random_row = prototype(result.bots['Random'])
    assert isinstance(random_row, ThresholdBot) and random_row.threshold == 20
    assert isinstance(prototype(result.bots['Threshold 30 2']), ExpectedValueBot)
    added = result.bots['Threshold 30 3']
    assert isinstance(added, BotSpec) and added.source == 'threshold-30'
    assert (result.games, result.players_per_game, result.random_state) == (12, 2, 7)
    assert result.jobs == 2
    assert result.vengeance and not result.brutal and result.k_factor == 16


def test_setup_keeps_a_bot_given_by_path_and_reports_invalid_files(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / 'mine.toml')
    BotSpec.from_bot(ThresholdBot(threshold=27), name='Threshold 27').dump(path)
    scene = TournamentSetupScene(parse_options(['--bot', path, '--bot', 'random']))
    bot = _row_rects(0)[1]
    for _ in range(len(available()) + 1):  # Available bots, then the file.
        click(scene, bot)
    assert scene.bots[0].source == path

    Path(path).write_text('kind = "threshold"\nname = "Mine"')
    click(scene, START_BUTTON)
    assert scene.result is None
    assert scene.error == f'{path}: missing parameters: threshold'


def test_setup_accepts_automatic_workers_and_rejects_invalid_counts() -> None:
    scene = TournamentSetupScene(parse_options([]))
    for value in ('0', '-2', '-'):
        replace_field(scene, JOBS_FIELD, value)
        click(scene, START_BUTTON)
        assert scene.result is None
        assert scene.error == 'use -1 or at least one worker'
    replace_field(scene, JOBS_FIELD, '-')
    scene.handle_event(pygame.event.Event(pygame.TEXTINPUT, text='1'))
    click(scene, START_BUTTON)
    assert scene.result is not None and scene.result.jobs == -1


def test_setup_caps_players_per_game_at_max_players() -> None:
    argv = ['--bot', 'random'] * (MAX_PLAYERS_PER_GAME + 1)
    scene = TournamentSetupScene(parse_options(argv))
    replace_field(scene, TABLE_FIELD, str(MAX_PLAYERS_PER_GAME + 1))
    click(scene, START_BUTTON)
    assert scene.result is None
    assert scene.error == (
        f'players per game must be between {MIN_PLAYERS_PER_GAME} and '
        f'{MAX_PLAYERS_PER_GAME}'
    )


def test_setup_limits_bot_count() -> None:
    scene = TournamentSetupScene(parse_options([]))
    for _ in range(MAX_BOTS):
        click(scene, ADD_BUTTON)
    assert len(scene.bots) == MAX_BOTS
    for _ in range(MAX_BOTS):
        click(scene, _row_rects(0)[2])
    assert len(scene.bots) == 2


def test_setup_fits_the_most_bots_between_the_settings_and_buttons() -> None:
    rows = [rect for index in range(MAX_BOTS) for rect in _row_rects(index)]
    assert all(rect.top > GAMES_FIELD.bottom for rect in rows)
    assert all(not rect.colliderect(ADD_BUTTON) for rect in rows)
    assert all(not rect.colliderect(START_BUTTON) for rect in rows)


def test_standings_fit_the_most_bots_in_distinct_colors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = [f'bot {index}' for index in range(MAX_BOTS)]
    argv = [arg for name in names for arg in ('--bot', f'{name}=random')]
    scene = TournamentScene(parse_options([*argv, '--games', '1']))
    drawn: dict[str, tuple[int, int]] = {}
    colors: set[object] = set()
    monkeypatch.setattr(
        run_scene,
        'draw_text',
        lambda _screen, _font, text, position, _color=None, **_kwargs: drawn.setdefault(
            text, position
        ),
    )
    monkeypatch.setattr(
        run_scene.pygame.draw,
        'rect',
        lambda _screen, color, *_args, **_kwargs: colors.add(tuple(color)),
    )
    try:
        scene.render(pygame.Surface((1280, 900)))
    finally:
        scene.close()
    # Each row's stripe spans 8 pixels above its text to 32 below.
    assert all(drawn[name][1] + 32 <= STANDINGS.bottom for name in names)
    assert len(colors & set(run_scene.LINE_COLORS)) == MAX_BOTS


@pytest.mark.parametrize(
    ('field', 'value', 'error'),
    [
        (GAMES_FIELD, '0', 'play at least one game'),
        (TABLE_FIELD, '5', 'players per game must be between 2 and 4'),
        (_row_rects(1)[0], ' ', 'every bot needs a name'),
    ],
    ids=['no-games', 'table-too-big', 'blank-name'],
)
def test_setup_rejects_invalid_settings(
    field: pygame.Rect, value: str, error: str
) -> None:
    scene = TournamentSetupScene(parse_options([]))
    replace_field(scene, field, value)
    click(scene, START_BUTTON)
    assert scene.result is None and scene.error == error


def test_tournament_runs_in_the_background_and_shows_results(tmp_path: Path) -> None:
    scene = TournamentScene(quick_options(random_state=3), save_dir=tmp_path / 'saved')
    surface = pygame.Surface((1280, 900))
    scene.render(surface)
    wait_until(scene, lambda: scene.finished)
    scene.render(surface)

    assert scene.error is None and len(scene.records) == 5
    assert scene.result is not None
    summary = scene.result.summary
    assert summary['games'].sum() == 10
    assert summary['rating_low'].notna().all()
    click(scene, SAVE_BUTTON)
    assert scene.saved is not None
    games_csv, summary_csv = scene.saved
    assert (
        games_csv.parent.parent == tmp_path / 'saved'
    )  # a timestamped folder per save
    assert games_csv.exists() and summary_csv.exists()
    click(scene, NEW_BUTTON)
    assert scene.restart


def test_standings_center_live_and_final_values_under_their_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = TournamentScene(quick_options(random_state=3))
    surface = pygame.Surface((1280, 900))
    draw_text = Mock(wraps=run_scene.draw_text)
    monkeypatch.setattr(run_scene, 'draw_text', draw_text)
    try:
        for rating_label in ('ELO', 'RATING (95%)'):
            if rating_label != 'ELO':
                wait_until(scene, lambda: scene.finished)
            draw_text.reset_mock()
            scene._draw_standings(surface)
            headers = [rating_label, 'GAMES', 'WINS', 'WIN %', 'AVG PLACE']
            header_calls = [
                call for call in draw_text.call_args_list if call.args[2] in headers
            ]
            assert [call.args[2] for call in header_calls] == headers
            centers = [call.args[3][0] for call in header_calls]
            assert all(call.kwargs.get('anchor') == 'midtop' for call in header_calls)
            if rating_label != 'ELO':
                rating, games = header_calls[:2]
                rating_right = (
                    centers[0] + (rating.args[1].size(rating_label)[0] + 1) // 2
                )
                games_left = centers[1] - games.args[1].size('GAMES')[0] // 2
                assert games_left - rating_right >= 20
            for idx in range(2):
                row_y = STANDINGS.y + 86 + idx * 43
                cells = [
                    call
                    for call in draw_text.call_args_list
                    if call.args[3][1] == row_y
                ][1:]  # Skip the bot name.
                assert [call.args[3][0] for call in cells] == centers
                assert all(call.kwargs.get('anchor') == 'midtop' for call in cells)
                _, games, wins, win_rate, _ = (call.args[2] for call in cells)
                assert win_rate == (
                    f'{100 * int(wins) / int(games):.1f}%' if int(games) else '-'
                )
    finally:
        scene.close()


def test_progress_numbers_stay_centered_as_they_gain_digits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = quick_options(random_state=3, games=100)
    record = next(options.start())
    monkeypatch.setattr(TournamentOptions, 'start', lambda _self: iter(()))
    scene = TournamentScene(options)
    surface = pygame.Surface((1280, 900))
    draw_text = Mock(wraps=run_scene.draw_text)
    monkeypatch.setattr(run_scene, 'draw_text', draw_text)
    positions = []
    for played in (0, 1, 8, 11, 88, 100):
        scene.records[:] = [record] * played
        draw_text.reset_mock()
        scene._draw_progress(surface)
        calls = [
            call
            for call in draw_text.call_args_list
            if call.args[3][1] < PROGRESS_BAR.bottom
        ]
        assert [
            call.args[2] for call in calls if call.kwargs.get('anchor') == 'midtop'
        ] == [str(played), f'{played}%']
        positions.append([call.args[3] for call in calls])
        if played == options.games:
            _, label, percent = calls
            label_right = (
                label.args[3][0] + label.args[1].size(label.args[2].rstrip())[0]
            )
            percent_left = (
                percent.args[3][0] - percent.args[1].size(percent.args[2])[0] // 2
            )
            assert 4 <= percent_left - label_right <= 10
    assert all(pos == positions[0] for pos in positions)


def test_tournament_window_runs_with_parallel_workers() -> None:
    scene = TournamentScene(quick_options(random_state=3, jobs=2))
    wait_until(scene, lambda: scene.finished)
    assert scene.error is None and len(scene.records) == 5


def test_tournament_saves_automatically_to_the_output_folder(tmp_path: Path) -> None:
    scene = TournamentScene(quick_options(output=tmp_path))
    wait_until(scene, lambda: scene.finished)
    assert scene.saved is not None and (tmp_path / 'summary.csv').exists()


@pytest.mark.parametrize('stop_early', [False, True])
def test_finished_chart_draws_fitted_ratings_and_confidence_bars(
    monkeypatch: pytest.MonkeyPatch, stop_early: bool
) -> None:
    total = 100_000 if stop_early else 5
    scene = TournamentScene(quick_options(random_state=3, games=total))
    if stop_early:
        wait_until(scene, lambda: len(scene.records) >= 2)
        click(scene, STOP_BUTTON)
    wait_until(scene, lambda: scene.finished)

    draw_line = Mock(wraps=pygame.draw.line)
    monkeypatch.setattr(pygame.draw, 'line', draw_line)
    scene.render(pygame.Surface((1280, 900)))
    assert scene.error is None
    if stop_early:
        assert 2 <= len(scene.records) < total
    else:
        assert len(scene.records) == total

    for color in run_scene.LINE_COLORS[:2]:
        segments = [
            (start, end)
            for call in draw_line.call_args_list
            for _, line_color, start, end, *_ in [call.args]
            if line_color == color
        ]
        [(top, bottom)] = [(a, b) for a, b in segments if a[0] == b[0] and a[1] < b[1]]
        assert CHART.collidepoint(top) and CHART.collidepoint(bottom)
        for x, y in (top, bottom):
            assert ((x - 3, y), (x + 3, y)) in segments
        assert any(
            top[1] <= a[1] == b[1] <= bottom[1] and b[0] - a[0] == 4
            for a, b in segments
        )


def test_bot_errors_are_shown_instead_of_crashing() -> None:
    class Broken(Bot):
        def choose(self, view: GameView) -> Move:
            raise RuntimeError('boom')

    scene = TournamentScene(
        quick_options(
            bots={'broken': lambda random_state: Broken(), 'random': RandomBot()}
        )
    )
    wait_until(scene, lambda: scene.finished)
    scene.render(pygame.Surface((1280, 900)))
    assert scene.error == 'RuntimeError: boom' and scene.records == []
    assert scene.result is None


def test_status_rate_holds_between_games_and_later_text_stays_put(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    monkeypatch.setattr(run_scene, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    base = quick_options(random_state=3, games=50)
    first = next(base.start())
    feed: queue.Queue[GameRecord | None] = queue.Queue()

    class Scripted(TournamentOptions):
        def start(self) -> Iterator[GameRecord]:
            yield from iter(feed.get, None)

    scene = TournamentScene(
        Scripted(**{field.name: getattr(base, field.name) for field in fields(base)})
    )
    drawn: dict[str, tuple[int, int]] = {}
    monkeypatch.setattr(
        run_scene,
        'draw_text',
        lambda _screen, _font, text, position, _color=None, **_kwargs: (
            drawn.__setitem__(text, position)
        ),
    )

    def frame(at: float) -> dict[str, tuple[int, int]]:
        now[0] = at
        scene.update(0)
        drawn.clear()
        scene.render(pygame.Surface((1280, 900)))
        return dict(drawn)

    try:
        now[0] = 2.0
        feed.put(first)
        wait_until(scene, lambda: len(scene.records) == 1)
        # One game in 2 s is 0.5 games/s, or 100 s for all 50 games.
        ten_left, nine_left = frame(90.0), frame(91.0)
    finally:
        scene.close()
        feed.put(None)
    assert ten_left['0.5'] == nine_left['0.5']
    assert '10' in ten_left and '9' in nine_left
    assert ten_left[' s left'] == nine_left[' s left']


def test_app_moves_from_setup_to_tournament_and_stops_it_on_quit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenes: list[TournamentScene] = []

    class Recording(TournamentScene):
        def __init__(self, options: TournamentOptions) -> None:
            super().__init__(options)
            scenes.append(self)

    frames = iter(
        [
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)],
            [pygame.event.Event(pygame.QUIT)],
        ]
    )
    cleanup = Mock()
    monkeypatch.setattr(pygame, 'init', Mock())
    monkeypatch.setattr(pygame, 'quit', cleanup)
    monkeypatch.setattr(
        pygame.display, 'set_mode', Mock(return_value=pygame.Surface((1280, 900)))
    )
    monkeypatch.setattr(pygame.display, 'set_caption', Mock())
    monkeypatch.setattr(pygame.display, 'flip', Mock())
    monkeypatch.setattr(pygame.time, 'Clock', Mock())
    monkeypatch.setattr(pygame.time, 'get_ticks', lambda: 0)
    monkeypatch.setattr(pygame.mouse, 'get_pos', lambda: (0, 0))
    monkeypatch.setattr(pygame.event, 'get', lambda: next(frames))
    monkeypatch.setattr(app, 'TournamentScene', Recording)

    app.main(parse_options([]), show_setup=True)

    assert len(scenes) == 1 and scenes[0]._stop.is_set()
    cleanup.assert_called_once_with()
