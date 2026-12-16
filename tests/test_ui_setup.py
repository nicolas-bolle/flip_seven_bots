from collections.abc import Iterator
from pathlib import Path

import pygame
import pytest

from flip_seven_bots.bots import (
    BotSpec,
    DecisionBot,
    ExpectedValueBot,
    NileBot,
    ThresholdBot,
    available,
)
from flip_seven_bots.gui.play.options import (
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    bot_seat,
)
from flip_seven_bots.gui.play.setup_scene import (
    ADD_BUTTON,
    BRUTAL_BUTTON,
    START_BUTTON,
    VENGEANCE_BUTTON,
    SetupScene,
    _row_rects,
)


@pytest.fixture(autouse=True)
def fonts() -> Iterator[None]:
    pygame.font.init()
    yield
    pygame.font.quit()


def click(scene: SetupScene, rect: pygame.Rect) -> None:
    scene.handle_event(
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center)
    )


def replace_field(scene: SetupScene, rect: pygame.Rect, value: str) -> None:
    click(scene, rect)
    scene.handle_event(
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a, mod=pygame.KMOD_CTRL)
    )
    scene.handle_event(pygame.event.Event(pygame.TEXTINPUT, text=value))


def test_setup_starts_a_base_game_with_the_default_seats() -> None:
    scene = SetupScene()
    scene.render(pygame.Surface((1280, 900)))
    click(scene, START_BUTTON)
    assert scene.result is not None
    assert not scene.result.vengeance and not scene.result.brutal
    assert [seat.name for seat in scene.result.seats] == [
        'Human',
        'Nile',
        'Decision',
        'Expected value',
    ]
    assert isinstance(scene.result.seats[1].bot, NileBot)
    assert isinstance(scene.result.seats[2].bot, DecisionBot)
    assert isinstance(scene.result.seats[3].bot, ExpectedValueBot)


def test_setup_edits_mode_and_seats_and_cycles_bot_names() -> None:
    scene = SetupScene()
    click(scene, VENGEANCE_BUTTON)
    click(scene, BRUTAL_BUTTON)
    replace_field(scene, _row_rects(0)[0], 'Ann')
    replace_field(scene, _row_rects(1)[0], 'Ann')
    for _ in range(5):  # nile -> human -> random -> threshold-20, -30, -40
        click(scene, _row_rects(1)[1])
    click(scene, _row_rects(2)[2])  # remove decision
    click(scene, _row_rects(2)[2])  # remove expected
    click(scene, ADD_BUTTON)
    for _ in range(5):  # human -> random -> threshold-20, -30, -40 -> expected
        click(scene, _row_rects(2)[1])
    click(scene, START_BUTTON)

    assert scene.result is not None
    assert scene.result.vengeance and scene.result.brutal
    seats = scene.result.seats
    assert [seat.name for seat in seats] == ['Ann 1', 'Ann 2', 'Player 3']
    assert [seat.source for seat in seats] == [None, 'threshold-40', 'expected']
    assert isinstance(seats[1].bot, ThresholdBot) and seats[1].bot.threshold == 40
    assert isinstance(seats[2].bot, ExpectedValueBot)


def test_setup_validates_names_and_player_limit() -> None:
    scene = SetupScene()
    replace_field(scene, _row_rects(0)[0], ' ')
    click(scene, START_BUTTON)
    assert scene.result is None and scene.error
    replace_field(scene, _row_rects(0)[0], 'You')
    for _ in range(len(scene.players)):
        click(scene, _row_rects(0)[2])
    assert len(scene.players) == MIN_PLAYERS_PER_GAME
    for _ in range(MAX_PLAYERS_PER_GAME):
        click(scene, ADD_BUTTON)
    assert len(scene.players) == MAX_PLAYERS_PER_GAME


def test_setup_keeps_a_bot_given_by_path_and_reports_invalid_files(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / 'mine.toml')
    BotSpec.from_bot(ThresholdBot(threshold=27), name='Threshold 27').dump(path)
    scene = SetupScene([bot_seat(f'Mine={path}'), bot_seat('random')])
    bot = _row_rects(0)[1]
    for _ in range(len(available()) + 2):  # Human, available bots, then the file.
        click(scene, bot)
    assert scene.players[0].bot == path

    Path(path).write_text('kind = "threshold"\nname = "Mine"')
    click(scene, START_BUTTON)
    assert scene.result is None
    assert scene.error == f'{path}: missing parameters: threshold'


@pytest.mark.parametrize(
    'count', [MIN_PLAYERS_PER_GAME - 1, MAX_PLAYERS_PER_GAME + 1], ids=['few', 'many']
)
def test_setup_rejects_out_of_range_initial_seat_counts(count: int) -> None:
    scene = SetupScene([bot_seat('random') for _ in range(count)])
    click(scene, START_BUTTON)
    assert scene.result is None
    assert (
        scene.error
        == f'a game needs between {MIN_PLAYERS_PER_GAME} and {MAX_PLAYERS_PER_GAME} players'
    )
