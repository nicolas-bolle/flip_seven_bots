from collections.abc import Iterator
from pathlib import Path

import pygame
import pytest

from flip_seven_bots.bots import ThresholdBot
from flip_seven_bots.game import (
    Bot,
    Card,
    CardDrawn,
    CardType,
    ChooseTarget,
    Deck,
    DiscardShuffled,
    Game,
    GameEvent,
    GameView,
    Hit,
    Move,
    MoveChosen,
    PickCard,
    PlayerStatus,
    RoundEnded,
    RoundResult,
    RoundStarted,
    Rules,
    Stay,
    TakeBonus,
    Target,
    VengeanceRules,
)
from flip_seven_bots.gui.common.text import card_label, event_text
from flip_seven_bots.gui.common.theme import ACTIVE, DANGER
from flip_seven_bots.gui.play.game_scene import (
    CARD_ANIMATION_MS,
    PLAYER_AREA,
    Button,
    Command,
    GameScene,
    _card_rects,
    _player_rects,
    _visible_card_rects,
)
from flip_seven_bots.gui.play.table import Seat, Table

NAMES = ('You', 'Random bot', 'Threshold bot')
FREEZE = Card(CardType.FREEZE)


@pytest.fixture(autouse=True)
def pygame_fonts() -> Iterator[None]:
    was_initialized = pygame.font.get_init()
    pygame.font.init()
    yield
    if not was_initialized:
        pygame.font.quit()


class StayBot(Bot):
    def choose(self, view: GameView) -> Move:
        return Stay()


def make_scene(
    draws: list[Card],
    player_count: int = 3,
    rules: Rules | None = None,
    seats: list[Seat] | None = None,
    report_dir: Path = Path('unused-bug-reports'),
    animate_deal: bool = False,
) -> tuple[GameScene, Table]:
    """Seat 0 is dealt first and acts first; by default it is the only human and bots stay."""
    if seats is None:
        seats = [Seat('You')] + [
            Seat(f'Bot {i}', StayBot()) for i in range(1, player_count)
        ]
    table = Table(
        seats,
        new_game=lambda count, _seed: Game(
            count, dealer=count - 1, deck=Deck.stacked(draws), rules=rules
        ),
        bot_delay_ms=0,
    )
    scene = GameScene(table, report_dir=report_dir)
    if not animate_deal:
        finish_animations(scene)
    return scene, table


def numbers(*values: int) -> list[Card]:
    return [Card(CardType.NUMBER, value) for value in values]


def play_buttons(scene: GameScene) -> list[Button]:
    """The on-screen buttons other than the always-present bug report and history."""
    return [
        b
        for b in scene.buttons()
        if b.action not in (Command.REPORT_BUG, Command.SHOW_HISTORY)
    ]


def button(scene: GameScene, label: str) -> Button:
    return next(b for b in scene.buttons() if b.label.startswith(label))


def finish_animations(scene: GameScene) -> None:
    if scene._animating:
        scene.update(scene._now)
        scene.update(scene._now + CARD_ANIMATION_MS * len(scene._draws))


def click(scene: GameScene, target: Button) -> None:
    scene.handle_event(
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=target.rect.center)
    )
    finish_animations(scene)


def press(scene: GameScene, key: int) -> None:
    scene.handle_event(pygame.event.Event(pygame.KEYDOWN, key=key))
    if not scene.dialog_open:
        finish_animations(scene)


def test_vengeance_cards_sort_modifiers_before_numbers_and_render() -> None:
    cards = [
        Card(CardType.NUMBER, 13),
        Card(CardType.ZERO),
        Card(CardType.UNLUCKY_SEVEN, 7),
        Card(CardType.LUCKY_THIRTEEN, 13),
        Card(CardType.SUBTRACT, 2),
        Card(CardType.SUBTRACT, 10),
        Card(CardType.DIVIDE, 2),
        *(
            Card(kind)
            for kind in (
                CardType.JUST_ONE_MORE,
                CardType.FLIP_FOUR,
                CardType.SWAP,
                CardType.STEAL,
                CardType.DISCARD,
            )
        ),
    ]
    rects = _card_rects(cards, _player_rects(1)[0])
    assert rects[1].left < rects[2].left < rects[0].left <= rects[3].left
    assert rects[5].left < rects[4].left < rects[1].left
    scene, _ = make_scene(numbers(1, 2, 3))
    surface = pygame.Surface((1280, 900))
    for card, rect in zip(cards, rects):
        scene._draw_card(surface, card, rect)


@pytest.mark.parametrize('kind', [CardType.STEAL, CardType.DISCARD])
def test_vengeance_card_selection_uses_highlighted_cards(kind: CardType) -> None:
    scene, table = make_scene(numbers(9, 2, 4) + [Card(kind)], rules=VengeanceRules())
    press(scene, pygame.K_h)
    choices = play_buttons(scene)
    assert choices and all(isinstance(choice.action, PickCard) for choice in choices)
    scene.render(pygame.Surface((1280, 900)), choices[0].rect.center)
    choice = next(
        choice
        for choice in choices
        if isinstance(choice.action, PickCard) and choice.action.owner == 1
    )
    assert isinstance(choice.action, PickCard)
    selected = table.view.players[1].cards[choice.action.index]
    click(scene, choice)
    assert Card(kind) in table.view.discard
    if kind is CardType.STEAL:
        assert selected in table.view.players[0].cards
    else:
        assert selected in table.view.discard


@pytest.mark.parametrize(
    'card',
    [
        Card(CardType.SUBTRACT, 4),
        Card(CardType.DIVIDE, 2),
        Card(CardType.JUST_ONE_MORE),
        Card(CardType.FLIP_FOUR),
    ],
)
def test_vengeance_targeted_cards_offer_player_buttons(card: Card) -> None:
    scene, table = make_scene(
        numbers(9, 2, 4) + [card] + numbers(5, 6, 7, 8, 10),
        rules=VengeanceRules(),
    )
    press(scene, pygame.K_h)
    assert isinstance(table.view.decision, ChooseTarget)
    assert table.view.decision.card == card
    scene.render(pygame.Surface((1280, 900)))
    press(scene, pygame.K_2)
    assert table.moves[-1].move == Target(1)


def test_swap_uses_two_card_clicks_and_blocks_selection_during_dialog() -> None:
    scene, table = make_scene(
        numbers(9, 2, 4) + [Card(CardType.SWAP)], rules=VengeanceRules()
    )
    press(scene, pygame.K_h)
    first = next(
        b
        for b in play_buttons(scene)
        if isinstance(b.action, PickCard) and b.action.owner == 0
    )
    click(scene, first)
    assert scene._swap_first == (0, 0)
    assert all(
        isinstance(b.action, PickCard) and b.action.owner != 0
        for b in play_buttons(scene)
    )
    scene.render(pygame.Surface((1280, 900)))
    second = next(
        b
        for b in play_buttons(scene)
        if isinstance(b.action, PickCard) and b.action.owner == 1
    )
    press(scene, pygame.K_F1)
    click(scene, second)
    assert scene._swap_first == (0, 0)
    press(scene, pygame.K_ESCAPE)
    click(scene, second)
    assert scene._swap_first is None
    assert numbers(2)[0] in table.view.players[0].cards
    assert numbers(9)[0] in table.view.players[1].cards


@pytest.mark.parametrize('take_bonus', [True, False])
def test_brutal_flip_seven_can_take_or_subtract_the_bonus(
    take_bonus: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, table = make_scene(
        numbers(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        player_count=2,
        rules=VengeanceRules(brutal=True, target_score=1000),
    )
    for _ in range(6):
        press(scene, pygame.K_h)
        if table.human_to_act is None and table.round_summary is None:
            scene.update(scene._now)
    assert any(b.label.startswith('Take bonus') for b in play_buttons(scene))
    scene.render(pygame.Surface((1280, 900)))
    press(scene, pygame.K_b if take_bonus else pygame.K_2)
    assert table.round_summary is not None
    assert table.round_summary.scores[1] == (2 if take_bonus else -13)
    texts: list[str] = []
    monkeypatch.setattr(
        scene,
        '_text',
        lambda _screen, _font, text, _position, _color=None: texts.append(text),
    )
    scene.render(pygame.Surface((1280, 900)))
    assert any('Bot 1:  -13' in text for text in texts) is not take_bonus


@pytest.mark.parametrize('brutal', [False, True])
def test_vengeance_game_completes_through_scene(brutal: bool) -> None:
    table = Table(
        [
            Seat('Bot 1', ThresholdBot(threshold=25)),
            Seat('Bot 2', ThresholdBot(threshold=25)),
        ],
        random_state=42,
        rules=VengeanceRules(brutal=brutal),
        bot_delay_ms=0,
    )
    scene = GameScene(table)
    for tick in range(10000):
        scene.update(tick * 100000)
        if table.round_summary is not None and not scene._animating:
            press(scene, pygame.K_RETURN)
        if (
            table.game.is_finished
            and table.round_summary is None
            and not scene._animating
        ):
            break
    assert table.game.is_finished


def test_buttons_offer_the_legal_moves_with_seat_names() -> None:
    scene, _ = make_scene(numbers(3, 1, 2) + [FREEZE])
    assert [b.label for b in play_buttons(scene)] == ['Hit  [H]', 'Stay  [S]']

    press(scene, pygame.K_h)
    assert [(b.label, b.shortcut) for b in play_buttons(scene)] == [
        ('You  [1]', pygame.K_1),
        ('Bot 1  [2]', pygame.K_2),
        ('Bot 2  [3]', pygame.K_3),
    ]


def test_clicking_buttons_hits_and_chooses_a_target() -> None:
    scene, table = make_scene(numbers(3, 1, 2) + [FREEZE])
    click(scene, button(scene, 'Hit'))
    assert isinstance(table.view.decision, ChooseTarget)
    assert table.view.decision.card == FREEZE

    click(scene, button(scene, 'Bot 2'))
    assert table.view.players[2].status is PlayerStatus.STAYED
    assert FREEZE in table.view.players[2].cards
    assert play_buttons(scene) == []


def test_shortcut_keys_hit_and_choose_a_target() -> None:
    scene, table = make_scene(numbers(3, 1, 2) + [FREEZE])
    press(scene, pygame.K_h)
    press(scene, pygame.K_3)
    assert table.view.players[2].status is PlayerStatus.STAYED


def test_input_away_from_buttons_is_ignored() -> None:
    scene, table = make_scene(numbers(3, 1, 2))
    scene.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(5, 5)))
    press(scene, pygame.K_x)
    assert table.human_to_act == 0
    assert table.game.history[-1] == CardDrawn(1, 2, Card(CardType.NUMBER, 2))


def test_continue_dismisses_round_summary() -> None:
    scene, table = make_scene(numbers(3, 1, 2, 7, 8, 9))
    press(scene, pygame.K_s)
    scene.update(scene._now)
    scene.update(scene._now)
    assert [b.label for b in play_buttons(scene)] == ['Continue  [Enter]']
    scene.render(pygame.Surface((1280, 900)))

    press(scene, pygame.K_RETURN)
    assert table.round_summary is None


@pytest.mark.parametrize('use_shortcut', [False, True])
def test_finished_game_requests_setup_without_restarting(use_shortcut: bool) -> None:
    scene, table = make_scene(numbers(3, 1, 2), rules=Rules(target_score=1))
    press(scene, pygame.K_s)
    scene.update(scene._now)
    scene.update(scene._now)
    press(scene, pygame.K_RETURN)
    finished = table.game
    [button] = play_buttons(scene)
    assert button.label == 'Back to setup  [R]'
    scene.render(pygame.Surface((1280, 900)))

    if use_shortcut:
        press(scene, pygame.K_r)
    else:
        scene.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=button.rect.center)
        )
    assert scene.return_to_setup
    assert table.game is finished


def test_humans_take_turns_and_are_named_in_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seats = [Seat('Ann'), Seat('Ben'), Seat('Bot', StayBot())]
    scene, table = make_scene(numbers(3, 1, 2), seats=seats)
    texts: list[str] = []
    monkeypatch.setattr(
        scene,
        '_text',
        lambda _screen, _font, text, _position, _color=None: texts.append(text),
    )

    scene.render(pygame.Surface((1280, 900)))
    assert "Ann's turn: hit or stay" in texts
    press(scene, pygame.K_s)

    texts.clear()
    scene.render(pygame.Surface((1280, 900)))
    assert table.human_to_act == 1
    assert "Ben's turn: hit or stay" in texts
    press(scene, pygame.K_s)
    assert table.human_to_act is None
    assert play_buttons(scene) == []


@pytest.mark.parametrize('player_count', range(2, 11))
def test_target_boards_fit_on_screen_for_any_player_count(player_count: int) -> None:
    scene, table = make_scene(
        numbers(*range(1, player_count + 1)) + [FREEZE], player_count
    )
    press(scene, pygame.K_h)
    assert isinstance(table.view.decision, ChooseTarget)
    assert table.view.decision.card == FREEZE

    scene.render(pygame.Surface((1280, 900)), mouse_pos=(0, 0))
    screen = pygame.Rect(0, 0, 1280, 900)
    assert len(play_buttons(scene)) == player_count
    assert all(screen.contains(b.rect) for b in scene.buttons())
    if player_count == 10:
        press(scene, pygame.K_0)
        assert table.moves[-1].move == Target(9)


def test_boards_fill_columns_top_to_bottom_without_overlapping() -> None:
    for count in range(2, 11):
        boards = _player_rects(count)
        assert all(PLAYER_AREA.contains(board) for board in boards)
        assert not any(
            a.colliderect(b) for i, a in enumerate(boards) for b in boards[i + 1 :]
        )
    three, five = _player_rects(3), _player_rects(5)
    assert len({board.x for board in three}) == 1
    assert [board.x for board in five] == [five[0].x] * 3 + [five[3].x] * 2
    assert five[0].y < five[1].y < five[2].y and five[3].y == five[0].y


def test_large_hand_renders_in_smallest_board() -> None:
    hand = numbers(*range(1, 7)) + [Card(CardType.SECOND_CHANCE), Card(CardType.ADD, 4)]
    scene, table = make_scene(
        hand[:1] + numbers(*range(1, 10)) + hand[1:], player_count=10
    )
    for _ in hand[1:]:
        press(scene, pygame.K_h)
        while table.human_to_act is None:
            scene.update(scene._now)

    assert len(table.view.players[0].cards) == len(hand)
    scene.render(pygame.Surface((1280, 900)))


@pytest.mark.parametrize('player_count', [3, 6, 10])
def test_non_number_cards_come_before_numbers(
    player_count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene, table = make_scene(
        numbers(*range(1, player_count + 1)) + [Card(CardType.ADD, 4)] + numbers(2),
        player_count,
    )
    for _ in range(2):
        press(scene, pygame.K_h)
        while table.human_to_act is None:
            scene.update(scene._now)
    view = table.view
    player = view.players[0]
    assert player.cards == [*numbers(1), Card(CardType.ADD, 4), *numbers(2)]
    cards: list[tuple[Card, pygame.Rect]] = []
    monkeypatch.setattr(
        scene,
        '_draw_card',
        lambda _screen, card, rect, **_kwargs: cards.append((card, rect)),
    )
    panel = _player_rects(player_count)[0]
    scene._draw_player(pygame.Surface((1280, 900)), player, panel, view)

    modifier = next(rect for card, rect in cards if card.kind is CardType.ADD)
    number_rects = [rect for card, rect in cards if card.kind is CardType.NUMBER]
    assert all(modifier.right < rect.left for rect in number_rects)
    assert all(panel.contains(rect) for _, rect in cards)


def test_hand_cards_are_sorted_within_each_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flip_three = Card(CardType.FLIP_THREE)
    second_chance = Card(CardType.SECOND_CHANCE)
    # Ann flips three into her own hand, then Ben freezes her while staying active.
    scene, table = make_scene(
        [*numbers(12, 1), flip_three, Card(CardType.ADD, 10), *numbers(2)]
        + [second_chance, *numbers(3), Card(CardType.ADD, 2), *numbers(4, 0, 5)]
        + [Card(CardType.MULTIPLY, 2), FREEZE],
        seats=[Seat('Ann'), Seat('Ben')],
    )
    for key in (pygame.K_h, pygame.K_1, *[pygame.K_h] * 7, pygame.K_1):
        press(scene, key)
    view = table.view
    player = view.players[0]
    assert player.cards == [
        *numbers(12),
        flip_three,
        Card(CardType.ADD, 10),
        *numbers(2),
        second_chance,
        Card(CardType.ADD, 2),
        *numbers(0),
        Card(CardType.MULTIPLY, 2),
        FREEZE,
    ]
    drawn: list[tuple[Card, pygame.Rect]] = []
    monkeypatch.setattr(
        scene,
        '_draw_card',
        lambda _screen, card, rect, **_kwargs: drawn.append((card, rect)),
    )
    scene._draw_player(
        pygame.Surface((1280, 900)),
        player,
        pygame.Rect(30, 112, 895, 180),
        view,
    )

    ordered = [
        card for card, _ in sorted(drawn, key=lambda item: (item[1].y, item[1].x))
    ]
    assert ordered == [
        Card(CardType.ADD, 2),
        Card(CardType.ADD, 10),
        Card(CardType.MULTIPLY, 2),
        Card(CardType.SECOND_CHANCE),
        Card(CardType.FREEZE),
        Card(CardType.FLIP_THREE),
        *numbers(0, 2, 12),
    ]


def test_live_score_uses_round_scoring_and_total_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, table = make_scene(
        numbers(5, 1)
        + [Card(CardType.ADD, 4), Card(CardType.MULTIPLY, 2)]
        + numbers(8, 9),
        player_count=2,
    )
    press(scene, pygame.K_h)
    scene.update(scene._now)  # Bot 1 stays.
    press(scene, pygame.K_h)
    texts: list[str] = []
    monkeypatch.setattr(
        scene,
        '_text',
        lambda _screen, _font, text, _position, _color=None: texts.append(text),
    )
    scene.render(pygame.Surface((1280, 900)))
    assert table.view.score(0) == 14
    assert 'Total: 0    Live round: 14' in texts

    press(scene, pygame.K_s)
    press(scene, pygame.K_RETURN)
    texts.clear()
    scene.render(pygame.Surface((1280, 900)))
    assert 'Total: 14    Live round: 9' in texts


def test_busted_hand_live_score_is_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    scene, table = make_scene(numbers(3, 2, 3), seats=[Seat('Ann'), Seat('Ben')])
    press(scene, pygame.K_h)
    texts: list[str] = []
    monkeypatch.setattr(
        scene,
        '_text',
        lambda _screen, _font, text, _position, _color=None: texts.append(text),
    )
    scene.render(pygame.Surface((1280, 900)))
    assert table.view.players[0].status is PlayerStatus.BUSTED
    assert 'Total: 0    Live round: 0' in texts


def test_status_text_is_green_when_active_and_red_when_busted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, _ = make_scene(numbers(3, 2, 3), seats=[Seat('Ann'), Seat('Ben')])
    press(scene, pygame.K_h)
    statuses: list[tuple[str, object]] = []
    monkeypatch.setattr(
        scene,
        '_text',
        lambda _screen, _font, text, _position, color=None: statuses.append(
            (text, color)
        ),
    )
    scene.render(pygame.Surface((1280, 900)))
    assert ('BUSTED', DANGER) in statuses
    assert ('ACTIVE', ACTIVE) in statuses


def test_unresolved_card_shows_in_its_drawers_panel_without_changing_live_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modifier = Card(CardType.SUBTRACT, 10)
    scene, table = make_scene(
        numbers(5, 12) + [modifier], player_count=2, rules=VengeanceRules()
    )
    press(scene, pygame.K_h)
    texts: list[str] = []
    drawn: list[Card] = []
    monkeypatch.setattr(
        scene,
        '_text',
        lambda _screen, _font, text, _position, _color=None: texts.append(text),
    )
    monkeypatch.setattr(
        scene, '_draw_card', lambda _screen, card, _rect, **_kwargs: drawn.append(card)
    )
    scene.render(pygame.Surface((1280, 900)))
    assert isinstance(table.view.decision, ChooseTarget)
    assert modifier in drawn
    assert 'Total: 0    Live round: 5' in texts


def test_large_hands_overlap_in_order_with_corners_visible() -> None:
    cards = numbers(*range(12, -1, -1))
    board = _player_rects(10)[0]
    rects = _card_rects(cards, board)
    ordered = sorted(range(len(cards)), key=lambda i: rects[i].x)
    assert [cards[i].value for i in ordered] == list(range(13))
    assert all(board.contains(rect) for rect in rects)
    assert all(abs(rect.width / rect.height - 5 / 7) < 0.02 for rect in rects)
    assert rects[ordered[1]].x < rects[ordered[0]].right  # they overlap
    visible = _visible_card_rects(rects)
    assert not any(
        a.colliderect(b) for i, a in enumerate(visible) for b in visible[i + 1 :]
    )
    assert min(rect.width for rect in visible) >= 25


def test_animation_lands_at_new_cards_sorted_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, table = make_scene(numbers(9, 2, 1), player_count=2)
    scene.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_h))
    scene.update(scene._now)
    scene.update(scene._now + CARD_ANIMATION_MS - 1)
    frame = pygame.Surface((1280, 900), pygame.SRCALPHA)
    scene._draw_animation(frame, table.view)
    arriving = frame.get_bounding_rect()
    scene.update(scene._now + 1)

    drawn: list[tuple[Card, pygame.Rect]] = []
    monkeypatch.setattr(
        scene,
        '_draw_card',
        lambda _screen, card, rect, **_kwargs: drawn.append((card, rect)),
    )
    scene._draw_player(
        pygame.Surface((1280, 900)),
        table.view.players[0],
        _player_rects(2)[0],
        table.view,
    )
    one = next(rect for card, rect in drawn if card.value == 1)
    nine = next(rect for card, rect in drawn if card.value == 9)
    assert one.x < nine.x
    assert abs(arriving.centerx - one.centerx) <= 1
    assert abs(arriving.centery - one.centery) <= 1


def test_deal_flips_and_moves_cards_before_revealing_their_hands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, table = make_scene(numbers(3, 1, 2), animate_deal=True)
    scene.update(0)
    assert play_buttons(scene) == []
    scene.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_h))
    assert table.moves == ()
    texts: list[str] = []
    monkeypatch.setattr(
        scene,
        '_text',
        lambda _screen, _font, text, _position, _color=None: texts.append(text),
    )
    scene.render(pygame.Surface((1280, 900)))
    assert 'Total: 0    Live round: ...' in texts
    assert not any('drew' in text for text in texts)

    def frame() -> pygame.Rect:
        screen = pygame.Surface((1280, 900), pygame.SRCALPHA)
        scene._draw_animation(screen, table.view)
        return screen.get_bounding_rect()

    start = frame()
    scene.update(150)
    moving = frame()
    assert moving.center != start.center
    assert moving.width < start.width

    drawn: list[Card] = []
    monkeypatch.setattr(
        scene, '_draw_card', lambda _screen, card, _rect, **_kwargs: drawn.append(card)
    )
    scene.update(450)
    scene.render(pygame.Surface((1280, 900)))
    assert drawn == [Card(CardType.NUMBER, 3)]

    drawn.clear()
    scene.update(600)
    scene.render(pygame.Surface((1280, 900)))
    assert drawn == [Card(CardType.NUMBER, 3)]
    finish_animations(scene)
    assert [b.label for b in play_buttons(scene)] == ['Hit  [H]', 'Stay  [S]']


def test_flip_three_animates_each_draw_in_order() -> None:
    flip_three = Card(CardType.FLIP_THREE)
    scene, table = make_scene(
        numbers(1, 2) + [flip_three] + numbers(3, 4, 5),
        seats=[Seat('Ann'), Seat('Ben')],
    )
    press(scene, pygame.K_h)
    scene.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_2))
    assert [draw.event.card for draw in scene._draws] == numbers(3, 4, 5)
    assert play_buttons(scene) == []
    scene.update(scene._now)
    scene.update(scene._now + CARD_ANIMATION_MS)
    assert [draw.event.card for draw in scene._draws] == numbers(4, 5)
    assert table.view.players[1].cards == [
        *numbers(2),
        flip_three,
        *numbers(3, 4, 5),
    ]
    finish_animations(scene)
    assert play_buttons(scene)


def test_bot_delay_starts_after_deal_animation() -> None:
    table = Table(
        [Seat('Bot 1', StayBot()), Seat('Bot 2', StayBot())],
        new_game=lambda count, _seed: Game(count, deck=Deck.stacked(numbers(3, 4, 5))),
    )
    scene = GameScene(table)
    deal_end = 2 * CARD_ANIMATION_MS
    scene.update(0)
    scene.update(deal_end)
    scene.update(deal_end)
    scene.update(deal_end + 999)
    assert table.moves == ()
    scene.update(deal_end + 1000)
    assert len(table.moves) == 1


def test_animations_do_not_hide_an_existing_duplicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, table = make_scene(numbers(3, 2, 3), seats=[Seat('Ann'), Seat('Ben')])
    scene.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_h))
    drawn: list[Card] = []
    monkeypatch.setattr(
        scene, '_draw_card', lambda _screen, card, _rect, **_kwargs: drawn.append(card)
    )
    player = table.view.players[0]
    scene._draw_player(
        pygame.Surface((1280, 900)),
        player,
        pygame.Rect(30, 112, 895, 279),
        table.view,
    )
    assert drawn == [Card(CardType.NUMBER, 3)]


def test_round_summary_waits_for_last_draw_then_next_deal_waits_for_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, table = make_scene(numbers(0, 8, 1, 2, 3, 4, 5, 6, 9, 10), player_count=2)
    press(scene, pygame.K_h)
    scene.update(scene._now)  # Bot 1 stays.
    for _ in range(4):
        press(scene, pygame.K_h)
    scene.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_h))
    assert table.round_summary is not None
    assert [
        (draw.event.round_number, draw.event.card.value) for draw in scene._draws
    ] == [(1, 6), (2, 9), (2, 10)]
    assert play_buttons(scene) == []
    texts: list[str] = []
    monkeypatch.setattr(
        scene,
        '_text',
        lambda _screen, _font, text, _position, _color=None: texts.append(text),
    )
    scene.render(pygame.Surface((1280, 900)))
    assert any(text.startswith('Round 1  |') for text in texts)
    scene.update(scene._now)
    scene.update(scene._now + CARD_ANIMATION_MS)
    assert [b.label for b in play_buttons(scene)] == ['Continue  [Enter]']

    scene.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
    assert table.round_summary is None
    assert play_buttons(scene) == []
    finish_animations(scene)
    scene.update(scene._now)  # Bot 1 acts first in round 2 and stays.
    assert play_buttons(scene)


def test_bug_report_pauses_animation_without_skipping_it() -> None:
    scene, _ = make_scene(numbers(3, 4), player_count=2, animate_deal=True)
    remaining = 2 * CARD_ANIMATION_MS - 200
    scene.update(0)
    scene.update(200)
    scene.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F1))
    scene.update(5_000)
    scene.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    scene.update(5_000 + remaining - 1)
    assert play_buttons(scene) == []
    scene.update(5_000 + remaining)
    assert play_buttons(scene)


def type_text(scene: GameScene, text: str) -> None:
    scene.handle_event(pygame.event.Event(pygame.TEXTINPUT, text=text))


def test_history_shows_earlier_rounds_and_pauses_play_until_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, table = make_scene(numbers(3, 1, 2, 7, 8, 9))
    press(scene, pygame.K_s)
    scene.update(scene._now)
    scene.update(scene._now)
    press(scene, pygame.K_RETURN)
    assert table.view.round_number == 2
    press(scene, pygame.K_s)

    press(scene, pygame.K_l)
    assert scene.dialog_open and table.paused
    scene.update(scene._now + 100_000)
    assert table.game.current_player == 1  # bots wait while the history is open
    texts: list[str] = []
    monkeypatch.setattr(
        scene,
        '_text',
        lambda _screen, _font, text, _position, _color=None: texts.append(text),
    )
    scene.render(pygame.Surface((1280, 900)))
    assert {'Round 1 started', 'Round 1 ended', 'Round 2 started'} <= set(texts)

    press(scene, pygame.K_ESCAPE)
    assert not scene.dialog_open and not table.paused


def test_bug_report_dialog_saves_message_and_resumes_play(tmp_path: Path) -> None:
    scene, table = make_scene(numbers(3, 1, 2), report_dir=tmp_path)
    press(scene, pygame.K_s)
    press(scene, pygame.K_F1)
    assert scene.dialog_open

    scene.update(10_000)
    assert table.game.current_player == 1  # bots wait while the dialog is open
    type_text(scene, 'Bot skippedd')
    press(scene, pygame.K_BACKSPACE)
    scene.handle_event(
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=pygame.KMOD_LSHIFT)
    )
    type_text(scene, 'its turn')
    scene.render(pygame.Surface((1280, 900)))
    press(scene, pygame.K_RETURN)

    [report] = tmp_path.iterdir()
    assert 'Bot skipped\nits turn' in report.read_text()
    assert not scene.dialog_open
    assert scene.notice == f'Bug report saved to {report}'
    scene.update(10_000)
    assert table.game.current_player == 2


def test_typing_in_the_dialog_does_not_trigger_game_shortcuts(tmp_path: Path) -> None:
    scene, table = make_scene(numbers(3, 1, 2), report_dir=tmp_path)
    press(scene, pygame.K_F1)
    press(scene, pygame.K_h)
    type_text(scene, 'h')
    assert table.moves == ()


def test_empty_bug_report_is_not_saved(tmp_path: Path) -> None:
    scene, _ = make_scene(numbers(3, 1, 2), report_dir=tmp_path)
    press(scene, pygame.K_F1)
    type_text(scene, '   ')
    press(scene, pygame.K_RETURN)
    assert scene.dialog_open
    assert list(tmp_path.iterdir()) == []


def test_cancelling_the_dialog_saves_nothing(tmp_path: Path) -> None:
    scene, table = make_scene(numbers(3, 1, 2), report_dir=tmp_path)
    click(scene, button(scene, 'Report bug'))
    type_text(scene, 'never mind')
    press(scene, pygame.K_ESCAPE)
    assert not scene.dialog_open
    assert not table.paused
    assert list(tmp_path.iterdir()) == []


def test_save_failure_keeps_the_dialog_open(tmp_path: Path) -> None:
    blocked = tmp_path / 'file'
    blocked.write_text('not a folder')
    scene, _ = make_scene(numbers(3, 1, 2), report_dir=blocked)
    press(scene, pygame.K_F1)
    type_text(scene, 'help')
    press(scene, pygame.K_RETURN)
    assert scene.dialog_open


def test_long_report_messages_wrap_in_the_dialog() -> None:
    scene, _ = make_scene(numbers(3, 1, 2))
    press(scene, pygame.K_F1)
    type_text(scene, 'word ' * 400 + 'x' * 300)
    scene.render(pygame.Surface((1280, 900)))


@pytest.mark.parametrize(
    ('card', 'label'),
    [
        (Card(CardType.NUMBER, 12), '12'),
        (Card(CardType.ADD, 6), '+6'),
        (Card(CardType.MULTIPLY, 2), 'x2'),
        (FREEZE, 'FREEZE'),
        (Card(CardType.FLIP_THREE), 'FLIP 3'),
        (Card(CardType.SECOND_CHANCE), 'SECOND CHANCE'),
    ],
)
def test_card_labels_show_values_signs_and_action_names(card: Card, label: str) -> None:
    assert card_label(card) == label


@pytest.mark.parametrize(
    ('event', 'message'),
    [
        (RoundStarted(2), 'Round 2 started'),
        (DiscardShuffled(2), 'Discard pile reshuffled'),
        (CardDrawn(2, 0, Card(CardType.NUMBER, 4)), 'You drew 4'),
        (MoveChosen(2, 1, Stay()), 'Random bot chose stay'),
        (MoveChosen(2, 2, Hit()), 'Threshold bot chose hit'),
        (MoveChosen(2, 0, Target(2)), 'You chose Threshold bot'),
        (MoveChosen(2, 0, PickCard(1, 0)), 'You chose a card from Random bot'),
        (MoveChosen(2, 1, TakeBonus()), 'Random bot took the bonus'),
        (
            RoundEnded(2, RoundResult(2, (0, 40, 0), (0, 40, 0), 1)),
            'Random bot got Flip 7!',
        ),
        (RoundEnded(2, RoundResult(2, (0, 0, 0), (0, 0, 0), None)), 'Round 2 ended'),
    ],
)
def test_events_are_described_with_seat_names(event: GameEvent, message: str) -> None:
    assert event_text(event, NAMES) == message
