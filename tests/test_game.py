from collections import Counter

import pytest

from flip_seven_bots.game import (
    MAX_PLAYERS_PER_GAME,
    Card,
    CardDrawn,
    CardType,
    ChooseTarget,
    Deck,
    DiscardShuffled,
    Game,
    GameEvent,
    Hit,
    HitOrStay,
    Player,
    PlayerStatus,
    Rules,
    Stay,
    Target,
)

FREEZE = Card(CardType.FREEZE)
FLIP_THREE = Card(CardType.FLIP_THREE)
CHANCE = Card(CardType.SECOND_CHANCE)


def number(value: int) -> Card:
    return Card(CardType.NUMBER, value)


def stacked_game(
    draws: list[Card], player_count: int = 2, *, rules: Rules | None = None
) -> Game:
    """With the default dealer 0, player 1 is dealt first and acts first."""
    return Game(player_count, deck=Deck.stacked(draws), rules=rules)


def round_events(game: Game) -> list[GameEvent]:
    return [event for event in game.history if event.round_number == game.round_number]


class FreezeScoresTenRules(Rules):
    def score_cards(self, player: Player, *, flip_seven: bool = False) -> int:
        return sum(10 if card == FREEZE else card.value for card in player.cards)


def test_deck_has_base_game_composition() -> None:
    counts = Counter(Rules().build_deck())
    assert counts.total() == 94
    assert counts[number(0)] == 1
    assert all(counts[number(value)] == value for value in range(1, 13))
    assert counts[FREEZE] == counts[FLIP_THREE] == counts[CHANCE] == 3


def test_multiplier_doubles_numbers_before_adding_modifiers() -> None:
    cards = [number(5), number(11), Card(CardType.MULTIPLY, 2), Card(CardType.ADD, 4)]
    assert Rules().score_cards(Player(0, cards=cards)) == 36


def test_dealer_rotates_and_player_left_of_dealer_starts() -> None:
    game = stacked_game([number(n) for n in range(1, 7)], player_count=3)
    assert game.dealer == 0
    assert [player.cards for player in game.players] == [
        [number(3)],
        [number(1)],
        [number(2)],
    ]
    assert game.current_player == 1

    for _ in range(3):
        game.apply(Stay())
    assert game.round_number == 2
    assert game.dealer == 1
    assert game.players[2].cards == [number(4)]
    assert game.current_player == 2


def test_history_keeps_events_of_earlier_rounds() -> None:
    game = stacked_game([number(n) for n in range(1, 5)])
    game.apply(Stay())
    game.apply(Stay())
    assert [(type(event).__name__, event.round_number) for event in game.history] == [
        ('RoundStarted', 1),
        ('CardDrawn', 1),
        ('CardDrawn', 1),
        ('MoveChosen', 1),
        ('MoveChosen', 1),
        ('RoundEnded', 1),
        ('RoundStarted', 2),
        ('CardDrawn', 2),
        ('CardDrawn', 2),
    ]


def test_flip_three_defers_freeze_but_second_chance_saves_a_duplicate_at_once() -> None:
    draws = [number(2), number(4), FLIP_THREE, FREEZE, CHANCE, number(2)]
    game = stacked_game(draws)
    game.apply(Hit())
    game.apply(Target(1))

    assert isinstance(game.decision, ChooseTarget)
    assert game.decision.card == FREEZE
    assert game.players[1].status == PlayerStatus.ACTIVE
    assert game.state.discard == [CHANCE, number(2)]
    assert FLIP_THREE in game.players[1].cards
    assert CHANCE not in game.players[1].cards
    assert [e.card for e in round_events(game) if isinstance(e, CardDrawn)] == draws

    game.apply(Target(0))
    assert game.players[0].status == PlayerStatus.STAYED
    assert game.current_player == 1


def test_resolved_action_cards_remain_with_their_recipients() -> None:
    game = stacked_game(
        [number(2), number(4), FLIP_THREE, FREEZE, number(5), number(6)]
    )
    game.apply(Hit())
    assert FLIP_THREE in game.players[1].unresolved
    game.apply(Target(0))

    assert isinstance(game.decision, ChooseTarget)
    assert game.decision.card == FREEZE
    assert FLIP_THREE not in game.state.discard
    assert FLIP_THREE in game.players[0].cards
    assert FREEZE in game.players[0].unresolved

    game.apply(Target(1))
    assert FREEZE not in game.state.discard
    assert FREEZE in game.players[1].cards
    assert FREEZE not in game.players[0].unresolved


def test_bust_keeps_cancelled_deferred_actions_until_round_end() -> None:
    game = stacked_game([number(2), number(4), FLIP_THREE, FREEZE, number(2)])
    game.apply(Hit())
    game.apply(Target(1))

    assert game.players[1].status is PlayerStatus.BUSTED
    assert game.state.discard == []
    assert FLIP_THREE in game.players[1].cards
    assert FREEZE in game.players[1].unresolved


def test_bust_during_deferred_flip_keeps_remaining_deferred_actions() -> None:
    game = stacked_game(
        [number(2), number(4), FLIP_THREE, FLIP_THREE, FREEZE, number(5), number(2)]
    )
    game.apply(Hit())
    game.apply(Target(1))
    decision = game.decision
    assert isinstance(decision, ChooseTarget) and decision.card == FLIP_THREE
    game.apply(Target(1))

    assert game.players[1].status is PlayerStatus.BUSTED
    assert game.players[1].cards.count(FLIP_THREE) == 2
    assert FREEZE in game.players[1].unresolved
    assert game.state.discard == []


def test_flip_three_is_not_reshuffled_during_its_own_draws() -> None:
    game = stacked_game(
        [CHANCE, number(8), number(2), number(9), FLIP_THREE, number(2), number(5)]
    )
    game.apply(Hit())
    game.apply(Hit())
    game.apply(Hit())
    game.apply(Target(1))

    events = round_events(game)
    draws = [event.card for event in events if isinstance(event, CardDrawn)]
    assert len(draws) == 8
    assert FLIP_THREE not in draws[-3:]
    assert any(isinstance(event, DiscardShuffled) for event in events)
    assert FLIP_THREE not in game.state.discard
    assert FLIP_THREE in game.players[1].cards


def test_freeze_is_not_reshuffled_during_the_round() -> None:
    draws = [CHANCE, number(8), number(9), number(2), number(7), FREEZE, number(2)]
    game = stacked_game(draws, player_count=3)
    game.apply(Hit())
    game.apply(Hit())
    game.apply(Hit())
    game.apply(Target(0))
    game.apply(Hit())
    game.apply(Hit())

    assert FREEZE in game.players[0].cards
    assert FREEZE not in game.state.discard
    assert any(isinstance(event, DiscardShuffled) for event in round_events(game))
    assert all(event.card != FREEZE for event in game.recent_draws)


@pytest.mark.parametrize('target_score', [1, 1000])
def test_action_cards_are_discarded_once_round_ends(target_score: int) -> None:
    draws = [number(2), number(4), FLIP_THREE, number(5), number(6), FREEZE]
    draws += [number(8), number(9)]
    game = stacked_game(draws, rules=Rules(target_score=target_score))
    game.apply(Hit())
    game.apply(Target(0))
    game.apply(Target(1))
    assert FREEZE in game.players[1].cards
    assert FLIP_THREE in game.players[0].cards
    game.apply(Stay())

    assert game.last_round is not None
    assert game.state.discard.count(FREEZE) == 1
    assert game.state.discard.count(FLIP_THREE) == 1
    assert all(FREEZE not in player.cards for player in game.players)
    assert all(FLIP_THREE not in player.cards for player in game.players)


def test_retained_action_cards_are_included_in_custom_round_scoring() -> None:
    rules = FreezeScoresTenRules(target_score=1)
    game = stacked_game([number(2), number(4), FREEZE], rules=rules)
    game.apply(Hit())
    game.apply(Target(0))
    assert game.score(0) == 14
    game.apply(Stay())
    assert game.last_round is not None
    assert game.last_round.scores == (14, 2)


def test_flip_seven_discards_unfinished_actions_even_at_game_end() -> None:
    draws = [number(0), number(9), *(number(n) for n in (1, 2, 3, 4))]
    draws += [FLIP_THREE, FREEZE, number(5), number(6)]
    game = stacked_game(draws, rules=Rules(target_score=1))
    game.apply(Hit())
    game.apply(Stay())
    for _ in range(4):
        game.apply(Hit())
    game.apply(Target(1))

    assert game.is_finished
    assert game.state.discard == [FLIP_THREE, FREEZE]
    assert all(card.kind is CardType.NUMBER for card in game.players[1].cards)


def test_bust_cancels_deferred_actions() -> None:
    game = stacked_game([number(2), number(4), FLIP_THREE, FREEZE, number(2)])
    game.apply(Hit())
    game.apply(Target(1))

    assert game.players[1].status == PlayerStatus.BUSTED
    assert isinstance(game.decision, HitOrStay)
    assert game.current_player == 0


def test_flip_three_drawn_during_flip_three_resolves_after_the_draws() -> None:
    game = stacked_game(
        [number(2), number(4), FLIP_THREE, FLIP_THREE, number(5), number(6)]
        + [number(7), number(8), number(9)]
    )
    game.apply(Hit())
    game.apply(Target(0))

    assert isinstance(game.decision, ChooseTarget)
    assert game.decision.card == FLIP_THREE
    assert game.current_player == 0
    assert {number(5), number(6)} <= set(game.players[0].cards)
    assert game.legal_moves == (Target(0), Target(1))

    game.apply(Target(1))
    assert game.players[1].cards[-3:] == [number(7), number(8), number(9)]


def test_busted_player_scores_zero() -> None:
    game = stacked_game([number(5), number(3), number(5)])
    game.apply(Hit())
    assert game.score(1) == 0

    game.apply(Stay())
    assert game.last_round is not None
    assert game.last_round.scores == (3, 0)


def test_second_chance_saves_a_duplicate_number() -> None:
    game = stacked_game([number(7), number(4), CHANCE, number(7)])
    game.apply(Hit())
    game.apply(Stay())
    game.apply(Hit())

    assert game.players[1].status is PlayerStatus.ACTIVE
    assert game.players[1].cards == [number(7)]
    assert game.state.discard == [CHANCE, number(7)]


def test_seven_numbers_end_round_and_award_bonus() -> None:
    game = stacked_game(
        [number(0), number(8), *(number(n) for n in (1, 2, 3, 4, 5, 6, 9, 10))]
    )
    game.apply(Hit())
    game.apply(Stay())
    for _ in range(5):
        game.apply(Hit())

    assert game.round_number == 2
    assert game.last_round is not None
    assert game.last_round.scores == (8, 36)
    assert game.last_round.flip_seven_player == 1


def test_seven_numbers_during_flip_three_end_round_immediately() -> None:
    draws = [number(0), number(8), *(number(n) for n in (1, 2, 3)), FLIP_THREE]
    draws += [number(n) for n in (4, 5, 6, 9, 10)]
    game = stacked_game(draws)
    game.apply(Hit())
    game.apply(Stay())
    for _ in range(3):
        game.apply(Hit())
    game.apply(Target(1))

    assert game.last_round is not None
    assert game.last_round.flip_seven_player == 1
    assert game.last_round.scores == (8, 21 + 15)
    assert game.players[0].cards == [number(9)]
    assert game.players[1].cards == [number(10)]


def test_only_active_player_must_target_themselves() -> None:
    game = stacked_game([number(3), number(4), FREEZE])
    game.apply(Stay())
    game.apply(Hit())

    assert game.decision == ChooseTarget(0, FREEZE, (0,))
    game.apply(Target(0))
    assert game.last_round is not None


def test_illegal_move_is_rejected() -> None:
    game = stacked_game([number(2), number(4)])
    with pytest.raises(ValueError, match='illegal move'):
        game.apply(Target(0))


def test_second_chance_must_be_given_to_an_eligible_player() -> None:
    game = stacked_game([CHANCE, number(4), CHANCE])

    game.apply(Hit())
    assert game.decision == ChooseTarget(1, CHANCE, (0,))

    game.apply(Target(0))
    assert game.players[1].cards.count(CHANCE) == 1
    assert game.players[0].cards.count(CHANCE) == 1
    assert game.current_player == 0


def test_extra_second_chance_is_discarded_if_no_recipient() -> None:
    game = stacked_game([CHANCE, CHANCE, CHANCE])

    game.apply(Hit())
    assert game.players[1].cards == [CHANCE]
    assert game.state.discard == [CHANCE]
    assert isinstance(game.decision, HitOrStay)
    assert Stay() in game.legal_moves


def test_discard_is_reshuffled_for_next_round() -> None:
    game = stacked_game([number(2), number(4)])
    game.apply(Stay())
    game.apply(Stay())

    assert game.round_number == 2
    assert game.last_round is not None
    assert game.last_round.scores == (4, 2)
    assert game.state.discard == []
    assert {tuple(player.cards) for player in game.players} == {
        (number(2),),
        (number(4),),
    }
    events = round_events(game)
    assert sum(isinstance(event, DiscardShuffled) for event in events) == 1


@pytest.mark.parametrize(
    ('draws', 'winners'),
    [([number(5), number(5)], (0, 1)), ([number(5), number(3)], (1,))],
    ids=['tie', 'single-winner'],
)
def test_match_ends_after_round_reaching_target(
    draws: list[Card], winners: tuple[int, ...]
) -> None:
    game = stacked_game(draws, rules=Rules(target_score=5))

    game.apply(Stay())
    assert not game.is_finished
    game.apply(Stay())

    assert game.winners == game.view(0).winners == winners
    assert game.current_player is None
    assert game.legal_moves == ()
    with pytest.raises(ValueError, match='illegal move'):
        game.apply(Hit())


@pytest.mark.parametrize(
    ('player_count', 'dealer', 'random_state', 'message'),
    [
        (0, 0, None, 'player_count'),
        (1, 0, None, 'player_count'),
        (MAX_PLAYERS_PER_GAME + 1, 0, None, 'player_count'),
        (2, -1, None, 'dealer'),
        (2, 2, None, 'dealer'),
        (2, 0, 1, 'deck or a random_state'),
    ],
)
def test_game_rejects_bad_player_count_dealer_or_seeded_stacked_deck(
    player_count: int, dealer: int, random_state: int | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Game(
            player_count,
            dealer=dealer,
            random_state=random_state,
            deck=Deck.stacked([number(1)] * 2),
        )


@pytest.mark.parametrize('seat', [-1, 2])
def test_view_rejects_a_seat_outside_the_game(seat: int) -> None:
    game = Game(2, random_state=42)
    with pytest.raises(ValueError, match='seat'):
        game.view(seat)


def test_draw_fails_if_deck_and_discard_are_exhausted() -> None:
    game = stacked_game([number(2), number(3)])
    with pytest.raises(RuntimeError, match='deck is empty'):
        game.apply(Hit())


def test_freezing_player_during_initial_deal_skips_their_deal() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = stacked_game([FREEZE, number(9)])
    decision = game.decision
    assert isinstance(decision, ChooseTarget) and decision.card == FREEZE

    game.apply(Target(0))
    assert game.players[0].status is PlayerStatus.STAYED
    assert game.players[0].cards == [FREEZE]
    assert game.state.discard == []
    assert game.players[1].cards == []
    assert game.legal_moves == (Hit(),)

    game.apply(Hit())
    assert game.players[1].cards == [number(9)]


def test_flip_three_before_a_players_deal_still_deals_them_a_card() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = stacked_game([FLIP_THREE, *(number(n) for n in (1, 2, 3, 4))])
    game.apply(Target(0))
    hand = [FLIP_THREE, number(1), number(2), number(3), number(4)]
    assert game.players[0].cards == hand
    assert game.players[0].status is PlayerStatus.ACTIVE
