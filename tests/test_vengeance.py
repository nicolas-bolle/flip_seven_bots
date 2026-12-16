from collections import Counter
from random import Random

import pytest

from flip_seven_bots.game import (
    Card,
    CardType,
    ChooseCard,
    ChooseTarget,
    Deck,
    Game,
    Hit,
    HitOrStay,
    PickCard,
    Player,
    PlayerStatus,
    Stay,
    TakeBonus,
    Target,
    VengeanceRules,
)

HIT = Hit()
STAY = Stay()
ZERO = Card(CardType.ZERO, 0)
UNLUCKY = Card(CardType.UNLUCKY_SEVEN, 7)
LUCKY = Card(CardType.LUCKY_THIRTEEN, 13)
ONE_MORE = Card(CardType.JUST_ONE_MORE)
FLIP_FOUR = Card(CardType.FLIP_FOUR)
SWAP = Card(CardType.SWAP)
STEAL = Card(CardType.STEAL)
DISCARD = Card(CardType.DISCARD)
DIVIDE = Card(CardType.DIVIDE, 2)


def number(value: int) -> Card:
    return Card(CardType.NUMBER, value)


def subtract(value: int) -> Card:
    return Card(CardType.SUBTRACT, value)


def game_with(draws: list[Card], *, players: int = 2, brutal: bool = False) -> Game:
    return Game(
        players,
        deck=Deck.stacked(draws),
        rules=VengeanceRules(brutal=brutal, target_score=1_000),
    )


def choose_card(game: Game, player: int, card: Card) -> None:
    move = PickCard(player, game.players[player].cards.index(card))
    assert move in game.legal_moves
    game.apply(move)


def score(cards: list[Card], *, brutal: bool = False) -> int:
    return VengeanceRules(brutal=brutal).score_cards(Player(0, cards=cards))


def test_vengeance_deck_composition() -> None:
    counts = Counter(VengeanceRules().build_deck())
    assert counts.total() == 108
    assert all(counts[number(n)] == n - (n in (7, 13)) for n in range(1, 14))
    assert counts[ZERO] == counts[UNLUCKY] == counts[LUCKY] == 1
    assert all(counts[subtract(n)] == 1 for n in (2, 4, 6, 8, 10))
    assert counts[DIVIDE] == 1
    assert all(
        counts[card] == 2 for card in (ONE_MORE, FLIP_FOUR, SWAP, STEAL, DISCARD)
    )


def test_vengeance_scoring_applies_division_then_subtractions_and_clamps() -> None:
    assert score([number(9), number(4), DIVIDE, subtract(4)]) == 2
    assert score([number(1), DIVIDE, subtract(4)]) == 0
    assert score([number(1), DIVIDE, subtract(4)], brutal=True) == -4
    assert score([number(9), ZERO]) == 0


def test_zero_forces_hit_and_only_zeroes_the_round_score() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = game_with([ZERO, number(4), number(5)])
    assert game.legal_moves == (HIT,)
    assert game.score(1) == 0
    game.apply(HIT)
    assert game.score(1) == 0


def test_zero_holder_who_flips_seven_scores_the_hand_and_bonus() -> None:
    draws = [ZERO, number(8)] + [number(n) for n in range(1, 7)]
    game = Game(
        2,
        deck=Deck.stacked(draws),
        rules=VengeanceRules(target_score=1),
    )
    assert game.legal_moves == (HIT,)
    game.apply(HIT)
    game.apply(STAY)
    for _ in range(5):
        assert game.legal_moves == (HIT,)
        game.apply(HIT)
    assert game.is_finished
    assert game.last_round is not None
    assert game.last_round.scores == (8, 21 + 15)


def test_unlucky_seven_discards_existing_numbers_and_modifiers_without_busting() -> (
    None
):
    game = game_with([number(7), number(4), UNLUCKY])
    game.apply(HIT)
    assert game.players[1].cards == [UNLUCKY]
    assert game.players[1].status is PlayerStatus.ACTIVE
    assert number(7) in game.state.discard


def test_lucky_thirteen_allows_two_thirteens_but_not_three() -> None:
    game = game_with([LUCKY, number(4), number(13), number(5), number(13)])
    game.apply(HIT)
    assert game.score(1) == 26
    game.apply(HIT)
    game.apply(HIT)
    assert game.players[1].status is PlayerStatus.BUSTED


def test_both_thirteens_count_toward_flip_seven() -> None:
    draws = [LUCKY, number(8), number(13)] + [number(n) for n in range(1, 6)]
    game = Game(2, deck=Deck.stacked(draws), rules=VengeanceRules(target_score=1))
    game.apply(HIT)
    game.apply(STAY)
    for _ in range(5):
        game.apply(HIT)
    assert game.last_round is not None
    assert game.last_round.scores == (8, 26 + sum(range(1, 6)) + 15)


def test_just_one_more_can_target_a_stayed_player_and_they_remain_stayed() -> None:
    game = game_with([number(2), number(3), ONE_MORE, number(4)])
    game.apply(STAY)
    game.apply(HIT)
    assert Target(1) in game.legal_moves
    game.apply(Target(1))
    assert game.players[1].cards == [number(2), number(4)]
    assert game.players[1].status is PlayerStatus.STAYED
    assert ONE_MORE in game.state.discard
    assert game.current_player == 0


def test_drawn_modifier_is_unresolved_and_unscored_until_a_player_receives_it() -> None:
    game = game_with([number(5), number(12), subtract(10)])
    game.apply(HIT)
    drawer = game.players[1]
    assert drawer.unresolved == [subtract(10)]
    assert (drawer.cards, game.score(1)) == ([number(5)], 5)
    game.apply(Target(0))
    receiver, drawer = game.players
    assert drawer.unresolved == []
    assert (receiver.cards, game.score(0)) == ([number(12), subtract(10)], 2)


def test_just_one_more_before_a_players_deal_replaces_their_deal() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = game_with([ONE_MORE, number(4), number(9)])
    game.apply(Target(0))
    assert game.players[0].cards == [number(4)]
    assert game.players[0].status is PlayerStatus.STAYED
    assert game.hidden_deck() == (number(9),)


def test_player_with_no_cards_must_hit_after_giving_away_initial_modifier() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = game_with([subtract(2), number(4)])
    game.apply(Target(0))
    assert game.players[1].cards == []
    assert game.legal_moves == (HIT,)


def test_just_one_more_resolves_drawn_action_even_if_everyone_has_stayed() -> None:
    game = game_with([number(2), number(3), ONE_MORE, STEAL, number(4), number(5)])
    game.apply(STAY)
    game.apply(HIT)
    game.apply(Target(0))
    assert isinstance(game.decision, ChooseCard) and game.decision.card == STEAL
    choose_card(game, 1, number(2))
    assert game.last_round is not None
    assert game.last_round.scores == (5, 0)
    assert STEAL in game.state.discard


def test_flip_four_defers_modifiers_and_actions_until_all_draws() -> None:
    game = game_with(
        [number(2), number(3), FLIP_FOUR, subtract(2), STEAL, number(4), number(5)]
    )
    game.apply(HIT)
    game.apply(Target(0))
    decision = game.decision
    assert isinstance(decision, ChooseTarget)
    assert decision.card == subtract(2)
    assert {number(3), number(4), number(5)} <= set(game.players[0].cards)
    game.apply(Target(1))
    decision = game.decision
    assert isinstance(decision, ChooseCard) and decision.card == STEAL
    choose_card(game, 1, number(2))
    assert number(2) in game.players[0].cards


def test_unlucky_seven_during_flip_four_keeps_unresolved_modifier() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = game_with(
        [number(2), number(3), FLIP_FOUR, subtract(2), UNLUCKY, number(4), number(5)]
    )
    game.apply(HIT)
    game.apply(Target(0))
    decision = game.decision
    assert isinstance(decision, ChooseTarget)
    assert decision.card == subtract(2)
    assert number(3) in game.state.discard
    game.apply(Target(1))
    assert subtract(2) in game.players[1].cards


def test_flip_four_stops_on_bust_and_discards_deferred_effects() -> None:
    game = game_with(
        [number(2), number(3), FLIP_FOUR, subtract(2), number(3), number(9)]
    )
    game.apply(HIT)
    game.apply(Target(0))
    assert game.players[0].status is PlayerStatus.BUSTED
    assert isinstance(game.decision, HitOrStay)
    assert FLIP_FOUR in game.state.discard
    assert subtract(2) in game.state.discard
    assert game.hidden_deck() == (number(9),)


def test_flip_seven_during_flip_four_does_not_score_a_modifier_not_yet_played() -> None:
    low = [number(value) for value in range(2, 7)]
    game = game_with([number(1), number(12), *low, FLIP_FOUR, subtract(10), number(8)])
    game.apply(HIT)
    game.apply(STAY)
    for _ in range(4):
        game.apply(HIT)
    game.apply(HIT)
    game.apply(Target(1))
    assert game.last_round is not None
    assert game.last_round.flip_seven_player == 1
    assert game.last_round.scores == (12, 29 + 15)


def test_flip_seven_before_a_deferred_modifier_resolves_does_not_score_it() -> None:
    game = game_with(
        [
            *(number(value) for value in (1, 12, 2, 3, 4)),
            FLIP_FOUR,
            STEAL,
            subtract(10),
            number(5),
            number(6),
        ]
    )
    game.apply(HIT)
    game.apply(STAY)
    game.apply(HIT)
    game.apply(HIT)
    game.apply(HIT)
    game.apply(Target(1))
    choose_card(game, 0, number(12))
    assert game.last_round is not None
    assert game.last_round.flip_seven_player == 1
    assert game.last_round.scores == (0, 33 + 15)


def test_swapped_unlucky_seven_does_not_discard_unresolved_modifier() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = game_with(
        [UNLUCKY, number(3), FLIP_FOUR, SWAP, subtract(2), number(4), number(5)]
    )
    game.apply(HIT)
    game.apply(Target(0))
    decision = game.decision
    assert isinstance(decision, ChooseCard) and decision.card == SWAP
    first = (1, game.players[1].cards.index(UNLUCKY))
    choose_card(game, 1, UNLUCKY)
    # The pending second Swap choice is public, but only the chooser may act on it.
    bystander = game.view(1)
    assert isinstance(bystander.decision, ChooseCard)
    assert (bystander.decision.player, bystander.decision.first) == (0, first)
    assert bystander.current_player == 0
    choose_card(game, 0, number(4))
    decision = game.decision
    assert isinstance(decision, ChooseTarget)
    assert decision.card == subtract(2)
    assert number(3) in game.state.discard
    assert number(5) in game.state.discard
    game.apply(Target(1))
    assert subtract(2) in game.players[1].cards


def test_stealing_duplicate_busts_the_recipient() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = game_with([number(2), number(2), STEAL])
    game.apply(HIT)
    choose_card(game, 0, number(2))
    assert game.players[1].status is PlayerStatus.BUSTED
    assert STEAL in game.state.discard


def test_busted_players_cards_cannot_be_chosen() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = game_with([number(2), number(3), number(2), DISCARD])
    game.apply(HIT)
    game.apply(HIT)
    assert game.players[1].status is PlayerStatus.BUSTED
    decision = game.decision
    assert isinstance(decision, ChooseCard)
    assert {owner for owner, _ in decision.choices} == {0}


def test_stealing_zero_moves_its_effect_to_the_new_owner() -> None:
    game = game_with([ZERO, number(1), number(5), STEAL])
    game.apply(HIT)
    game.apply(HIT)
    choose_card(game, 1, ZERO)
    assert game.score(0) == 0
    assert game.score(1) == 5
    assert STAY in game.legal_moves
    game.apply(STAY)
    assert game.legal_moves == (HIT,)


def test_swap_selects_cards_from_distinct_players() -> None:
    game = game_with([number(2), number(4), SWAP])
    game.apply(HIT)
    choose_card(game, 1, number(2))
    assert all(
        isinstance(move, PickCard) and move.owner == 0 for move in game.legal_moves
    )
    choose_card(game, 0, number(4))
    assert game.players[1].cards == [number(4)]
    assert game.players[0].cards == [number(2)]
    assert SWAP in game.state.discard


def test_steal_can_complete_flip_seven() -> None:
    draws = [number(1), number(7)] + [number(n) for n in range(2, 7)] + [STEAL]
    game = Game(2, deck=Deck.stacked(draws), rules=VengeanceRules(target_score=1))
    game.apply(HIT)
    game.apply(STAY)
    for _ in range(4):
        game.apply(HIT)
    game.apply(HIT)
    choose_card(game, 0, number(7))
    assert game.is_finished
    assert game.last_round is not None
    assert game.last_round.flip_seven_player == 1
    assert game.last_round.scores[1] == sum(range(1, 8)) + 15


def test_discard_selects_a_face_up_card_and_changes_score() -> None:
    game = game_with([number(2), number(4), DISCARD])
    game.apply(HIT)
    choose_card(game, 0, number(4))
    assert game.players[0].cards == []
    assert number(4) in game.state.discard
    assert DISCARD in game.state.discard


@pytest.mark.parametrize('card', [SWAP, STEAL, DISCARD])
def test_untargetable_action_is_discarded(card: Card) -> None:
    game = game_with([card, number(2)])
    assert isinstance(game.decision, HitOrStay)
    assert card in game.state.discard


def test_brutal_mode_modifier_can_give_busted_player_negative_score() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = game_with([number(2), number(3), number(2), subtract(4)], brutal=True)
    game.apply(HIT)
    game.apply(HIT)
    assert Target(1) in game.legal_moves
    game.apply(Target(1))
    assert game.players[1].status is PlayerStatus.BUSTED
    assert game.score(1) == -4


def test_brutal_mode_modifier_held_before_busting_still_counts() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = game_with([number(5), number(12), subtract(10), number(12)], brutal=True)
    game.apply(HIT)
    game.apply(Target(0))
    game.apply(HIT)
    assert game.players[0].status is PlayerStatus.BUSTED
    assert game.score(0) == -10


def test_brutal_mode_zero_holder_scores_zero_despite_modifiers() -> None:
    """Our reading of an unclear rule; see Rules notes in docs/reference.md."""
    game = game_with([ZERO, number(4), subtract(10)], brutal=True)
    game.apply(HIT)
    game.apply(Target(1))
    assert game.players[1].cards == [ZERO, subtract(10)]
    assert game.score(1) == 0


def test_brutal_mode_can_subtract_flip_seven_bonus_from_another_player() -> None:
    draws = [number(0), number(9)] + [number(n) for n in range(1, 7)]
    game = Game(
        2, deck=Deck.stacked(draws), rules=VengeanceRules(brutal=True, target_score=1)
    )
    game.apply(HIT)
    game.apply(STAY)
    for _ in range(5):
        game.apply(HIT)
    assert game.legal_moves == (TakeBonus(), Target(0))
    game.apply(Target(0))
    assert game.last_round is not None
    assert game.last_round.scores == (-6, 21)
    assert game.is_finished


def test_brutal_mode_can_keep_flip_seven_bonus() -> None:
    draws = [number(0), number(9)] + [number(n) for n in range(1, 7)]
    game = Game(
        2, deck=Deck.stacked(draws), rules=VengeanceRules(brutal=True, target_score=1)
    )
    game.apply(HIT)
    game.apply(STAY)
    for _ in range(5):
        game.apply(HIT)
    game.apply(TakeBonus())
    assert game.last_round is not None
    assert game.last_round.scores == (9, 36)


@pytest.mark.parametrize('brutal', [False, True])
def test_seeded_vengeance_game_finishes_with_a_winner(brutal: bool) -> None:
    game = Game(3, random_state=42, rules=VengeanceRules(brutal=brutal))
    rng = Random(0)
    for _ in range(100_000):
        decision = game.decision
        if decision is None:
            break
        if isinstance(decision, HitOrStay):
            seat = decision.player
            stay = decision.can_stay and game.score(seat) >= 25
            game.apply(STAY if stay else HIT)
        else:
            game.apply(rng.choice(game.legal_moves))
    assert game.winners
    assert game.current_player is None
    assert max(player.total_score for player in game.players) >= 200


@pytest.mark.parametrize('brutal', [False, True])
def test_vengeance_card_conservation_through_a_game(brutal: bool) -> None:
    rules = VengeanceRules(brutal=brutal)
    game = Game(3, random_state=7, rules=rules)
    rng = Random(0)
    expected = Counter(rules.build_deck())
    for _ in range(10_000):
        cards = Counter(game.hidden_deck()) + Counter(game.state.discard)
        for player in game.players:
            cards.update(player.cards)
            cards.update(player.unresolved)
        assert cards == expected
        if game.is_finished:
            break
        game.apply(rng.choice(game.legal_moves))
    else:
        pytest.fail('game did not finish')
