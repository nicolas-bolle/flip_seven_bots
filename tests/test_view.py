from collections import Counter
from random import Random

import pytest

from flip_seven_bots.bots import RandomBot, ThresholdBot
from flip_seven_bots.game import (
    Bot,
    Card,
    CardDrawn,
    CardType,
    Deck,
    DiscardShuffled,
    Game,
    GameView,
    Hit,
    Move,
    Rules,
    Stay,
    VengeanceRules,
)


def number(value: int) -> Card:
    return Card(CardType.NUMBER, value)


def opening(random_state: int = 7) -> tuple[Game, GameView]:
    game = Game(3, random_state=random_state)
    assert game.current_player is not None
    assert Hit() in game.legal_moves
    return game, game.view(game.current_player)


def public(game: Game | GameView) -> tuple[object, ...]:
    state = game.state
    return (
        [
            (p.status, list(p.cards), list(p.unresolved), p.total_score)
            for p in state.players
        ],
        list(state.discard),
        state.draw_pile_cards(),
        state.round_number,
        state.dealer,
        state.waiting,
        state.tasks,
        state.last_round,
        state.winners,
    )


def drawn_after_hit(view: GameView) -> list[Card]:
    start = view.state.mark()
    view.apply(Hit())
    view.advance()
    return [e.card for e in view.state.history(start) if isinstance(e, CardDrawn)]


class LeavesChangesBehind(Bot):
    """Chooses as ``inner`` does, then plays that move on in the view it was given."""

    def __init__(self, inner: Bot):
        self._inner = inner

    def choose(self, view: GameView) -> Move:
        move = self._inner.choose(view)
        view.apply(move)
        view.advance(Random(0))
        return move


def test_view_matches_the_public_game() -> None:
    game, view = opening()
    assert public(view) == public(game)
    assert view.legal_moves == game.legal_moves
    assert all(view.score(seat) == game.score(seat) for seat in range(3))


def test_view_shares_no_mutable_state_with_the_game() -> None:
    game, view = opening()
    assert view.state is not game.state
    assert view.state.discard is not game.state.discard
    assert view.state.draw_pile is not game.state.draw_pile
    for mine, real in zip(view.players, game.players):
        assert mine is not real
        assert mine.cards is not real.cards and mine.unresolved is not real.unresolved
    assert not view.state.journal


def test_changing_a_view_does_not_change_the_game() -> None:
    game, view = opening()
    before = public(game)
    view.pin_deck(Random(1))
    view.play(
        [
            LeavesChangesBehind(RandomBot(random_state=random_state))
            for random_state in range(3)
        ],
        until='game',
    )
    assert view.is_finished
    assert public(game) == before


def test_view_does_not_reveal_the_draw_order() -> None:
    # Same public state, different hidden order: views and imagined decks must agree.
    rest = [number(value) for value in range(1, 9)]
    games = [
        Game(2, deck=Deck.stacked([number(12), number(11), *order]))
        for order in (rest, rest[::-1])
    ]
    views = [game.view(1) for game in games]
    assert public(views[0]) == public(views[1])
    for view in views:
        view.pin_deck(Random(5))
    assert drawn_after_hit(views[0]) == drawn_after_hit(views[1])


def test_draw_pile_is_the_sorted_hidden_composition() -> None:
    game, view = opening()
    assert Counter(view.draw_pile) == Counter(game.hidden_deck())
    assert view.draw_pile != game.hidden_deck()
    assert view.cards_remaining == len(game.hidden_deck())


def test_next_cards_count_every_card_in_the_draw_pile() -> None:
    _, view = opening()
    assert dict(view.next_cards()) == Counter(view.draw_pile)


def test_dealing_a_card_draws_that_card() -> None:
    _, view = opening()
    rare = min(set(view.draw_pile), key=view.draw_pile.count)
    view.apply(Hit())
    view.deal(rare)
    assert CardDrawn(1, view.seat, rare) in view.state.history()


def test_dealt_cards_must_be_available() -> None:
    _, view = opening()
    view.apply(Hit())
    with pytest.raises(ValueError, match='not available'):
        view.deal(Card(CardType.ZERO))


def test_a_move_is_rejected_while_a_card_is_needed() -> None:
    _, view = opening()
    view.apply(Hit())
    with pytest.raises(TypeError, match='expected a card'):
        view.apply(Stay())


def test_a_card_is_rejected_while_a_decision_is_needed() -> None:
    _, view = opening()
    with pytest.raises(ValueError, match='illegal move'):
        view.deal(view.draw_pile[0])


def test_an_empty_draw_pile_deals_from_the_discard_pile_and_reshuffles_it() -> None:
    # Busting on the second 5 and staying on the 1 discards all three; round 2
    # deals the 3 and 4, emptying the draw pile.
    game = Game(
        2, deck=Deck.stacked([number(5), number(1), number(5), number(3), number(4)])
    )
    game.apply(Hit())
    game.apply(Stay())
    assert game.round_number == 2
    view = game.view(0)
    assert view.cards_remaining == 0
    assert dict(view.next_cards()) == {number(5): 2, number(1): 1}
    start = view.state.mark()
    view.apply(Hit())
    view.deal(number(5))
    assert DiscardShuffled(2) in view.state.history(start)
    assert view.discard == ()
    assert Counter(view.draw_pile) == {number(5): 1, number(1): 1}


def test_sampled_draws_come_from_the_given_rng() -> None:
    _, view = opening()
    draws = []
    for random_state in range(5):
        with view.trial():
            view.apply(Hit())
            draws.append(view.draw(Random(random_state)))
    assert len(set(draws)) > 1
    with view.trial():
        view.apply(Hit())
        assert view.draw(Random(0)) == draws[0]


def test_drawing_needs_an_rng_or_a_pinned_deck() -> None:
    _, view = opening()
    view.apply(Hit())
    with pytest.raises(ValueError, match='rng'):
        view.draw()


def test_pinned_decks_repeat_the_same_cards_after_rolling_back() -> None:
    _, view = opening()
    view.pin_deck(Random(3))
    with view.trial():
        first = drawn_after_hit(view)
    with view.trial():
        assert drawn_after_hit(view) == first


def test_pinned_decks_come_from_the_given_rng() -> None:
    _, view = opening()
    draws = set()
    for random_state in range(5):
        with view.trial():
            view.pin_deck(Random(random_state))
            draws.add(tuple(drawn_after_hit(view)))
    assert len(draws) > 1


def test_cards_cannot_be_chosen_while_a_deck_is_pinned() -> None:
    _, view = opening()
    view.pin_deck(Random(0))
    view.apply(Hit())
    with pytest.raises(ValueError, match='pinned'):
        view.deal(view.draw_pile[0])


def test_trial_rolls_back_when_an_exception_is_raised() -> None:
    _, view = opening()
    before = public(view)
    with pytest.raises(RuntimeError), view.trial():
        view.apply(Hit())
        view.draw(Random(0))
        raise RuntimeError
    assert public(view) == before


def test_rolling_back_restores_the_deck_pinned_at_the_mark() -> None:
    _, view = opening()
    mark = view.mark()
    view.pin_deck(Random(0))
    drawn_after_hit(view)
    view.rollback(mark)
    view.apply(Hit())
    with pytest.raises(ValueError, match='rng'):
        view.draw()


def test_playing_a_round_stops_before_the_next_deal() -> None:
    _, view = opening()
    view.pin_deck(Random(2))
    view.play([ThresholdBot(threshold=15)] * 3)
    assert view.last_round is not None and view.last_round.round_number == 1
    assert view.round_number == 2 and view.card_for is not None


@pytest.mark.parametrize(
    'rules',
    [Rules(), VengeanceRules(), VengeanceRules(brutal=True)],
    ids=['base', 'vengeance', 'brutal'],
)
def test_playouts_undo_what_bots_leave_behind(rules: Rules) -> None:
    def finish(bots: list[Bot]) -> tuple[object, ...]:
        view = Game(3, random_state=4, rules=rules).view(0)
        view.pin_deck(Random(9))
        view.play(bots, until='game')
        return public(view)

    tidy: list[Bot] = [
        RandomBot(random_state=random_state) for random_state in range(3)
    ]
    messy: list[Bot] = [
        LeavesChangesBehind(RandomBot(random_state=random_state))
        for random_state in range(3)
    ]
    assert finish(tidy) == finish(messy)


def test_playing_needs_a_bot_for_each_deciding_seat() -> None:
    _, view = opening()
    with pytest.raises(ValueError, match='no bot'):
        view.play([None, None, None], Random(0))


def test_view_rejects_a_seat_outside_the_game() -> None:
    game, _ = opening()
    with pytest.raises(ValueError, match='seat'):
        game.view(3)
