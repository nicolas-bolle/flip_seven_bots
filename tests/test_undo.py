from random import Random

import pytest

from flip_seven_bots.game import (
    Card,
    CardType,
    Deck,
    DiscardShuffled,
    Game,
    Hit,
    Move,
    Rules,
    Stay,
    VengeanceRules,
)


def number(value: int) -> Card:
    return Card(CardType.NUMBER, value)


def snapshot(game: Game) -> tuple[object, ...]:
    state = game.state
    return (
        [
            (p.status, list(p.cards), list(p.unresolved), p.total_score)
            for p in state.players
        ],
        list(state.discard),
        dict(state.draw_pile),
        state.draw_count,
        state.round_number,
        state.dealer,
        state.waiting,
        state.tasks,
        state.last_round,
        state.winners,
        game.hidden_deck(),
        game.history,
    )


@pytest.mark.parametrize(
    'rules',
    [Rules(), VengeanceRules(), VengeanceRules(brutal=True)],
    ids=['base', 'vengeance', 'brutal'],
)
@pytest.mark.parametrize('random_state', range(8))
def test_undo_restores_every_earlier_decision_and_redo_replays_the_game(
    rules: Rules, random_state: int
) -> None:
    rng = Random(random_state)
    game = Game(
        2 + random_state % 4,
        random_state=random_state,
        dealer=random_state % 2,
        rules=rules,
    )
    snapshots = [snapshot(game)]
    moves: list[Move] = []
    while not game.is_finished:
        move = rng.choice(game.legal_moves)
        game.apply(move)
        moves.append(move)
        snapshots.append(snapshot(game))

    for expected in reversed(snapshots[:-1]):
        game.undo()
        assert snapshot(game) == expected
    assert not game.can_undo

    for move in moves:
        game.apply(move)
    assert snapshot(game) == snapshots[-1]


def test_undoing_a_reshuffle_restores_the_order_redrawn_on_redo() -> None:
    # Round 1 busts seat 1 on the second 5 and seat 0 stays on the 1; round 2's
    # deal empties the draw pile so its first hit reshuffles the discard pile.
    game = Game(
        2, deck=Deck.stacked([number(5), number(1), number(5), number(2), number(3)])
    )
    game.apply(Hit())
    game.apply(Stay())
    assert game.round_number == 2 and game.state.draw_count == 0
    before = snapshot(game)
    game.apply(Hit())
    assert DiscardShuffled(2) in game.history
    after = snapshot(game)
    game.undo()
    assert snapshot(game) == before
    game.apply(Hit())
    assert snapshot(game) == after


def test_undo_removes_the_undone_events_from_history() -> None:
    game = Game(2, random_state=3)
    history = game.history
    game.apply(game.legal_moves[0])
    assert len(game.history) > len(history)
    game.undo()
    assert game.history == history


def test_undo_needs_a_move_to_undo() -> None:
    game = Game(2, random_state=3)
    assert not game.can_undo
    with pytest.raises(ValueError, match='no move'):
        game.undo()
