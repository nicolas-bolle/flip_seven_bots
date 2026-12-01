"""Evaluate moves by simulating the rest of the round on imagined decks."""

from collections.abc import Sequence
from random import Random

from flip_seven_bots.game import Bot, GameView, Move


def estimate(view: GameView, move: Move, rollout: Bot, seeds: Sequence[int]) -> float:
    """Average round margin after making ``move``, over one imagined deck per seed.

    For each seed, a draw order is pinned from it, ``move`` is made, and the
    round is played out with ``rollout`` controlling every seat. The margin is
    the view's seat's round score minus the best opponent's. The view is left
    unchanged.
    """
    if not seeds:
        raise ValueError('at least one seed is required')
    me = view.seat
    bots = [rollout] * len(view.players)
    total = 0
    for seed in seeds:
        with view.trial():
            view.pin_deck(Random(seed))
            round_number = view.round_number
            view.apply(move)
            if view.round_number == round_number:
                view.play(bots, until='round')
            result = view.last_round
            assert result is not None and result.round_number == round_number
        opponents = (
            score for player, score in enumerate(result.scores) if player != me
        )
        total += result.scores[me] - max(opponents, default=0)
    return total / len(seeds)


def best_move(view: GameView, rollout: Bot, *, samples: int, rng: Random) -> Move:
    """Choose the legal move with the best ``estimate``, for any kind of decision.

    Every move is evaluated on the same ``samples`` decks (common random
    numbers). A lone legal move is returned without simulating.
    """
    if samples < 1:
        raise ValueError('samples must be at least one')
    decision = view.decision
    if decision is None or decision.player != view.seat:
        raise ValueError('the view has no legal moves for its seat')
    moves = decision.moves
    if len(moves) == 1:
        return moves[0]
    seeds = [rng.getrandbits(64) for _ in range(samples)]
    return max(moves, key=lambda move: estimate(view, move, rollout, seeds))
