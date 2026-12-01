"""Small, reusable decision rules for composing bots.

Each function is deterministic given its arguments: randomness comes only from
an explicit ``rng``. Functions for a specific kind of decision take that
decision, already narrowed by the caller, alongside the view. Lookahead runs
inside ``view.trial()``, so the view is left as it was found.
"""

from collections.abc import Sequence
from random import Random

from flip_seven_bots.game import (
    ChooseTarget,
    FlipSevenBonus,
    GameView,
    HitOrStay,
    Move,
    TakeBonus,
)


def first_legal(view: GameView) -> Move:
    """Choose the first legal move."""
    return _legal_moves(view)[0]


def random_legal(view: GameView, rng: Random) -> Move:
    """Choose uniformly among the legal moves."""
    return rng.choice(_legal_moves(view))


def stay_at_threshold(view: GameView, decision: HitOrStay, threshold: int) -> Move:
    """Stay once the round score reaches ``threshold`` if allowed; otherwise hit."""
    if decision.can_stay and view.score(decision.player) >= threshold:
        return decision.stay()
    return decision.hit()


def prefer_opponent(decision: ChooseTarget) -> Move:
    """Target the first eligible opponent, or the deciding player if no one else is eligible."""
    target = next(
        (t for t in decision.targets if t != decision.player), decision.targets[0]
    )
    return decision.choose(target)


def expected_hit_score(
    view: GameView, decision: HitOrStay, bonuses: Sequence[float] = ()
) -> float:
    """Average round score from hitting once and then staying, over the possible next cards.

    Each distinct card that could be drawn next is weighted by its number of
    copies (see ``GameView.next_cards``), and its effect is played out by the
    rules. Busting scores what the rules award a busted hand, and Flip 7
    includes the bonus. An action card that needs a target is scored as the
    hand before the action resolves.

    ``bonuses[n - 1]`` is added to each outcome that leaves the player, not
    busted and with the round still going, holding ``n`` number cards, more
    than before the hit.
    """
    cards = view.next_cards()
    if not cards:
        raise ValueError('no cards are available to draw')
    round_number = view.round_number
    held = view.players[decision.player].number_count()
    total = 0.0
    copies = 0
    for card, count in cards:
        with view.trial():
            view.apply(decision.hit())
            view.deal(card)
            bonus = _hand_size_bonus(view, decision.player, round_number, held, bonuses)
            score = _round_score_after(view, decision.player, round_number)
            total += count * (score + bonus)
        copies += count
    return total / copies


def maximize_expected_score(
    view: GameView, decision: HitOrStay, bonuses: Sequence[float] = ()
) -> Move:
    """Hit only if ``expected_hit_score`` beats the current round score; otherwise stay."""
    if not decision.can_stay:
        return decision.hit()
    if expected_hit_score(view, decision, bonuses) > view.score(decision.player):
        return decision.hit()
    return decision.stay()


def _legal_moves(view: GameView) -> tuple[Move, ...]:
    decision = view.decision
    if decision is None or decision.player != view.seat:
        raise ValueError('the view has no legal moves for its seat')
    return decision.moves


def _hand_size_bonus(
    view: GameView,
    player: int,
    round_number: int,
    held: int,
    bonuses: Sequence[float],
) -> float:
    # A round that ended on this draw has cleared the hands; it ended by a
    # bust, Flip 7, or the player stopping, none of which earn a bonus.
    if view.round_number != round_number:
        return 0.0
    hand = view.players[player]
    count = hand.number_count()
    if hand.is_busted or count <= held or count > len(bonuses):
        return 0.0
    return bonuses[count - 1]


def _round_score_after(view: GameView, player: int, round_number: int) -> int:
    """``player``'s score for round ``round_number``, taking a pending Flip 7 bonus."""
    if isinstance(view.decision, FlipSevenBonus):
        view.apply(TakeBonus())
    result = view.last_round
    if result is not None and result.round_number == round_number:
        return result.scores[player]
    return view.score(player)
