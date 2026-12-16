"""Small, reusable decision rules for composing bots.

Each function is deterministic given its arguments: randomness comes only from
an explicit ``rng``. Functions for a specific kind of decision take that
decision, already narrowed by the caller, alongside the view. Lookahead runs
inside ``view.trial()``, so the view is left as it was found.
"""

from collections.abc import Callable, Iterator, Sequence
from random import Random

from flip_seven_bots.game import (
    CardType,
    ChooseTarget,
    Decision,
    FlipSevenBonus,
    GameView,
    HitOrStay,
    Move,
    Stay,
    TakeBonus,
)

_FLIP_EXACT_DRAW_BUDGET = 64
_FLIP_SAMPLES = 64

_FlipEvaluation = Callable[[GameView], tuple[float, ...]]
_SecondChancePolicy = Callable[[GameView, ChooseTarget], Move]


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
    return hit_outlook(view, decision, bonuses)[0]


def hit_outlook(
    view: GameView, decision: HitOrStay, bonuses: Sequence[float] = ()
) -> tuple[float, float]:
    """Return the expected score and bust probability from the same one-draw branches."""
    cards = view.next_cards()
    if not cards:
        raise ValueError('no cards are available to draw')
    round_number = view.round_number
    held = view.players[decision.player].number_count()
    total = 0.0
    copies = 0
    busts = 0
    with view.trial():
        view.apply(decision.hit())
        for card, count in cards:
            with view.trial():
                view.deal(card)
                bonus = _hand_size_bonus(
                    view, decision.player, round_number, held, bonuses
                )
                if isinstance(view.decision, FlipSevenBonus):
                    view.apply(TakeBonus())
                result = view.last_round
                if result is not None and result.round_number == round_number:
                    score = result.scores[decision.player]
                    # Without a Flip 7, only a bust can end the round on this draw.
                    busted = result.flip_seven_player is None
                else:
                    score = view.score(decision.player)
                    busted = view.players[decision.player].is_busted
                total += count * (score + bonus)
                busts += count * busted
            copies += count
    return total / copies, busts / copies


def maximize_expected_score(
    view: GameView, decision: HitOrStay, bonuses: Sequence[float] = ()
) -> Move:
    """Hit only if ``expected_hit_score`` beats the current round score; otherwise stay."""
    if not decision.can_stay:
        return decision.hit()
    if expected_hit_score(view, decision, bonuses) > view.score(decision.player):
        return decision.hit()
    return decision.stay()


def choose_risk_adjusted_hit(
    view: GameView,
    decision: HitOrStay,
    losing_aggression: float,
    winning_conservativeness: float,
) -> Move:
    """Adjust the expected gain by the bot's live lag or lead and bust odds."""
    if not decision.can_stay:
        return decision.hit()
    expected, bust = hit_outlook(view, decision)
    margin = _lead(_live_scores(view), decision.player)
    scale = max(1, view.rules.target_score)
    lag = min(1.0, max(0.0, -margin / scale))
    lead = min(1.0, max(0.0, margin / scale))
    advantage = (
        expected
        - view.score(decision.player)
        + (1 - bust) * lag * losing_aggression
        - bust * lead * winning_conservativeness
    )
    return decision.hit() if advantage > 0 else decision.stay()


def freeze_target(
    view: GameView,
    decision: ChooseTarget,
    losing_aggression: float,
    winning_conservativeness: float,
) -> Move:
    """Freeze the bot if it would stay, otherwise stop the leading eligible opponent."""
    if len(decision.targets) == 1:
        return decision.moves[0]
    seat = decision.player
    if (
        seat in decision.targets
        and view.me.is_active
        and view.me.cards
        and all(card.kind is not CardType.ZERO for card in view.me.cards)
    ):
        # Evaluate a normal turn instead of resolving the pending Freeze.
        with view.trial():
            turn = HitOrStay(seat, can_stay=True)
            view.state.set(view.state, 'tasks', ())
            view.state.set_waiting(turn)
            would_stay = isinstance(
                choose_risk_adjusted_hit(
                    view, turn, losing_aggression, winning_conservativeness
                ),
                Stay,
            )
        if would_stay:
            return decision.choose(seat)
    scores = _live_scores(view)
    opponents = (target for target in decision.targets if target != seat)
    return decision.choose(max(opponents, key=scores.__getitem__))


def second_chance_target(view: GameView, decision: ChooseTarget) -> Move:
    """Give a spare Second Chance to the eligible player with the lowest live score."""
    scores = _live_scores(view)
    return decision.choose(min(decision.targets, key=scores.__getitem__))


def best_flip_three_target(view: GameView, decision: ChooseTarget) -> Move:
    """Maximize the bot's expected live score minus the best opponent's expected score."""
    if len(decision.targets) == 1:
        return decision.moves[0]

    round_number = view.round_number

    def evaluate(after: GameView) -> tuple[float, ...]:
        result = after.last_round
        if result is not None and result.round_number == round_number:
            return result.totals
        return _live_scores(after)

    def margin(target: int) -> float:
        scores = flip_three_outcomes(view, decision, target, evaluate)
        return _lead(scores, decision.player)

    return decision.choose(max(decision.targets, key=margin))


def flip_three_outcomes(
    view: GameView,
    decision: ChooseTarget,
    target: int,
    evaluate: _FlipEvaluation,
    give_second_chance: _SecondChancePolicy = second_chance_target,
    *,
    samples: int = _FLIP_SAMPLES,
) -> tuple[float, ...]:
    """Average leaf evaluations for one target, restoring the view afterward."""
    with view.trial():
        round_number = view.round_number
        view.apply(decision.choose(target))
        outcome = None
        if not _exceeds_exact_flip_budget(view, target):
            with view.trial():
                outcome = _exact_flip_scores(
                    view,
                    target,
                    round_number,
                    3,
                    iter(range(_FLIP_EXACT_DRAW_BUDGET)),
                    evaluate,
                    give_second_chance,
                )
        if outcome is None:
            outcome = _sampled_flip_scores(
                view,
                target,
                round_number,
                evaluate,
                give_second_chance,
                samples=samples,
            )
        return outcome


def _exceeds_exact_flip_budget(view: GameView, target: int) -> bool:
    """Return True only when 3-draw exact enumeration is guaranteed to exceed budget."""
    state = view.state
    if state.draw_count < 3:
        return False
    player = state.players[target]
    if not player.is_active:
        return False
    cards = player.cards
    number_count = sum(card.is_number for card in cards)
    if number_count >= 6:
        return False

    draw_pile = state.draw_pile
    distinct = 0
    bust_types = 0
    has_shield = any(card.kind is CardType.SECOND_CHANCE for card in cards)
    held_values = () if has_shield else {card.value for card in cards if card.is_number}
    for card, count in draw_pile.items():
        if not count:
            continue
        distinct += 1
        if (
            not has_shield
            and card.is_number
            and card.kind is not CardType.UNLUCKY_SEVEN
            and card.value in held_values
        ):
            bust_types += 1

    safe_1 = distinct - bust_types
    min_draws = distinct + safe_1 * max(0, distinct - 1)
    if number_count < 5:
        min_draws += safe_1 * max(0, safe_1 - 2) * max(0, distinct - 2)
    return min_draws > _FLIP_EXACT_DRAW_BUDGET


def _flip_outcome(
    view: GameView,
    target: int,
    round_number: int,
    remaining: int,
    evaluate: _FlipEvaluation,
    give_second_chance: _SecondChancePolicy,
) -> tuple[float, ...] | None:
    """Evaluate the end of the flip, or return None if another draw is due."""
    if isinstance(view.decision, FlipSevenBonus):
        view.apply(TakeBonus())
    result = view.last_round
    if (result is not None and result.round_number == round_number) or not view.players[
        target
    ].is_active:
        return evaluate(view)

    # A duplicate Second Chance interrupts the flip immediately (including on
    # the third draw before FinishFlip runs); other target choices are deferred.
    pending = view.decision
    if (
        isinstance(pending, ChooseTarget)
        and pending.card.kind is CardType.SECOND_CHANCE
    ):
        view.apply(give_second_chance(view, pending))
        if isinstance(view.decision, FlipSevenBonus):
            view.apply(TakeBonus())
    if not remaining or view.card_for != target:
        return evaluate(view)
    return None


def _exact_flip_scores(
    view: GameView,
    target: int,
    round_number: int,
    remaining: int,
    budget: Iterator[int],
    evaluate: _FlipEvaluation,
    give_second_chance: _SecondChancePolicy,
) -> tuple[float, ...] | None:
    """Enumerate weighted draw branches, or return None when the draw budget runs out."""
    outcome = _flip_outcome(
        view, target, round_number, remaining, evaluate, give_second_chance
    )
    if outcome is not None:
        return outcome
    totals: list[float] = []
    copies = 0
    for card, count in view.next_cards():
        if next(budget, None) is None:
            return None
        with view.trial():
            view.deal(card)
            scores = _exact_flip_scores(
                view,
                target,
                round_number,
                remaining - 1,
                budget,
                evaluate,
                give_second_chance,
            )
        if scores is None:
            return None
        if not copies:
            totals = [0.0] * len(scores)
        for index, score in enumerate(scores):
            totals[index] += count * score
        copies += count
    if not copies:
        raise ValueError('no cards are available to draw during Flip Three')
    return tuple(total / copies for total in totals)


def _sampled_flip_scores(
    view: GameView,
    target: int,
    round_number: int,
    evaluate: _FlipEvaluation,
    give_second_chance: _SecondChancePolicy,
    *,
    samples: int = _FLIP_SAMPLES,
) -> tuple[float, ...]:
    # Use the same random streams for every target, even if some flips stop early.
    random_states = Random(0)
    totals: list[float] = []
    for sample in range(samples):
        rng = Random(random_states.getrandbits(64))
        with view.trial():
            remaining = 3
            outcome = _flip_outcome(
                view, target, round_number, remaining, evaluate, give_second_chance
            )
            while outcome is None:
                view.draw(rng)
                remaining -= 1
                outcome = _flip_outcome(
                    view, target, round_number, remaining, evaluate, give_second_chance
                )
        if sample == 0:
            totals = [0.0] * len(outcome)
        for index, score in enumerate(outcome):
            totals[index] += score
    return tuple(total / samples for total in totals)


def _live_scores(view: GameView) -> tuple[float, ...]:
    return tuple(
        player.total_score + view.score(player.seat) for player in view.players
    )


def _lead(scores: Sequence[float], seat: int) -> float:
    opponents = (score for i, score in enumerate(scores) if i != seat)
    return scores[seat] - max(opponents, default=scores[seat])


def own_decision(view: GameView) -> Decision:
    decision = view.decision
    if decision is None or decision.player != view.seat:
        raise ValueError('the view has no legal moves for its seat')
    return decision


def _legal_moves(view: GameView) -> tuple[Move, ...]:
    return own_decision(view).moves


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
