"""A bot that scores one-step lookahead with a learned win-probability model."""

from collections.abc import Sequence
from math import exp, isfinite, isnan, sumprod, tanh
from typing import assert_never

from flip_seven_bots.game import (
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    Bot,
    Card,
    CardType,
    ChooseCard,
    ChooseTarget,
    FlipSevenBonus,
    GameView,
    HitOrStay,
    Move,
    TakeBonus,
)

from .policies import first_legal, flip_three_outcomes, own_decision, prefer_opponent

NUM_FEATURES = 15
"""Number of features in a state, and weights per table size."""

FEATURE_NAMES = (
    'bias',
    'lead_margin',
    'field_margin',
    'endgame_lead',
    'over_target_status',
    'my_raw_continuation',
    'my_second_chance',
    'my_cards_4_or_5',
    'my_cards_6',
    'my_multiply_upside',
    'my_unbanked_exposure',
    'deck_safe_ev',
    'opp_active_continuation',
    'opp_second_chance',
    'opp_flip7_threat',
)
"""Feature names in vector order, which is also each weight vector's order."""

_MARGIN_LIMIT = 1.5
_RACE_SCALE = 30.0
_MAX_CARD_VALUE = 12.0
_SECOND_CHANCE = Card(CardType.SECOND_CHANCE)
_IMMEDIATE_TARGET_CARDS = frozenset((CardType.FREEZE, CardType.SECOND_CHANCE))


class ReinforcementBot(Bot):
    """Pick the move whose resulting state has the best learned win probability.

    Each table size has its own ``NUM_FEATURES`` weights for a logistic model of
    the chance of winning from a state. Hit-or-stay and Freeze, Flip Three, and
    Second Chance targets are decided by trying each option with exact
    one-step rules lookahead and valuing the results. Other decisions use the
    same fallbacks as ``DecisionBot``.
    """

    def __init__(
        self,
        *,
        weights_2: tuple[float, ...],
        weights_3: tuple[float, ...],
        weights_4: tuple[float, ...],
        weights_5: tuple[float, ...],
        weights_6: tuple[float, ...],
        weights_7: tuple[float, ...],
        weights_8: tuple[float, ...],
        weights_9: tuple[float, ...],
        weights_10: tuple[float, ...],
        random_state: int | None = None,
    ) -> None:
        raw_by_size = (
            weights_2,
            weights_3,
            weights_4,
            weights_5,
            weights_6,
            weights_7,
            weights_8,
            weights_9,
            weights_10,
        )
        validated: list[tuple[float, ...]] = []
        for player_count, weights in enumerate(raw_by_size, start=MIN_PLAYERS_PER_GAME):
            if (
                not isinstance(weights, Sequence)
                or isinstance(weights, str | bytes)
                or len(weights) != NUM_FEATURES
            ):
                raise ValueError(
                    f'weights_{player_count} must have {NUM_FEATURES} finite floats'
                )
            if not all(
                isinstance(weight, int | float)
                and not isinstance(weight, bool)
                and isfinite(weight)
                for weight in weights
            ):
                raise ValueError(f'weights_{player_count} must be finite floats')
            validated.append(tuple(float(weight) for weight in weights))

        by_size = tuple(validated)
        self.weights_2 = by_size[0]
        self.weights_3 = by_size[1]
        self.weights_4 = by_size[2]
        self.weights_5 = by_size[3]
        self.weights_6 = by_size[4]
        self.weights_7 = by_size[5]
        self.weights_8 = by_size[6]
        self.weights_9 = by_size[7]
        self.weights_10 = by_size[8]
        self._by_size = by_size

    @classmethod
    def from_weights(cls, by_size: Sequence[Sequence[float]]) -> ReinforcementBot:
        """Build a bot from one weight vector per table size, from 2 players up."""
        count = MAX_PLAYERS_PER_GAME - MIN_PLAYERS_PER_GAME + 1
        if len(by_size) != count:
            raise ValueError(f'expected weights for {count} table sizes')
        vectors = [tuple(float(x) for x in weights) for weights in by_size]
        return cls(
            weights_2=vectors[0],
            weights_3=vectors[1],
            weights_4=vectors[2],
            weights_5=vectors[3],
            weights_6=vectors[4],
            weights_7=vectors[5],
            weights_8=vectors[6],
            weights_9=vectors[7],
            weights_10=vectors[8],
        )

    @classmethod
    def zero(cls) -> ReinforcementBot:
        """An untrained bot whose model gives every unfinished state a value of 0.5."""
        zeros = (0.0,) * NUM_FEATURES
        return cls.from_weights(
            [zeros] * (MAX_PLAYERS_PER_GAME - MIN_PLAYERS_PER_GAME + 1)
        )

    def weights_for(self, player_count: int) -> tuple[float, ...]:
        """The weights used at a table of ``player_count`` players."""
        if not MIN_PLAYERS_PER_GAME <= player_count <= MAX_PLAYERS_PER_GAME:
            raise ValueError(
                f'no weights for {player_count} players; tables seat '
                f'{MIN_PLAYERS_PER_GAME} to {MAX_PLAYERS_PER_GAME}'
            )
        return self._by_size[player_count - MIN_PLAYERS_PER_GAME]

    def choose(self, view: GameView) -> Move:
        """Value each legal option with lookahead, or fall back for variant cards."""
        decision = own_decision(view)
        weights = self.weights_for(len(view.players))
        match decision:
            case HitOrStay():
                return choose_hit_or_stay(view, decision, weights)
            case ChooseTarget():
                return choose_target(view, decision, weights)
            case ChooseCard() | FlipSevenBonus():
                return first_legal(view)
            case _:
                assert_never(decision)


# State evaluation.


def sigmoid(z: float) -> float:
    """The logistic function, stable for large ``abs(z)``."""
    if z >= 0:
        return 1.0 / (1.0 + exp(-z))
    e = exp(z)
    return e / (1.0 + e)


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def extract_features(view: GameView, seat: int) -> tuple[float, ...]:
    """Describe the game for ``seat`` as ``NUM_FEATURES`` finite numbers.

    See ``FEATURE_NAMES`` for the order. The features are dimensionless and
    bounded, and measure score standing, how safely each player can keep
    drawing, and how rich the remaining cards are. Between rounds, when every
    hand is empty, the in-round features are zero.
    """
    players = view.players
    me = players[seat]
    scale = max(1, view.rules.target_score)
    rounds = [view.score(player.seat) for player in players]
    live = [player.total_score + score for player, score in zip(players, rounds)]
    opponents = [p for p in range(len(players)) if p != seat]
    best = max(live[p] for p in opponents)
    mean = sum(live[p] for p in opponents) / len(opponents)
    mine = live[seat]
    top = max(mine, best)

    if top < scale:
        over_target = 0.0
    elif mine > best:
        over_target = 1.0
    elif mine == best:
        over_target = 0.25
    else:
        over_target = -1.0

    standing = (
        1.0,
        _clip((mine - best) / scale, -_MARGIN_LIMIT, _MARGIN_LIMIT),
        _clip((mine - mean) / scale, -_MARGIN_LIMIT, _MARGIN_LIMIT),
        sigmoid((top - 0.85 * scale) / (0.10 * scale)) * tanh((mine - best) / 15),
        over_target,
    )
    if not any(player.cards or player.unresolved for player in players):
        return standing + (0.0,) * (NUM_FEATURES - len(standing))

    drawable = view.next_cards()
    copies = sum(count for _, count in drawable)
    counts = dict(drawable)
    printed_value = 0
    for card, count in drawable:
        if card.is_number or card.kind is CardType.ADD:
            printed_value += max(0, card.value) * count
    richness = (
        _clip(printed_value / (_MAX_CARD_VALUE * copies), 0.0, 1.0) if copies else 0.0
    )

    hands: list[tuple[float, float, int, bool]] = []
    for player in players:
        if not player.is_active:
            hands.append((0.0, 0.0, 0, False))
            continue
        numbers = [card for card in player.cards if card.is_number]
        duplicates = sum(counts.get(card, 0) for card in set(numbers))
        raw = (copies - duplicates) / copies if copies else 0.0
        shield = float(_SECOND_CHANCE in player.cards)
        multiplying = any(card.kind is CardType.MULTIPLY for card in player.cards)
        hands.append((raw, shield, len(numbers), multiplying))

    my_raw, my_shield, my_numbers, my_multiplying = hands[seat]
    my_survival = max(my_raw, my_shield)
    exposure = (
        _clip(rounds[seat] / scale, 0.0, 1.0)
        if me.is_active and any(players[p].is_active for p in opponents)
        else 0.0
    )

    relevance = [
        sigmoid((live[p] - top + _RACE_SCALE) / _RACE_SCALE) for p in opponents
    ]
    total_relevance = sum(relevance)
    if not total_relevance:
        # When all logistic weights underflow, normalize exponential tails
        # relative to the leading opponent instead of dividing by zero.
        relevance = [exp((live[p] - best) / _RACE_SCALE) for p in opponents]
        total_relevance = sum(relevance)

    continuation: list[float] = []
    shields: list[float] = []
    threat = 0.0
    for p, weight in zip(opponents, relevance):
        opp_raw, opp_shield, count, opp_multiplying = hands[p]
        continuation.append((2.0 if opp_multiplying else 1.0) * opp_raw * opp_raw)
        shields.append(opp_shield)
        if count >= 5:
            threat = max(
                threat,
                weight * ((min(count, 6) - 4) / 2) * max(opp_raw, opp_shield),
            )

    build_up = {4: 0.5, 5: 1.0}.get(my_numbers, 0.0)
    return standing + (
        my_raw * my_raw,
        my_shield,
        my_survival * build_up if me.is_active else 0.0,
        my_survival if me.is_active and my_numbers == 6 else 0.0,
        my_survival if me.is_active and my_multiplying else 0.0,
        exposure,
        my_survival * richness if me.is_active else 0.0,
        sumprod(relevance, continuation) / total_relevance,
        sumprod(relevance, shields) / total_relevance,
        threat,
    )


def evaluate_state(view: GameView, seat: int, weights: Sequence[float]) -> float:
    """``seat``'s estimated chance of winning, counting a shared win as ``1/k``.

    A finished game is scored exactly; otherwise the model decides.
    """
    if view.is_finished:
        winners = view.winners
        return 1.0 / len(winners) if seat in winners else 0.0
    features = extract_features(view, seat)
    logit = sumprod(weights, features)
    if isnan(logit):
        scale = max(map(abs, weights))
        logit = sumprod((weight / scale for weight in weights), features) * scale
    return sigmoid(logit)


# Lookahead.


def hit_or_stay_values(
    view: GameView, decision: HitOrStay, weights: Sequence[float]
) -> tuple[float, ...]:
    """The value of each of ``decision.moves``, in order.

    Staying is valued where it leaves the game. Hitting averages over every
    card that could be drawn next, weighted by copies. Drawing a Freeze or
    spare Second Chance counts the best target, and a Brutal Flip 7 takes the
    bonus.
    """
    cards = view.next_cards()
    if not cards:
        raise ValueError('no cards are available to draw')
    seat = decision.player
    copies = sum(count for _, count in cards)
    total = 0.0
    for card, count in cards:
        with view.trial():
            view.apply(decision.hit())
            view.deal(card)
            total += count * _settled_value(view, seat, weights)
    hit = total / copies
    if not decision.can_stay:
        return (hit,)
    with view.trial():
        view.apply(decision.stay())
        stay = evaluate_state(view, seat, weights)
    return hit, stay


def _settled_value(view: GameView, seat: int, weights: Sequence[float]) -> float:
    """Value a state just after ``seat`` drew, resolving immediate self-decisions."""
    pending = view.decision
    if isinstance(pending, FlipSevenBonus) and pending.player == seat:
        view.apply(TakeBonus())
        pending = view.decision
    if (
        isinstance(pending, ChooseTarget)
        and pending.player == seat
        and pending.card.kind in _IMMEDIATE_TARGET_CARDS
    ):
        return max(
            _target_value(view, pending, t, seat, weights) for t in pending.targets
        )
    return evaluate_state(view, seat, weights)


def _target_value(
    view: GameView,
    decision: ChooseTarget,
    target: int,
    seat: int,
    weights: Sequence[float],
) -> float:
    with view.trial():
        view.apply(decision.choose(target))
        return evaluate_state(view, seat, weights)


def target_values(
    view: GameView, decision: ChooseTarget, weights: Sequence[float]
) -> tuple[float, ...] | None:
    """The value of each of ``decision.moves``, in order, or ``None`` if unsupported.

    Supported are Freeze, Flip Three, and Second Chance. A Flip Three is played
    out exactly when the branches fit a budget, and otherwise sampled.
    """
    seat = decision.player
    match decision.card.kind:
        case CardType.FREEZE | CardType.SECOND_CHANCE:
            return tuple(
                _target_value(view, decision, target, seat, weights)
                for target in decision.targets
            )
        case CardType.FLIP_THREE:

            def evaluate(after: GameView) -> tuple[float, ...]:
                return (evaluate_state(after, seat, weights),)

            def give_second_chance(after: GameView, pending: ChooseTarget) -> Move:
                if len(pending.targets) == 1:
                    return pending.moves[0]
                best = max(
                    pending.targets,
                    key=lambda t: _target_value(after, pending, t, seat, weights),
                )
                return pending.choose(best)

            return tuple(
                flip_three_outcomes(
                    view, decision, target, evaluate, give_second_chance
                )[0]
                for target in decision.targets
            )
        case _:
            return None


def action_values(
    view: GameView, decision: HitOrStay | ChooseTarget, weights: Sequence[float]
) -> tuple[float, ...] | None:
    """Values for each of ``decision.moves`` when the model decides it, else ``None``."""
    if isinstance(decision, HitOrStay):
        return hit_or_stay_values(view, decision, weights)
    return target_values(view, decision, weights)


def choose_hit_or_stay(
    view: GameView, decision: HitOrStay, weights: Sequence[float]
) -> Move:
    """Hit only if its value strictly beats staying; hit when staying is illegal."""
    if not decision.can_stay:
        return decision.hit()
    hit, stay = hit_or_stay_values(view, decision, weights)
    return decision.hit() if hit > stay else decision.stay()


def choose_target(
    view: GameView, decision: ChooseTarget, weights: Sequence[float]
) -> Move:
    """Pick the best-valued target, the first of any tie, or fall back by card."""
    if len(decision.targets) == 1:
        return decision.moves[0]
    values = target_values(view, decision, weights)
    if values is None:
        return prefer_opponent(decision)
    return decision.moves[values.index(max(values))]
