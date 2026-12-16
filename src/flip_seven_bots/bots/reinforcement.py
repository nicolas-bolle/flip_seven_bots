"""A bot that scores one-step lookahead with a learned win-probability model."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, isfinite, isnan, sumprod, tanh
from random import Random
from typing import assert_never

from flip_seven_bots.game import (
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    Bot,
    Card,
    CardType,
    ChooseCard,
    ChooseTarget,
    Deck,
    FlipSevenBonus,
    GameView,
    HitOrStay,
    Move,
    Rules,
    TakeBonus,
)
from flip_seven_bots.game.state import DrawCard, GameState

from .base import BotFactory
from .policies import (
    _FLIP_SAMPLES,
    first_legal,
    flip_three_outcomes,
    own_decision,
    prefer_opponent,
)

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
_EXPLORE_FLIP_SAMPLES = 16
_MAX_TRAINING_DECISIONS = 100_000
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


def _drawable_counts(state: GameState) -> tuple[dict[Card, int], int]:
    """Return active drawable card counts and total copies without extra copying."""
    if state.draw_count:
        return state.draw_pile, state.draw_count
    if not state.discard:
        return {}, 0
    counts: dict[Card, int] = {}
    for card in state.discard:
        counts[card] = counts.get(card, 0) + 1
    return counts, len(state.discard)


def _standing_features(
    live: Sequence[int], total_live: int, seat: int, count: int, scale: int
) -> tuple[float, float, float, float, float]:
    mine = live[seat]
    best = max(live[p] for p in range(count) if p != seat)
    mean = (total_live - mine) / (count - 1)
    top = max(mine, best)
    margin = mine - best
    if top < scale:
        over_target = 0.0
    elif margin > 0:
        over_target = 1.0
    elif margin == 0:
        over_target = 0.25
    else:
        over_target = -1.0
    return (
        1.0,
        _clip(margin / scale, -_MARGIN_LIMIT, _MARGIN_LIMIT),
        _clip((mine - mean) / scale, -_MARGIN_LIMIT, _MARGIN_LIMIT),
        sigmoid((top - 0.85 * scale) / (0.10 * scale)) * tanh(margin / 15),
        over_target,
    )


def extract_features(view: GameView, seat: int) -> tuple[float, ...]:
    """Describe the game for ``seat`` as ``NUM_FEATURES`` finite numbers.

    See ``FEATURE_NAMES`` for the order. The features are dimensionless and
    bounded, and measure score standing, how safely each player can keep
    drawing, and how rich the remaining cards are. Between rounds, when every
    hand is empty, the in-round features are zero.
    """
    return extract_features_for_seats(view.state, view.rules, (seat,))[0]


def extract_features_for_seats(
    state: GameState, rules: Rules, seats: Sequence[int]
) -> list[tuple[float, ...]]:
    """Compute ``extract_features`` for ``seats``, sharing table-wide state work."""
    if not seats:
        return []
    players = state.players
    count = len(players)
    scale = max(1, rules.target_score)
    if not any(player.cards or player.unresolved for player in players):
        live = [player.total_score for player in players]
        total_live = sum(live)
        zeros = (0.0,) * (NUM_FEATURES - 5)
        return [
            _standing_features(live, total_live, seat, count, scale) + zeros
            for seat in seats
        ]

    counts, copies = _drawable_counts(state)
    printed_value = 0
    for card, card_count in counts.items():
        if card_count and (card.is_number or card.kind is CardType.ADD):
            printed_value += max(0, card.value) * card_count
    richness = (
        _clip(printed_value / (_MAX_CARD_VALUE * copies), 0.0, 1.0) if copies else 0.0
    )

    is_base_rules = type(rules) is Rules
    rounds: list[int] = []
    live = []
    hands: list[tuple[float, float, int, bool, float, float]] = []
    active_count = 0

    for player in players:
        cards = player.cards
        if is_base_rules:
            if player.is_busted or not cards:
                round_score = 0
            else:
                number_total = 0
                multiplier = 1
                modifiers = 0
                for card in cards:
                    kind = card.kind
                    if kind is CardType.NUMBER:
                        number_total += card.value
                    elif kind is CardType.ADD:
                        modifiers += card.value
                    elif kind is CardType.MULTIPLY:
                        multiplier = 2
                round_score = number_total * multiplier + modifiers
        else:
            round_score = rules.score_cards(player)

        rounds.append(round_score)
        live.append(player.total_score + round_score)

        if not player.is_active:
            hands.append((0.0, 0.0, 0, False, 0.0, 0.0))
            continue

        active_count += 1
        shield = 0.0
        multiplying = False
        number_count = 0
        duplicates = 0
        if is_base_rules:
            seen_values = 0
            for card in cards:
                kind = card.kind
                if kind is CardType.NUMBER:
                    number_count += 1
                    bit = 1 << card.value
                    if not (seen_values & bit):
                        seen_values |= bit
                        duplicates += counts.get(card, 0)
                elif kind is CardType.SECOND_CHANCE:
                    shield = 1.0
                elif kind is CardType.MULTIPLY:
                    multiplying = True
        else:
            seen_cards: set[Card] = set()
            for card in cards:
                if card.is_number:
                    number_count += 1
                    if card not in seen_cards:
                        seen_cards.add(card)
                        duplicates += counts.get(card, 0)
                elif card.kind is CardType.SECOND_CHANCE:
                    shield = 1.0
                elif card.kind is CardType.MULTIPLY:
                    multiplying = True

        raw = (copies - duplicates) / copies if copies else 0.0
        survival = 1.0 if shield else raw
        opp_cont = (2.0 if multiplying else 1.0) * raw * raw
        hands.append((raw, shield, number_count, multiplying, survival, opp_cont))

    total_live = sum(live)
    results: list[tuple[float, ...]] = []
    for seat in seats:
        standing = _standing_features(live, total_live, seat, count, scale)
        me_active = players[seat].is_active
        my_raw, my_shield, my_numbers, my_multiplying, my_survival, _ = hands[seat]
        other_active = (active_count - (1 if me_active else 0)) > 0
        exposure = (
            _clip(rounds[seat] / scale, 0.0, 1.0) if me_active and other_active else 0.0
        )

        best = max(live[p] for p in range(count) if p != seat)
        top = max(live[seat], best)
        total_relevance = 0.0
        weighted_cont = 0.0
        weighted_shields = 0.0
        threat = 0.0
        for p in range(count):
            if p == seat:
                continue
            weight = sigmoid((live[p] - top + _RACE_SCALE) / _RACE_SCALE)
            total_relevance += weight
            _, opp_shield, opp_numbers, _, opp_survival, opp_cont = hands[p]
            weighted_cont += weight * opp_cont
            weighted_shields += weight * opp_shield
            if opp_numbers >= 5:
                cand = weight * ((min(opp_numbers, 6) - 4) / 2) * opp_survival
                threat = max(threat, cand)

        if not total_relevance:
            # When all logistic weights underflow, normalize exponential tails
            # relative to the leading opponent instead of dividing by zero.
            weighted_cont = 0.0
            weighted_shields = 0.0
            threat = 0.0
            for p in range(count):
                if p == seat:
                    continue
                weight = exp((live[p] - best) / _RACE_SCALE)
                total_relevance += weight
                _, opp_shield, opp_numbers, _, opp_survival, opp_cont = hands[p]
                weighted_cont += weight * opp_cont
                weighted_shields += weight * opp_shield
                if opp_numbers >= 5:
                    cand = weight * ((min(opp_numbers, 6) - 4) / 2) * opp_survival
                    threat = max(threat, cand)

        build_up = 0.5 if my_numbers == 4 else 1.0 if my_numbers == 5 else 0.0
        results.append(
            standing
            + (
                my_raw * my_raw,
                my_shield,
                my_survival * build_up if me_active else 0.0,
                my_survival if me_active and my_numbers == 6 else 0.0,
                my_survival if me_active and my_multiplying else 0.0,
                exposure,
                my_survival * richness if me_active else 0.0,
                weighted_cont / total_relevance,
                weighted_shields / total_relevance,
                threat,
            )
        )
    return results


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
    with view.trial():
        view.apply(decision.hit())
        for card, count in cards:
            with view.trial():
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
    view: GameView,
    decision: ChooseTarget,
    weights: Sequence[float],
    *,
    flip_samples: int = _FLIP_SAMPLES,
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
                    view,
                    decision,
                    target,
                    evaluate,
                    give_second_chance,
                    samples=flip_samples,
                )[0]
                for target in decision.targets
            )
        case _:
            return None


def action_values(
    view: GameView,
    decision: HitOrStay | ChooseTarget,
    weights: Sequence[float],
    *,
    flip_samples: int = _FLIP_SAMPLES,
) -> tuple[float, ...] | None:
    """Values for each of ``decision.moves`` when the model decides it, else ``None``."""
    if isinstance(decision, HitOrStay):
        return hit_or_stay_values(view, decision, weights)
    return target_values(view, decision, weights, flip_samples=flip_samples)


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


# Self-play and league rollout helpers (kept torch-free for worker processes).


@dataclass(frozen=True, slots=True)
class Episode:
    """One training game: its table size, winners, and each learner's states."""

    table_size: int
    winners: tuple[int, ...]
    states: dict[int, list[tuple[float, ...]]]
    """Features of every state a learner seat could be asked to value, in order."""


@dataclass(frozen=True, slots=True)
class GameTask:
    """Picklable specification of one training rollout game."""

    factories: tuple[BotFactory, ...]
    bot_random_states: tuple[int, ...]
    learners: tuple[int, ...]
    tau: float
    game_random_state: int
    flip_samples: int = _EXPLORE_FLIP_SAMPLES
    rules: Rules | None = None


def explore(
    view: GameView,
    bot: ReinforcementBot,
    tau: float,
    rng: Random,
    *,
    flip_samples: int = _EXPLORE_FLIP_SAMPLES,
) -> Move:
    """Sample a move with probability proportional to ``exp(value / tau)``."""
    decision = own_decision(view)
    if isinstance(decision, HitOrStay | ChooseTarget) and len(decision.moves) > 1:
        values = action_values(
            view,
            decision,
            bot.weights_for(len(view.players)),
            flip_samples=flip_samples,
        )
        if values is not None:
            best = max(values)
            odds = [exp((value - best) / tau) for value in values]
            return rng.choices(decision.moves, odds)[0]
    return bot.choose(view)


def play_training_game(
    bots: Sequence[Bot],
    learners: Sequence[int],
    *,
    tau: float,
    random_state: int,
    flip_samples: int = _EXPLORE_FLIP_SAMPLES,
    rules: Rules | None = None,
) -> Episode:
    """Play a game, exploring at ``learners`` seats, which must hold ``ReinforcementBot``.

    States are recorded for every learner after each change that leaves the
    game waiting at a decision, and after each change that ends a round
    before the next opening cards are dealt. Those are the states that
    one-step lookahead values. The finished game is not recorded; its value
    is known exactly.
    """
    rules = rules or Rules()
    rng = Random(random_state)
    count = len(bots)
    learner_seats = tuple(learners)
    deck = Deck(rules.build_deck(), Random(rng.getrandbits(64)))
    state = rules.new_state(
        count, dealer=rng.randrange(count), draw_pile=deck.remaining
    )
    views = [GameView(state, rules, seat) for seat in range(count)]
    for seat, bot in enumerate(bots):
        bot.on_game_start(seat, count, rules)
    states: dict[int, list[tuple[float, ...]]] = {seat: [] for seat in learner_seats}

    def record() -> None:
        for seat, features in zip(
            learner_seats, extract_features_for_seats(state, rules, learner_seats)
        ):
            states[seat].append(features)

    def step(given: Move | Card) -> None:
        round_number = state.round_number
        rules.step(state, given)
        if state.round_number != round_number and not state.is_finished:
            record()

    def deal() -> None:
        while isinstance(state.waiting, DrawCard):
            if not deck:
                deck.refill(state.discard)
            step(deck.draw())

    deal()
    record()
    for _ in range(_MAX_TRAINING_DECISIONS):
        if state.is_finished:
            break
        seat = state.current_player
        assert seat is not None
        view = views[seat]
        mark = state.mark()
        bot = bots[seat]
        if seat in states:
            assert isinstance(bot, ReinforcementBot)
            move = explore(view, bot, tau, rng, flip_samples=flip_samples)
        else:
            move = bot.choose(view)
        state.rollback(mark)
        step(move)
        deal()
        if not state.is_finished:
            record()
    else:
        raise RuntimeError(f'game exceeded {_MAX_TRAINING_DECISIONS} decisions')
    for seat, bot in enumerate(bots):
        bot.on_game_end(views[seat])
    return Episode(count, state.winners, states)


def play_game_task(task: GameTask) -> Episode:
    """Worker entrypoint for playing one training game from a ``GameTask``."""
    bots = [
        factory(random_state)
        for factory, random_state in zip(task.factories, task.bot_random_states)
    ]
    return play_training_game(
        bots,
        task.learners,
        tau=task.tau,
        random_state=task.game_random_state,
        flip_samples=task.flip_samples,
        rules=task.rules,
    )
