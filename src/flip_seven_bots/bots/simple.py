"""Simple baseline bots for experiments."""

from random import Random
from typing import assert_never

from flip_seven_bots.game import (
    Bot,
    ChooseCard,
    ChooseTarget,
    Decision,
    FlipSevenBonus,
    GameView,
    HitOrStay,
    Move,
)

from .policies import (
    first_legal,
    maximize_expected_score,
    prefer_opponent,
    random_legal,
    stay_at_threshold,
)


class RandomBot(Bot):
    """Choose uniformly among legal moves, using its own random state."""

    def __init__(self, *, random_state: int | None = None) -> None:
        self._random = Random(random_state)

    def choose(self, view: GameView) -> Move:
        """Choose a legal move at random; reject views without choices."""
        return random_legal(view, self._random)


class ThresholdBot(Bot):
    """Stay at the threshold round score and otherwise hit when possible.

    For target choices, prefer another player if available. For card choices
    and the Flip 7 bonus, choose the first legal move.
    """

    def __init__(self, *, threshold: int, random_state: int | None = None) -> None:
        if threshold < 0:
            raise ValueError('threshold must not be negative')
        self.threshold = threshold

    def choose(self, view: GameView) -> Move:
        """Apply the threshold or choose a legal move for a card effect."""
        decision = _own_decision(view)
        match decision:
            case HitOrStay():
                return stay_at_threshold(view, decision, self.threshold)
            case ChooseTarget():
                return prefer_opponent(decision)
            case ChooseCard() | FlipSevenBonus():
                return first_legal(view)
            case _:
                assert_never(decision)


class ExpectedValueBot(Bot):
    """Hit or stay to maximize the expected round score one card ahead.

    Hitting is compared with staying by averaging the outcome of the next card
    over the cards that could be drawn. Target choices prefer another player,
    and card and bonus choices take the first legal move.
    """

    def __init__(self, *, random_state: int | None = None) -> None:
        pass

    def choose(self, view: GameView) -> Move:
        """Compare expected scores for hit/stay; use simple rules for card effects."""
        decision = _own_decision(view)
        match decision:
            case HitOrStay():
                return maximize_expected_score(view, decision)
            case ChooseTarget():
                return prefer_opponent(decision)
            case ChooseCard() | FlipSevenBonus():
                return first_legal(view)
            case _:
                assert_never(decision)


class EVWithBonus(Bot):
    """Like ``ExpectedValueBot``, but values holding more number cards.

    ``value_n`` is added to each outcome of a hit that leaves the bot, not
    busted, holding ``n`` number cards (more than before the hit). The bonus
    only steers the hit-or-stay choice; it is not part of the score.
    """

    def __init__(
        self,
        *,
        value_1: float,
        value_2: float,
        value_3: float,
        value_4: float,
        value_5: float,
        value_6: float,
        random_state: int | None = None,
    ) -> None:
        self.value_1 = value_1
        self.value_2 = value_2
        self.value_3 = value_3
        self.value_4 = value_4
        self.value_5 = value_5
        self.value_6 = value_6

    def choose(self, view: GameView) -> Move:
        """Compare bonus-adjusted expected scores for hit/stay; use simple rules otherwise."""
        decision = _own_decision(view)
        match decision:
            case HitOrStay():
                bonuses = (
                    self.value_1,
                    self.value_2,
                    self.value_3,
                    self.value_4,
                    self.value_5,
                    self.value_6,
                )
                return maximize_expected_score(view, decision, bonuses)
            case ChooseTarget():
                return prefer_opponent(decision)
            case ChooseCard() | FlipSevenBonus():
                return first_legal(view)
            case _:
                assert_never(decision)


def _own_decision(view: GameView) -> Decision:
    decision = view.decision
    if decision is None or decision.player != view.seat:
        raise ValueError('the view has no legal moves for its seat')
    return decision
