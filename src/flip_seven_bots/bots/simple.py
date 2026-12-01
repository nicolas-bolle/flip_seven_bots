"""Simple baseline bots for experiments."""

from dataclasses import InitVar, dataclass, field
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


@dataclass(eq=False)
class RandomBot(Bot):
    """Choose uniformly among legal moves, using an independent random seed."""

    seed: InitVar[int | None] = None
    _random: Random = field(init=False, repr=False)

    def __post_init__(self, seed: int | None) -> None:
        self._random = Random(seed)

    def choose(self, view: GameView) -> Move:
        """Choose a legal move at random; reject views without choices."""
        return random_legal(view, self._random)


@dataclass(eq=False)
class ThresholdBot(Bot):
    """Stay at the threshold round score and otherwise hit when possible.

    For target choices, prefer another player if available. For card choices
    and the Flip 7 bonus, choose the first legal move.
    """

    threshold: int
    seed: InitVar[int | None] = None

    def __post_init__(self, seed: int | None) -> None:
        if self.threshold < 0:
            raise ValueError('threshold must not be negative')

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


@dataclass(eq=False)
class ExpectedValueBot(Bot):
    """Hit or stay to maximize the expected round score one card ahead.

    Hitting is compared with staying by averaging the outcome of the next card
    over the cards that could be drawn. Target choices prefer another player,
    and card and bonus choices take the first legal move.
    """

    seed: InitVar[int | None] = None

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


def _own_decision(view: GameView) -> Decision:
    decision = view.decision
    if decision is None or decision.player != view.seat:
        raise ValueError('the view has no legal moves for its seat')
    return decision
