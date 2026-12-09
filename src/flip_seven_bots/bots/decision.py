"""A rules-first bot with two standings-based risk adjustments."""

from math import isfinite
from typing import assert_never

from flip_seven_bots.game import (
    Bot,
    CardType,
    ChooseCard,
    ChooseTarget,
    FlipSevenBonus,
    GameView,
    HitOrStay,
    Move,
)

from .policies import (
    best_flip_three_target,
    choose_risk_adjusted_hit,
    first_legal,
    freeze_target,
    own_decision,
    prefer_opponent,
    second_chance_target,
)


class DecisionBot(Bot):
    """Use expected scores and standings to make deterministic decisions."""

    def __init__(
        self,
        *,
        losing_aggression: float = 0.0,
        winning_conservativeness: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        for name, value in (
            ('losing_aggression', losing_aggression),
            ('winning_conservativeness', winning_conservativeness),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        self.losing_aggression = losing_aggression
        self.winning_conservativeness = winning_conservativeness

    def choose(self, view: GameView) -> Move:
        """Apply base-game policies or the usual fallbacks for variant decisions."""
        decision = own_decision(view)
        match decision:
            case HitOrStay():
                return choose_risk_adjusted_hit(
                    view,
                    decision,
                    self.losing_aggression,
                    self.winning_conservativeness,
                )
            case ChooseTarget():
                match decision.card.kind:
                    case CardType.FREEZE:
                        return freeze_target(
                            view,
                            decision,
                            self.losing_aggression,
                            self.winning_conservativeness,
                        )
                    case CardType.FLIP_THREE:
                        return best_flip_three_target(view, decision)
                    case CardType.SECOND_CHANCE:
                        return second_chance_target(view, decision)
                    case _:
                        return prefer_opponent(decision)
            case ChooseCard() | FlipSevenBonus():
                return first_legal(view)
            case _:
                assert_never(decision)
