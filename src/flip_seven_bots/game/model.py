"""Public, immutable values shared by the rules, game, bots, and UI."""

from dataclasses import dataclass
from enum import Enum, auto


class CardType(Enum):
    """Kinds of cards in the base and With a Vengeance decks."""

    NUMBER = auto()
    ADD = auto()
    MULTIPLY = auto()
    FREEZE = auto()
    FLIP_THREE = auto()
    SECOND_CHANCE = auto()
    ZERO = auto()
    UNLUCKY_SEVEN = auto()
    LUCKY_THIRTEEN = auto()
    SUBTRACT = auto()
    DIVIDE = auto()
    JUST_ONE_MORE = auto()
    FLIP_FOUR = auto()
    SWAP = auto()
    STEAL = auto()
    DISCARD = auto()

    # Members are singletons, so identity hashing is valid and much faster than Enum's.
    __hash__ = object.__hash__


@dataclass(frozen=True, slots=True)
class Card:
    """An immutable card; equal cards are interchangeable."""

    kind: CardType
    """Kind of card."""

    value: int = 0
    """Printed number for number and modifier cards; generally zero for action cards."""

    @property
    def is_number(self) -> bool:
        """Whether this card counts as a number, including Vengeance special numbers."""
        return self.kind in _NUMBER_KINDS


_NUMBER_KINDS = frozenset(
    (
        CardType.NUMBER,
        CardType.ZERO,
        CardType.UNLUCKY_SEVEN,
        CardType.LUCKY_THIRTEEN,
    )
)


def card_order(card: Card) -> tuple[int, int]:
    """Sort key giving the fixed order used to list draw-pile contents."""
    return card.kind.value, card.value


class PlayerStatus(Enum):
    """A player's state within the current round."""

    ACTIVE = auto()
    STAYED = auto()
    BUSTED = auto()


@dataclass(frozen=True, slots=True)
class Hit:
    """Draw a card."""


@dataclass(frozen=True, slots=True)
class Stay:
    """End your turns for this round, keeping your hand."""


@dataclass(frozen=True, slots=True)
class Target:
    """Choose a seat: who receives a card, or who takes a Brutal Mode penalty."""

    seat: int


@dataclass(frozen=True, slots=True)
class PickCard:
    """Choose a card for a Vengeance Swap, Steal, or Discard.

    ``index`` indexes ``owner``'s hand in hand order, not the UI's sorted order.
    """

    owner: int
    index: int


@dataclass(frozen=True, slots=True)
class TakeBonus:
    """Brutal Mode: take the Flip 7 bonus instead of penalizing an opponent."""


Move = Hit | Stay | Target | PickCard | TakeBonus
"""A choice made by a seat; the rules decide whether it is legal."""


@dataclass(frozen=True, slots=True)
class HitOrStay:
    """The acting player's turn: draw a card or stay."""

    player: int
    """Seat that must decide."""

    can_stay: bool
    """Whether ``Stay`` is legal in addition to ``Hit``.

    Staying is unavailable with an empty hand, or while holding a Vengeance
    Zero.
    """

    @property
    def moves(self) -> tuple[Move, ...]:
        """Legal moves, in a stable order."""
        return (Hit(), Stay()) if self.can_stay else (Hit(),)

    def hit(self) -> Hit:
        return Hit()

    def stay(self) -> Stay:
        return Stay()


@dataclass(frozen=True, slots=True)
class ChooseTarget:
    """Choose the player who receives ``card``.

    Used for Freeze, Flip Three, giving away a duplicate Second Chance, and
    the targeted Vengeance cards.
    """

    player: int
    """Seat that must decide."""

    card: Card
    """Card being resolved."""

    targets: tuple[int, ...]
    """Eligible seats in seat order; may include ``player`` itself."""

    @property
    def moves(self) -> tuple[Move, ...]:
        """Legal moves, in the order of ``targets``."""
        return tuple(Target(target) for target in self.targets)

    def choose(self, target: int) -> Target:
        return Target(target)


@dataclass(frozen=True, slots=True)
class ChooseCard:
    """Choose a card in someone's hand for a Vengeance Swap, Steal, or Discard.

    A Swap takes two such decisions, one per card.
    """

    player: int
    """Seat that must decide."""

    card: Card
    """Card being resolved."""

    choices: tuple[tuple[int, int], ...]
    """Eligible ``(owner, index)`` pairs, indexing the owner's hand."""

    first: tuple[int, int] | None = None
    """In a Swap's second decision, the ``(owner, index)`` picked first; else ``None``."""

    @property
    def moves(self) -> tuple[Move, ...]:
        """Legal moves, in the order of ``choices``."""
        return tuple(PickCard(owner, index) for owner, index in self.choices)

    def choose(self, owner: int, index: int) -> PickCard:
        return PickCard(owner, index)


@dataclass(frozen=True, slots=True)
class FlipSevenBonus:
    """Brutal Mode: take the Flip 7 bonus or subtract it from one of ``targets``."""

    player: int
    """Seat that achieved Flip 7 and must decide."""

    targets: tuple[int, ...]
    """Opponents who can receive the penalty."""

    @property
    def moves(self) -> tuple[Move, ...]:
        """Taking the bonus, followed by each penalty target."""
        return (TakeBonus(),) + tuple(Target(target) for target in self.targets)

    def take(self) -> TakeBonus:
        return TakeBonus()

    def penalize(self, target: int) -> Target:
        return Target(target)


Decision = HitOrStay | ChooseTarget | ChooseCard | FlipSevenBonus
"""A pending choice; ``player`` is the seat that must make it."""


@dataclass(frozen=True, slots=True)
class RoundResult:
    """Scores awarded at the end of one round."""

    round_number: int
    """Round that ended, numbered from one."""

    scores: tuple[int, ...]
    """Round scores in seat order, including any Flip 7 bonus or penalty."""

    totals: tuple[int, ...]
    """Updated cumulative scores in seat order."""

    flip_seven_player: int | None
    """Seat that achieved Flip 7, or ``None`` if nobody did.

    In Brutal Mode that player may have applied the bonus as a penalty to
    another player instead of receiving it.
    """


@dataclass(frozen=True, slots=True)
class RoundStarted:
    """A round has begun, before its initial cards are dealt."""

    round_number: int
    """Round that began, numbered from one."""


@dataclass(frozen=True, slots=True)
class CardDrawn:
    """A card was drawn for a player."""

    round_number: int
    """Round in which the card was drawn."""

    player: int
    """Seat that received the card."""

    card: Card
    """Card drawn."""


@dataclass(frozen=True, slots=True)
class MoveChosen:
    """A player made a decision; automatic card effects are not decisions."""

    round_number: int
    """Round in which the decision was made."""

    player: int
    """Seat that decided."""

    move: Move
    """Move made."""


@dataclass(frozen=True, slots=True)
class DiscardShuffled:
    """The discard pile became the draw pile because the draw pile was empty."""

    round_number: int
    """Round in which the reshuffle happened."""


@dataclass(frozen=True, slots=True)
class RoundEnded:
    """A round finished."""

    round_number: int
    """Round that ended."""

    result: RoundResult
    """Scores and cumulative totals for the round."""


GameEvent = RoundStarted | CardDrawn | MoveChosen | DiscardShuffled | RoundEnded
"""A public history entry; these head and close the groups of journal entries."""
