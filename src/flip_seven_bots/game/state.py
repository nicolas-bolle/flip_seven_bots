"""Public game state, changed only through primitives that journal how to undo them.

The state holds public facts only. Which cards are in the draw pile is public,
but not their order; that lives in a ``Deck`` outside the state. Every change
goes through a primitive on ``GameState`` that appends an undo entry to the
journal, so ``rollback`` can restore any earlier point exactly. The journal
also holds ``GameEvent`` values, which make up the public history.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Final, Literal

from .model import (
    Card,
    Decision,
    GameEvent,
    PlayerStatus,
    RoundResult,
    card_order,
)


@dataclass(frozen=True, slots=True)
class DrawCard:
    """Deal ``player`` a card, if they are still eligible when this runs.

    ``flip`` marks a draw belonging to a Flip Three or Flip Four, whose
    action and modifier cards wait until the flip finishes. ``force`` lets a
    stayed but unbusted player draw (Just One More and Flip Four).
    """

    player: int
    flip: bool = False
    force: bool = False


@dataclass(frozen=True, slots=True)
class Resolve:
    """Resolve an action or modifier card revealed by ``player``.

    ``flipper`` is the seat whose flip revealed it, or ``None``; if that seat
    busted before this runs, the card is not resolved.
    """

    player: int
    card: Card
    flipper: int | None = None


@dataclass(frozen=True, slots=True)
class FinishFlip:
    """End ``player``'s Flip Three or Flip Four and release its ``deferred`` cards."""

    player: int
    card: Card
    deferred: tuple[Card, ...] = ()


@dataclass(frozen=True, slots=True)
class FindTurn:
    """Give the turn to the first active seat from ``start``, or end the round."""

    start: int


@dataclass(frozen=True, slots=True)
class EndRound:
    """End the round, after a Flip 7 by ``flip_seven_player`` if not ``None``."""

    flip_seven_player: int | None


Task = DrawCard | Resolve | FinishFlip | FindTurn | EndRound
"""Automatic work still to do, front of the queue first."""

Waiting = Decision | DrawCard | None
"""What the state needs next: a seat's decision, a card for a seat, or nothing."""


@dataclass(eq=False, slots=True)
class Player:
    """One seat's round status, cards, and total score.

    Treat the lists as read-only; change them through ``GameState`` primitives.
    """

    seat: int
    """Zero-based seat index."""

    total_score: int = 0
    """Cumulative score from completed rounds."""

    status: PlayerStatus = PlayerStatus.ACTIVE
    """Whether this player is active, stayed, or busted in the current round."""

    cards: list[Card] = field(default_factory=list[Card])
    """The hand in hand order, not UI display order; moves index into it.

    Includes cards kept after staying or busting, but not ``unresolved`` cards.
    """

    unresolved: list[Card] = field(default_factory=list[Card])
    """Action and modifier cards this player revealed that are awaiting resolution.

    They are in nobody's hand, so they affect no score and cannot be chosen
    by a Swap, Steal, or Discard.
    """

    @property
    def is_active(self) -> bool:
        return self.status is PlayerStatus.ACTIVE

    @property
    def is_busted(self) -> bool:
        return self.status is PlayerStatus.BUSTED

    def number_count(self) -> int:
        """Number of number cards in the hand."""
        return sum(card.is_number for card in self.cards)


# Journal entry opcodes; events are stored as themselves.
_SET: Final = 0
_APPEND: Final = 1
_POP: Final = 2
_EXTEND: Final = 3
_CLEAR: Final = 4
_TAKE: Final = 5
_RESHUFFLE: Final = 6

_Entry = (
    tuple[Literal[0], object, str, object]  # set: object, attribute, old value
    | tuple[Literal[1], list[Card]]  # append: list
    | tuple[Literal[2], list[Card], int, Card]  # pop: list, index, card
    | tuple[Literal[3], list[Card], int]  # extend: list, old length
    | tuple[Literal[4], list[Card], list[Card]]  # clear: list, old contents
    | tuple[Literal[5], Card]  # take: card
    | tuple[Literal[6], list[Card]]  # reshuffle: cards moved from the discard pile
)


class GameState:
    """The public state of a match and the journal of changes made to it.

    Seats are zero-based player indices. The draw pile is a count of each
    distinct card; its order is not part of the state.
    """

    __slots__ = (
        'dealer',
        'discard',
        'draw_count',
        'draw_pile',
        'journal',
        'last_round',
        'players',
        'round_number',
        'tasks',
        'waiting',
        'winners',
    )

    def __init__(self, player_count: int, dealer: int, draw_pile: Iterable[Card]):
        cards = sorted(draw_pile, key=card_order)
        self.players = [Player(seat) for seat in range(player_count)]
        self.draw_pile: dict[Card, int] = {}
        for card in cards:
            self.draw_pile[card] = self.draw_pile.get(card, 0) + 1
        self.draw_count = len(cards)
        self.discard: list[Card] = []
        self.round_number = 0
        self.dealer = dealer
        self.tasks: tuple[Task, ...] = ()
        self.waiting: Waiting = None
        self.last_round: RoundResult | None = None
        self.winners: tuple[int, ...] = ()
        self.journal: list[_Entry | GameEvent] = []

    def copy(self) -> GameState:
        """Return an independent copy with an empty journal."""
        clone = object.__new__(GameState)
        clone.players = [
            Player(
                player.seat,
                player.total_score,
                player.status,
                list(player.cards),
                list(player.unresolved),
            )
            for player in self.players
        ]
        clone.draw_pile = dict(self.draw_pile)
        clone.draw_count = self.draw_count
        clone.discard = list(self.discard)
        clone.round_number = self.round_number
        clone.dealer = self.dealer
        clone.tasks = self.tasks
        clone.waiting = self.waiting
        clone.last_round = self.last_round
        clone.winners = self.winners
        clone.journal = []
        return clone

    @property
    def decision(self) -> Decision | None:
        """The pending decision, or ``None`` while waiting for a card or when finished."""
        waiting = self.waiting
        return None if waiting is None or isinstance(waiting, DrawCard) else waiting

    @property
    def card_for(self) -> int | None:
        """Seat waiting to be dealt a card, or ``None``."""
        waiting = self.waiting
        return waiting.player if isinstance(waiting, DrawCard) else None

    @property
    def current_player(self) -> int | None:
        """Seat whose decision is pending, or ``None``."""
        decision = self.decision
        return None if decision is None else decision.player

    @property
    def is_finished(self) -> bool:
        """Whether the game has ended and winners have been determined."""
        return bool(self.winners)

    def drawable(self) -> list[tuple[Card, int]]:
        """Each distinct card the next draw could be, with its number of copies.

        This is the draw pile, or the discard pile if the draw pile is empty
        and the next draw would reshuffle it. Order is fixed by card kind and
        value, never by draw order.
        """
        if self.draw_count:
            return [(card, count) for card, count in self.draw_pile.items() if count]
        counts = dict.fromkeys(self.draw_pile, 0)
        for card in self.discard:
            counts[card] = counts.get(card, 0) + 1
        return [(card, count) for card, count in counts.items() if count]

    def draw_pile_cards(self) -> tuple[Card, ...]:
        """The draw pile's cards, repeated per copy, in a fixed sorted order."""
        return tuple(
            card for card, count in self.draw_pile.items() for _ in range(count)
        )

    def history(self, start: int = 0) -> Iterator[GameEvent]:
        """Public events in the journal from entry ``start`` onwards."""
        for entry in self.journal[start:]:
            if not isinstance(entry, tuple):
                yield entry

    # Primitives. Each records how to reverse itself in the journal.

    def log(self, event: GameEvent) -> None:
        """Record a public event; undoing it does nothing."""
        self.journal.append(event)

    def set(self, obj: object, name: str, value: object) -> None:
        """Set an attribute of the state or a player."""
        self.journal.append((_SET, obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def set_waiting(self, waiting: Waiting) -> None:
        """Set what the state needs next."""
        self.journal.append((_SET, self, 'waiting', self.waiting))
        self.waiting = waiting

    def append(self, cards: list[Card], card: Card) -> None:
        """Add a card to the end of a hand, unresolved area, or the discard pile."""
        self.journal.append((_APPEND, cards))
        cards.append(card)

    def pop(self, cards: list[Card], index: int) -> Card:
        """Remove and return the card at ``index`` in a card list."""
        card = cards.pop(index)
        self.journal.append((_POP, cards, index, card))
        return card

    def remove(self, cards: list[Card], card: Card) -> None:
        """Remove the first card equal to ``card`` from a card list."""
        self.pop(cards, cards.index(card))

    def extend(self, cards: list[Card], new: Iterable[Card]) -> None:
        """Add several cards to the end of a card list."""
        before = len(cards)
        cards.extend(new)
        self.journal.append((_EXTEND, cards, before))

    def clear(self, cards: list[Card]) -> None:
        """Empty a card list."""
        if cards:
            self.journal.append((_CLEAR, cards, cards[:]))
            cards.clear()

    def take(self, card: Card) -> None:
        """Remove one copy of ``card`` from the draw pile."""
        count = self.draw_pile.get(card, 0)
        if not count:
            raise ValueError(f'{card!r} is not in the draw pile')
        self.journal.append((_TAKE, card))
        self.draw_pile[card] = count - 1
        self.draw_count -= 1

    def reshuffle(self) -> None:
        """Turn the discard pile into the (unordered) draw pile."""
        moved = self.discard[:]
        self.journal.append((_RESHUFFLE, moved))
        for card in moved:
            self.draw_pile[card] = self.draw_pile.get(card, 0) + 1
        self.draw_count += len(moved)
        self.discard.clear()

    def push_tasks(self, *tasks: Task) -> None:
        """Put tasks at the front of the queue, in the order given."""
        self.set(self, 'tasks', tasks + self.tasks)

    def pop_task(self) -> Task:
        """Remove and return the task at the front of the queue."""
        tasks = self.tasks
        self.journal.append((_SET, self, 'tasks', tasks))
        self.tasks = tasks[1:]
        return tasks[0]

    def replace_task(self, index: int, task: Task) -> None:
        """Replace the queued task at ``index``."""
        tasks = self.tasks
        self.set(self, 'tasks', tasks[:index] + (task,) + tasks[index + 1 :])

    # Undo.

    def mark(self) -> int:
        """A point in the journal to roll back to."""
        return len(self.journal)

    def rollback(self, mark: int) -> None:
        """Undo every change made since ``mark``, newest first."""
        journal = self.journal
        if not 0 <= mark <= len(journal):
            raise ValueError('mark is not in this journal')
        while len(journal) > mark:
            match journal.pop():
                case (0, obj, name, old):
                    setattr(obj, name, old)
                case (1, cards):
                    cards.pop()
                case (2, cards, index, card):
                    cards.insert(index, card)
                case (3, cards, length):
                    del cards[length:]
                case (4, cards, contents):
                    cards[:] = contents
                case (5, card):
                    self.draw_pile[card] += 1
                    self.draw_count += 1
                case (6, moved):
                    for card in moved:
                        self.draw_pile[card] -= 1
                    self.draw_count -= len(moved)
                    self.discard[:] = moved
                case _:  # Events need no undo.
                    pass
