"""The hidden order of the draw pile."""

from collections.abc import Iterable
from random import Random
from typing import Any

from .model import Card


class Deck:
    """An ordering of the draw pile and the random generator used to reshuffle it.

    Cards are shuffled on construction unless ``shuffle`` is false. The pile's
    contents and the discard pile are public and live in ``GameState``; this
    holds only the order. Draws and reshuffles are logged so they can be
    rolled back, restoring the order and the generator's state.
    """

    def __init__(self, cards: Iterable[Card], rng: Random, *, shuffle: bool = True):
        self._random = rng
        self._cards = list(cards)
        self._log: list[Card | tuple[Any, ...]] = []
        if shuffle:
            self._random.shuffle(self._cards)

    @classmethod
    def stacked(cls, draws: Iterable[Card], rng: Random | None = None) -> Deck:
        """A deck that deals ``draws`` in order; reshuffles use ``rng`` (seeded by default)."""
        return cls(reversed(list(draws)), rng or Random(0), shuffle=False)

    def __len__(self) -> int:
        return len(self._cards)

    @property
    def remaining(self) -> tuple[Card, ...]:
        """The hidden draw pile, next card first."""
        return tuple(reversed(self._cards))

    def draw(self) -> Card:
        """Draw the top card. Raises ``RuntimeError`` if the deck is empty."""
        if not self._cards:
            raise RuntimeError('cannot draw: the deck is empty')
        card = self._cards.pop()
        self._log.append(card)
        return card

    def refill(self, cards: Iterable[Card]) -> None:
        """Shuffle ``cards``, the discard pile in discard order, into the empty deck."""
        if self._cards:
            raise RuntimeError('cannot refill a deck that still has cards')
        self._log.append(self._random.getstate())
        self._cards = list(cards)
        self._random.shuffle(self._cards)

    def mark(self) -> int:
        """A point to roll back to."""
        return len(self._log)

    def rollback(self, mark: int) -> None:
        """Undo draws and refills made since ``mark``, newest first."""
        log = self._log
        if not 0 <= mark <= len(log):
            raise ValueError('mark is not in this deck')
        while len(log) > mark:
            entry = log.pop()
            if isinstance(entry, Card):
                self._cards.append(entry)
            else:
                self._cards = []
                self._random.setstate(entry)
