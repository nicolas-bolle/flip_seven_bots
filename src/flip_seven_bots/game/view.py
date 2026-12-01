"""A bot's handle on a game, for reading it and exploring hypotheticals."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from random import Random
from typing import Literal

from .bot import Bot
from .deck import Deck
from .model import Card, Decision, Move, RoundResult
from .rules import Rules
from .state import GameState, Player


@dataclass(frozen=True, slots=True)
class Mark:
    """A point a ``GameView`` can roll back to.

    A mark stays valid until the view rolls back past it.
    """

    state: int
    deck: Deck | None
    deck_mark: int


class GameView:
    """A bot's own copy of the public game, from the perspective of ``seat``.

    The view never holds the real deck, so the draw order is unknown. To
    explore, apply moves and supply cards, then roll back: supply a specific
    card with ``deal``, sample one with ``draw(rng)``, or pin an imagined
    deck with ``pin_deck`` so that the same cards come up again after each
    rollback. Changes never reach the real game.

    Treat ``players`` and their card lists as read-only; change the view
    only through its methods.
    """

    __slots__ = ('_deck', '_rules', '_seat', '_state')

    def __init__(self, state: GameState, rules: Rules, seat: int):
        """Wrap ``state`` without copying it; ``Game.view`` passes a copy."""
        if not 0 <= seat < len(state.players):
            raise ValueError('seat must be a valid player index')
        self._state = state
        self._rules = rules
        self._seat = seat
        self._deck: Deck | None = None

    # Reading.

    @property
    def seat(self) -> int:
        """Seat this view belongs to, normally the one deciding."""
        return self._seat

    @property
    def rules(self) -> Rules:
        return self._rules

    @property
    def state(self) -> GameState:
        """The underlying state; change it only through this view."""
        return self._state

    @property
    def players(self) -> list[Player]:
        """Players in seat order; index with a seat."""
        return self._state.players

    @property
    def me(self) -> Player:
        """This view's player."""
        return self._state.players[self._seat]

    @property
    def round_number(self) -> int:
        return self._state.round_number

    @property
    def dealer(self) -> int:
        return self._state.dealer

    @property
    def decision(self) -> Decision | None:
        """The pending decision, or ``None`` while waiting for a card or when finished."""
        return self._state.decision

    @property
    def legal_moves(self) -> tuple[Move, ...]:
        """Moves the pending decision allows, whichever seat must make it."""
        return self._rules.legal_moves(self._state)

    @property
    def current_player(self) -> int | None:
        """Seat whose decision is pending, or ``None``."""
        return self._state.current_player

    @property
    def card_for(self) -> int | None:
        """Seat waiting to be dealt a card, or ``None``."""
        return self._state.card_for

    @property
    def last_round(self) -> RoundResult | None:
        return self._state.last_round

    @property
    def winners(self) -> tuple[int, ...]:
        return self._state.winners

    @property
    def is_finished(self) -> bool:
        return self._state.is_finished

    @property
    def discard(self) -> tuple[Card, ...]:
        """The discard pile, oldest first."""
        return tuple(self._state.discard)

    @property
    def draw_pile(self) -> tuple[Card, ...]:
        """The draw pile's cards in a fixed sorted order, not draw order."""
        return self._state.draw_pile_cards()

    @property
    def cards_remaining(self) -> int:
        """Number of cards in the draw pile, excluding the discard pile."""
        return self._state.draw_count

    def next_cards(self) -> tuple[tuple[Card, int], ...]:
        """Each distinct card the next draw could be, with its number of copies.

        When the draw pile is empty, the next draw reshuffles the discard
        pile, so these are the discard pile's cards.
        """
        return tuple(self._state.drawable())

    def score(self, seat: int | None = None) -> int:
        """A seat's current round score, excluding any Flip 7 bonus or penalty."""
        player = self._state.players[self._seat if seat is None else seat]
        return self._rules.score_cards(player)

    # Changing.

    def apply(self, move: Move) -> None:
        """Make the pending decision's move. Cards are not drawn automatically."""
        self._rules.step(self._state, move)

    def deal(self, card: Card) -> None:
        """Supply ``card`` as the next draw. Not allowed while a deck is pinned."""
        if self._deck is not None:
            raise ValueError('cannot choose cards while a deck is pinned')
        self._rules.step(self._state, card)

    def draw(self, rng: Random | None = None) -> Card:
        """Supply the next draw from the pinned deck, or sampled with ``rng``.

        Sampling one card at a time from the public pile is equivalent to
        shuffling it. Returns the card.
        """
        deck = self._deck
        if deck is not None:
            if not deck:
                deck.refill(self._state.discard)
            card = deck.draw()
        elif rng is None:
            raise ValueError('pass an rng or pin a deck to draw')
        else:
            choices = self._state.drawable()
            pick = rng.randrange(sum(count for _, count in choices))
            for card, count in choices:
                pick -= count
                if pick < 0:
                    break
            else:
                raise AssertionError('sampled past the end of the pile')
        self._rules.step(self._state, card)
        return card

    def advance(self, rng: Random | None = None) -> None:
        """Draw cards until a decision is needed or the game ends."""
        while self._state.card_for is not None:
            self.draw(rng)

    def play(
        self,
        bots: Sequence[Bot | None],
        rng: Random | None = None,
        *,
        until: Literal['round', 'game'] = 'round',
    ) -> None:
        """Play forward with ``bots[seat]`` deciding for each seat.

        Stops when the current round ends (before the next round's deal) or,
        with ``until='game'``, when the game ends. Cards come from the pinned
        deck or are sampled with ``rng``. Each bot gets a view sharing this
        state, and anything it leaves behind is rolled back before its move
        is applied.
        """
        state = self._state
        start = state.round_number
        while not state.is_finished and (
            until == 'game' or state.round_number == start
        ):
            if state.card_for is not None:
                self.draw(rng)
                continue
            decision = state.decision
            assert decision is not None
            bot = bots[decision.player]
            if bot is None:
                raise ValueError(f'no bot for seat {decision.player}')
            mark = state.mark()
            move = bot.choose(GameView(state, self._rules, decision.player))
            state.rollback(mark)
            self._rules.step(state, move)

    # Hypotheticals.

    def pin_deck(self, rng: Random) -> None:
        """Fix a full draw order sampled with ``rng``, which also drives its reshuffles.

        Draws then come from this imagined deck, and rolling back restores
        it, so the same cards come up again.
        """
        self._deck = Deck(self._state.draw_pile_cards(), rng)

    def unpin_deck(self) -> None:
        self._deck = None

    def mark(self) -> Mark:
        """A point to roll back to."""
        deck = self._deck
        return Mark(self._state.mark(), deck, deck.mark() if deck is not None else 0)

    def rollback(self, mark: Mark) -> None:
        """Undo every change since ``mark``, including draws from a pinned deck.

        The deck pinned when the mark was taken (or none) is pinned again.
        """
        self._state.rollback(mark.state)
        self._deck = mark.deck
        if mark.deck is not None:
            mark.deck.rollback(mark.deck_mark)

    @contextmanager
    def trial(self) -> Generator[GameView]:
        """Roll back on exit, including when an exception is raised."""
        mark = self.mark()
        try:
            yield self
        finally:
            self.rollback(mark)
