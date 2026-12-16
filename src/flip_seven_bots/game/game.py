"""A real match: the public state, the real deck, undo, and history."""

from collections.abc import Sequence
from random import Random

from .bot import Bot
from .deck import Deck
from .model import Card, CardDrawn, Decision, GameEvent, Move, RoundResult
from .rules import MAX_PLAYERS_PER_GAME, MIN_PLAYERS_PER_GAME, Rules
from .state import DrawCard, GameState, Player
from .view import GameView

__all__ = ['MAX_PLAYERS_PER_GAME', 'MIN_PLAYERS_PER_GAME', 'Game']


class Game:
    """Run a match; seats are zero-based player indices.

    The game deals from its real deck until a seat must decide. Bots read it
    through ``view``, which never exposes the deck order. Use
    ``VengeanceRules`` to select the alternate game.

    ``player_count`` must be between ``MIN_PLAYERS_PER_GAME`` and
    ``MAX_PLAYERS_PER_GAME`` and ``dealer`` must identify a seat.
    ``random_state`` controls the shuffled deck; alternatively,
    pass a prepared ``deck`` (but not both). ``bots`` gives one bot, or
    ``None`` for a human, per seat; they are kept here, not in the state. Initial dealing occurs during
    construction and may itself stop at an action-card decision.
    """

    def __init__(
        self,
        player_count: int,
        *,
        rules: Rules | None = None,
        deck: Deck | None = None,
        random_state: int | None = None,
        dealer: int = 0,
        bots: Sequence[Bot | None] | None = None,
    ):
        if deck is not None and random_state is not None:
            raise ValueError('pass either a deck or a random_state, not both')
        if bots is not None and len(bots) != player_count:
            raise ValueError('pass one bot (or None) per seat')
        self._bots: tuple[Bot | None, ...] = (
            tuple(bots) if bots is not None else (None,) * player_count
        )
        self._rules = rules if rules is not None else Rules()
        if deck is None:
            deck = Deck(self._rules.build_deck(), Random(random_state))
        self._deck = deck
        self._state = self._rules.new_state(
            player_count, dealer=dealer, draw_pile=deck.remaining
        )
        self._marks: list[tuple[int, int]] = []
        self._events: list[GameEvent] = []
        self._scanned = 0
        self._deal()

    # Reading.

    @property
    def rules(self) -> Rules:
        """The rules used for this match."""
        return self._rules

    @property
    def state(self) -> GameState:
        """The live public state. Do not change it; use ``apply`` and ``undo``."""
        return self._state

    @property
    def players(self) -> list[Player]:
        """Players in seat order."""
        return self._state.players

    @property
    def bots(self) -> tuple[Bot | None, ...]:
        """The bot for each seat in seat order, ``None`` for a human."""
        return self._bots

    @property
    def decision(self) -> Decision | None:
        """The pending decision, or ``None`` after the game ends."""
        return self._state.decision

    @property
    def legal_moves(self) -> tuple[Move, ...]:
        return self._rules.legal_moves(self._state)

    @property
    def current_player(self) -> int | None:
        """Seat whose decision is pending, or ``None`` after the game ends."""
        return self._state.current_player

    @property
    def round_number(self) -> int:
        """The current one-based round number."""
        return self._state.round_number

    @property
    def dealer(self) -> int:
        return self._state.dealer

    @property
    def last_round(self) -> RoundResult | None:
        """The latest completed round, or ``None`` before the first ends."""
        return self._state.last_round

    @property
    def is_finished(self) -> bool:
        """Whether the game has ended and winners have been determined."""
        return self._state.is_finished

    @property
    def winners(self) -> tuple[int, ...]:
        """Winning seat IDs, including ties; empty until the game ends."""
        return self._state.winners

    @property
    def history(self) -> tuple[GameEvent, ...]:
        """Public events of every round so far, in order, read from the journal."""
        journal = self._state.journal
        self._events.extend(self._state.history(self._scanned))
        self._scanned = len(journal)
        return tuple(self._events)

    @property
    def recent_draws(self) -> tuple[CardDrawn, ...]:
        """Cards drawn during initialization or since the most recent move."""
        start = self._marks[-1][0] if self._marks else 0
        return tuple(
            event
            for event in self._state.history(start)
            if isinstance(event, CardDrawn)
        )

    def hidden_deck(self) -> tuple[Card, ...]:
        """The undrawn cards, next card first. For debugging only; bots must not use it."""
        return self._deck.remaining

    def score(self, seat: int) -> int:
        """A seat's current round score, excluding any Flip 7 bonus or penalty."""
        return self._rules.score_cards(self._state.players[seat])

    def view(self, seat: int) -> GameView:
        """An independent copy of the public game for ``seat``, without the deck."""
        return GameView(self._state.copy(), self._rules, seat)

    # Playing.

    def apply(self, move: Move) -> None:
        """Make a legal move and deal cards until the next decision or game end.

        Raises ``ValueError`` if the move is not currently legal.
        """
        if isinstance(move, Card) or self._state.decision is None:
            raise ValueError(f'illegal move: {move!r}')
        mark = (self._state.mark(), self._deck.mark())
        self._rules.step(self._state, move)
        self._marks.append(mark)
        self._deal()

    def play_bots(self) -> None:
        """Let seats with bots decide until a human must decide or the game ends."""
        while (decision := self._state.decision) is not None:
            bot = self._bots[decision.player]
            if bot is None:
                return
            self.apply(bot.choose(self.view(decision.player)))

    @property
    def can_undo(self) -> bool:
        return bool(self._marks)

    def undo(self) -> None:
        """Undo the latest move and everything that followed from it.

        Drawn cards return to the deck and undone reshuffles restore the
        previous order and random state, so repeating the move draws the same
        cards. Raises ``ValueError`` if no move has been made.
        """
        if not self._marks:
            raise ValueError('no move to undo')
        state_mark, deck_mark = self._marks.pop()
        self._state.rollback(state_mark)
        self._deck.rollback(deck_mark)
        self._events.clear()
        self._scanned = 0

    def _deal(self) -> None:
        state, deck, rules = self._state, self._deck, self._rules
        while isinstance(state.waiting, DrawCard):
            if not deck:
                assert not state.draw_count, 'the deck and the state disagree'
                deck.refill(state.discard)
            rules.step(state, deck.draw())
