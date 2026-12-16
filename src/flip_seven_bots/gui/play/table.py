"""Screen-independent state for a game with human and bot players."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from random import Random

from flip_seven_bots.game import (
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    Bot,
    Game,
    GameView,
    Move,
    RoundResult,
    Rules,
)

MINIMUM_BOT_TIME_SECONDS = 1


def seeded_game(
    player_count: int, random_state: int, *, rules: Rules | None = None
) -> Game:
    """Construct the default replayable game from a deck random state."""
    return Game(player_count, random_state=random_state, rules=rules)


@dataclass(frozen=True)
class RecordedMove:
    """A player's recorded decision, including choices made by bots."""

    player: int
    move: Move


@dataclass(frozen=True)
class Seat:
    """A named human or bot seat; ``bot=None`` denotes a human."""

    name: str
    bot: Bot | None = None
    """The bot playing this seat, or ``None`` for the human player."""
    source: str | None = None
    """The bot name or path the bot was loaded from, for the setup screen."""


class Table:
    """Run a shared-screen game for any mix of human and bot seats.

    Bot moves are paced and play pauses between rounds. Every card in Flip 7 is
    public, so humans take turns at one screen without hiding anything.

    Times are in milliseconds from any monotonic clock; bots move once their
    delay has passed since the table first saw that it was their turn.

    ``random_state`` makes the sequence of game random states, and so every deck, reproducible.
    ``new_game(player_count, game_random_state)`` creates each game; only the default
    factory guarantees a game can be rebuilt from its random state and moves. Pass
    ``rules`` only with that factory, or configure rules in a custom factory.
    """

    def __init__(
        self,
        seats: Sequence[Seat],
        *,
        random_state: int | None = None,
        new_game: Callable[[int, int], Game] = seeded_game,
        bot_delay_ms: int = MINIMUM_BOT_TIME_SECONDS * 1000,
        rules: Rules | None = None,
    ):
        if not MIN_PLAYERS_PER_GAME <= len(seats) <= MAX_PLAYERS_PER_GAME:
            raise ValueError(
                f'a table needs between {MIN_PLAYERS_PER_GAME} and '
                f'{MAX_PLAYERS_PER_GAME} seats'
            )
        if rules is not None and new_game is not seeded_game:
            raise ValueError('pass rules to the custom game factory instead')
        self.seats = tuple(seats)
        self.humans = tuple(
            index for index, seat in enumerate(seats) if seat.bot is None
        )
        self.random_state = random_state
        self.replayable = new_game is seeded_game
        self._random = Random(random_state)
        self._new_game = new_game
        self._rules = rules
        self._bot_delay_ms = bot_delay_ms
        self._paused = False
        self.restart()

    @property
    def names(self) -> tuple[str, ...]:
        """Seat names in player-ID order."""
        return tuple(seat.name for seat in self.seats)

    @property
    def game(self) -> Game:
        """The current underlying game."""
        return self._game

    @property
    def view(self) -> GameView:
        """A snapshot from the current player's seat, or seat zero after game end.

        Legal moves are present even when the current player is a bot; use
        ``human_to_act`` to decide whether human input is allowed. The
        snapshot does not change as the game advances.
        """
        return self._game.view(self._game.current_player or 0)

    @property
    def round_summary(self) -> RoundResult | None:
        """The just-completed round, shown until dismissed; play is paused meanwhile."""
        return self._round_summary

    @property
    def game_random_state(self) -> int:
        """The random state the current game was created with."""
        return self._game_seed

    @property
    def starting_dealer(self) -> int:
        """Dealer seat at the start of the current game, for replay."""
        return self._starting_dealer

    @property
    def moves(self) -> tuple[RecordedMove, ...]:
        """Every decision made in the current game, in order."""
        return tuple(self._moves)

    @property
    def paused(self) -> bool:
        """Whether play is explicitly paused, independently of round summaries."""
        return self._paused

    @property
    def human_to_act(self) -> int | None:
        """The human seat whose decision play is waiting for, if any."""
        player = self._game.current_player
        if (
            self._round_summary is None
            and not self._paused
            and player is not None
            and player in self.humans
        ):
            return player
        return None

    def pause(self) -> None:
        """Stop all play, e.g. while a dialog is open."""
        self._paused = True

    def resume(self) -> None:
        """Resume play and restart the waiting period for the next bot move."""
        self._paused = False
        self._bot_due = None

    def restart(self) -> None:
        """Start a new game with the next generated random state and clear its move history."""
        self._game_seed = self._random.getrandbits(64)
        if self._new_game is seeded_game:
            self._game = seeded_game(
                len(self.seats), self._game_seed, rules=self._rules
            )
        else:
            self._game = self._new_game(len(self.seats), self._game_seed)
        for index, seat in enumerate(self.seats):
            if seat.bot is not None:
                seat.bot.on_game_start(index, len(self.seats), self._game.rules)
        self._starting_dealer = self._game.dealer
        self._moves: list[RecordedMove] = []
        self._shown_round = 0
        self._round_summary: RoundResult | None = None
        self._bot_due: int | None = None
        self._check_round_summary()

    def choose(self, move: Move) -> None:
        """Apply a human decision; raise ``ValueError`` if no human may act."""
        if self.human_to_act is None:
            raise ValueError("it is not a human player's turn")
        self._apply(move)

    def dismiss_summary(self) -> None:
        """Dismiss the completed-round summary and allow play to continue."""
        self._round_summary = None

    def update(self, now: int) -> None:
        """Let the current bot move if its delay has passed."""
        player = self._game.current_player
        if (
            self._round_summary is not None
            or self._paused
            or player is None
            or player in self.humans
        ):
            return
        if self._bot_due is None:
            self._bot_due = now + self._bot_delay_ms
        if now < self._bot_due:
            return
        bot = self.seats[player].bot
        assert bot is not None  # only human seats have no bot
        self._apply(bot.choose(self._game.view(player)))

    def _apply(self, move: Move) -> None:
        player = self._game.current_player
        assert player is not None  # callers only apply moves on someone's turn
        # Recorded first so a report written after a crash includes the failing move.
        self._moves.append(RecordedMove(player, move))
        self._game.apply(move)
        if self._game.is_finished:
            for index, seat in enumerate(self.seats):
                if seat.bot is not None:
                    seat.bot.on_game_end(self._game.view(index))
        self._bot_due = None
        self._check_round_summary()

    def _check_round_summary(self) -> None:
        result = self._game.last_round
        if result is not None and result.round_number > self._shown_round:
            self._shown_round = result.round_number
            self._round_summary = result
