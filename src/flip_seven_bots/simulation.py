"""Run bots against each other without a graphical interface."""

from collections.abc import Callable, Sequence

from .game import Bot, Game, Rules

# Far above any real game; guards against rules (e.g. a custom deck) that make
# the target score unreachable, which would otherwise loop forever.
_MAX_DECISIONS = 100_000


def run(game: Game, *, stop: Callable[[Game], bool] | None = None) -> None:
    """Advance a game with the bots it holds for each seat.

    Stop when the game ends or ``stop(game)`` becomes true, checking the
    predicate before each decision. Raise ``ValueError`` if a seat without a
    bot must decide, and ``RuntimeError`` if the game still needs a decision
    after 100,000 decisions.
    """
    decisions = 0
    while not game.is_finished and not (stop is not None and stop(game)):
        if decisions == _MAX_DECISIONS:
            raise RuntimeError(f'game exceeded {_MAX_DECISIONS} decisions')
        seat = game.current_player
        assert seat is not None  # an unfinished game always awaits a decision
        bot = game.bots[seat]
        if bot is None:
            raise ValueError(f'seat {seat} has no bot')
        game.apply(bot.choose(game.view(seat)))
        decisions += 1


def play_game(
    bots: Sequence[Bot],
    *,
    random_state: int | None = None,
    dealer: int = 0,
    rules: Rules | None = None,
) -> Game:
    """Play one game and return the finished game.

    ``random_state`` controls the deck; bots are responsible for their own randomness.
    ``dealer`` is a zero-based seat ID. The game's ``winners`` and players'
    ``total_score`` hold the result.
    """
    game = Game(
        len(bots), rules=rules, random_state=random_state, dealer=dealer, bots=bots
    )
    start_bots(game)
    run(game)
    end_bots(game)
    return game


def start_bots(game: Game) -> None:
    """Call each bot's game-start hook."""
    for seat, bot in enumerate(game.bots):
        if bot is not None:
            bot.on_game_start(seat, len(game.bots), game.rules)


def end_bots(game: Game) -> None:
    """Call each bot's game-end hook with a view of the finished game."""
    for seat, bot in enumerate(game.bots):
        if bot is not None:
            bot.on_game_end(game.view(seat))
