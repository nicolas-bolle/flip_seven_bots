"""The interface implemented by a bot."""

from abc import ABC, abstractmethod
from inspect import Parameter, signature
from typing import TYPE_CHECKING

from .model import Move

if TYPE_CHECKING:
    from .rules import Rules
    from .view import GameView


class Bot(ABC):
    """A strategy that chooses a legal move for the seat it is asked about.

    ``view.decision`` describes what is being decided and ``view.seat`` is the
    deciding seat. A typical bot matches on the decision's type and delegates
    each case to a function from ``bots.policies`` or ``bots.rollouts``.

    Every bot must handle any game size from ``MIN_PLAYERS_PER_GAME`` (2)
    through ``MAX_PLAYERS_PER_GAME`` (10). Bots that vary their strategy by
    table size can read ``player_count`` in ``on_game_start`` or
    ``len(view.players)`` in ``choose``.
    """

    @abstractmethod
    def choose(self, view: GameView) -> Move:
        """Return one of ``view.legal_moves``."""

    def on_game_start(self, seat: int, player_count: int, rules: Rules) -> None:
        """Called before a game in which this bot plays ``seat``; does nothing by default."""

    def on_game_end(self, view: GameView) -> None:
        """Called with the finished game; does nothing by default."""

    def __repr__(self) -> str:
        """The class and its ``__init__`` arguments other than ``random_state``.

        Falls back to the default representation unless every argument is
        stored as an attribute of the same name.
        """
        names = [
            parameter.name
            for parameter in signature(type(self)).parameters.values()
            if parameter.name != 'random_state'
            and parameter.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
        ]
        if not all(hasattr(self, name) for name in names):
            return object.__repr__(self)
        arguments = ', '.join(f'{name}={getattr(self, name)!r}' for name in names)
        return f'{type(self).__name__}({arguments})'
