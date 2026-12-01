"""The interface implemented by a bot, and how its parameters are found."""

from collections.abc import Callable
from inspect import Parameter, signature
from typing import cast

from flip_seven_bots.game import Bot

__all__ = ['Bot', 'BotFactory', 'fresh', 'parameter_names', 'parameter_values']

BotFactory = Callable[[int | None], Bot]
"""Construct a fresh bot with the supplied per-game random state."""


def parameter_names(bot_type: type[Bot]) -> tuple[str, ...]:
    """The parameters of ``bot_type``: its ``__init__`` arguments other than ``random_state``.

    Raises ``TypeError`` if ``__init__`` takes ``*args`` or ``**kwargs``, has
    an argument that is not keyword-only, or does not accept ``random_state``.
    """
    arguments = signature(bot_type).parameters
    names = []
    for parameter in arguments.values():
        if parameter.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
            raise TypeError(
                f'{bot_type.__name__}.__init__ must name each parameter, '
                f'not take {parameter}'
            )
        if parameter.kind is not Parameter.KEYWORD_ONLY:
            raise TypeError(
                f'{bot_type.__name__}.__init__ must take {parameter.name!r} as a '
                'keyword-only argument, after *'
            )
        if parameter.name != 'random_state':
            names.append(parameter.name)
    if 'random_state' not in arguments:
        raise TypeError(
            f'{bot_type.__name__}.__init__ must accept random_state: int | None = None, '
            'even if it ignores it'
        )
    return tuple(names)


def parameter_values(bot: Bot) -> dict[str, object]:
    """Each parameter of ``bot``, read from the attribute of the same name.

    Raises ``TypeError`` if a parameter is not stored as such an attribute.
    """
    values = {}
    for name in parameter_names(type(bot)):
        if not hasattr(bot, name):
            raise TypeError(
                f'{type(bot).__name__} must store its parameter {name!r} as '
                f'self.{name}; otherwise pass a bot factory taking a random_state'
            )
        values[name] = getattr(bot, name)
    return values


def fresh(bot: Bot, random_state: int | None) -> Bot:
    """A new bot with the same parameters and a new random state, for one game.

    Parameter values are shared with ``bot``, not copied.
    """
    # The random_state argument is checked at runtime by parameter_names.
    bot_type = cast('Callable[..., Bot]', type(bot))
    return bot_type(**parameter_values(bot), random_state=random_state)
