"""The interface implemented by a bot, and how its parameters are found."""

from collections.abc import Callable
from inspect import Parameter, signature
from typing import cast

from flip_seven_bots.game import Bot

__all__ = ['Bot', 'BotFactory', 'fresh', 'parameter_names', 'parameter_values']

BotFactory = Callable[[int | None], Bot]
"""Construct a fresh bot with the supplied per-game seed."""


def parameter_names(bot_type: type[Bot]) -> tuple[str, ...]:
    """The parameters of ``bot_type``: its ``__init__`` arguments other than ``seed``.

    Raises ``TypeError`` if ``__init__`` takes ``*args`` or ``**kwargs``, has
    an argument that is not keyword-only, or does not accept ``seed``.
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
        if parameter.name != 'seed':
            names.append(parameter.name)
    if 'seed' not in arguments:
        raise TypeError(
            f'{bot_type.__name__}.__init__ must accept seed: int | None = None, '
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
                f'self.{name}; otherwise pass a bot factory taking a seed'
            )
        values[name] = getattr(bot, name)
    return values


def fresh(bot: Bot, seed: int | None) -> Bot:
    """A new bot with the same parameters and a new seed, for one game.

    Parameter values are shared with ``bot``, not copied.
    """
    # The seed argument is checked at runtime by parameter_names.
    bot_type = cast('Callable[..., Bot]', type(bot))
    return bot_type(**parameter_values(bot), seed=seed)
