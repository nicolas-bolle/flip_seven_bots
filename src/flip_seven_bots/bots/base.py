"""The interface implemented by a bot, and how its parameters are found."""

from collections.abc import Callable
from inspect import Parameter, signature

from flip_seven_bots.game import Bot

__all__ = ['Bot', 'BotFactory', 'fresh', 'parameter_names', 'parameter_values']

BotFactory = Callable[[int | None], Bot]
"""Construct a fresh bot with the supplied per-game seed."""


def parameter_names(bot_type: type[Bot]) -> tuple[str, ...]:
    """The parameters of ``bot_type``: its ``__init__`` arguments other than ``seed``.

    Raises ``TypeError`` if ``__init__`` takes ``*args`` or ``**kwargs``.
    """
    names = []
    for parameter in signature(bot_type).parameters.values():
        if parameter.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
            raise TypeError(
                f'{bot_type.__name__}.__init__ must name each parameter, '
                f'not take {parameter}'
            )
        if parameter.name != 'seed':
            names.append(parameter.name)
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

    Parameter values are shared with ``bot``, not copied. The seed is passed
    only if the bot's ``__init__`` accepts ``seed``.
    """
    values = parameter_values(bot)
    if 'seed' in signature(type(bot)).parameters:
        values['seed'] = seed
    return type(bot)(**values)
