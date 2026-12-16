"""Bot kinds that bot files can name, and the parameters each declares."""

import re
from typing import get_args, get_origin, get_type_hints

import numpy as np

from .base import Bot, parameter_names
from .decision import DecisionBot
from .reinforcement import ReinforcementBot
from .simple import EVWithBonus, ExpectedValueBot, RandomBot, ThresholdBot

SCALAR_TYPES = (int, float, bool, str)

_KINDS: dict[str, type[Bot]] = {}
_KEY = re.compile(r'[a-z0-9][a-z0-9_-]*')


def register(key: str, bot_type: type[Bot]) -> None:
    """Let bot files name ``bot_type`` as ``kind = "key"``.

    Every ``__init__`` argument of ``bot_type`` must be keyword-only, including
    ``random_state``. The others are parameters and need an annotation of a supported
    type.
    """
    if not _KEY.fullmatch(key):
        raise ValueError(
            f'invalid bot kind {key!r}; use lowercase letters, digits, - and _'
        )
    if key in _KINDS:
        raise ValueError(f'bot kind {key!r} is already registered')
    if not (isinstance(bot_type, type) and issubclass(bot_type, Bot)):
        raise TypeError(f'{bot_type!r} is not a Bot class')
    parameters(bot_type)
    _KINDS[key] = bot_type


def bot_type(key: str) -> type[Bot]:
    """Return the bot class registered as ``key``; raise ``KeyError`` if none is."""
    return _KINDS[key]


def kind_of(bot_type: type[Bot]) -> str | None:
    """Return the key ``bot_type`` is registered as, or ``None``."""
    return next((key for key, kind in _KINDS.items() if kind is bot_type), None)


def kinds() -> tuple[str, ...]:
    """Return the registered kind keys in registration order."""
    return tuple(_KINDS)


def parameters(bot_type: type[Bot]) -> dict[str, object]:
    """Return each parameter's name and type, in ``__init__`` order.

    The type is a scalar type, ``tuple`` of a scalar type, or ``np.ndarray``.
    Raises ``ValueError`` for a missing annotation, any other type, or an
    ``__init__`` that breaks the rules checked by ``parameter_names``.
    """
    try:
        names = parameter_names(bot_type)
    except TypeError as error:
        raise ValueError(str(error)) from None
    hints = get_type_hints(bot_type.__init__)
    result: dict[str, object] = {}
    for name in names:
        hint = hints.get(name)
        if not is_parameter_type(hint):
            raise ValueError(
                f'unsupported type {hint!r} for parameter {bot_type.__name__}.{name}'
            )
        result[name] = hint
    return result


def is_array_type(hint: object) -> bool:
    """Whether a parameter type is stored as a NumPy array."""
    return hint is np.ndarray or get_origin(hint) is np.ndarray


def tuple_item_type(hint: object) -> type | None:
    """The item type of a ``tuple[T, ...]`` parameter type, or ``None``."""
    if get_origin(hint) is not tuple:
        return None
    args = get_args(hint)
    if len(args) == 2 and args[1] is Ellipsis and args[0] in SCALAR_TYPES:
        return args[0]
    return None


def is_parameter_type(hint: object) -> bool:
    """Whether bot files can store a parameter of this type."""
    return (
        hint in SCALAR_TYPES or tuple_item_type(hint) is not None or is_array_type(hint)
    )


register('random', RandomBot)
register('threshold', ThresholdBot)
register('expected', ExpectedValueBot)
register('ev-bonus', EVWithBonus)
register('decision', DecisionBot)
register('reinforcement', ReinforcementBot)
