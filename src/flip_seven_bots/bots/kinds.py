"""Bot kinds that bot files can name, and the parameters each declares."""

import re
from dataclasses import fields, is_dataclass
from inspect import signature
from typing import get_args, get_origin, get_type_hints

import numpy as np

from .base import Bot
from .simple import ExpectedValueBot, RandomBot, ThresholdBot

SCALAR_TYPES = (int, float, bool, str)

_KINDS: dict[str, type[Bot]] = {}
_KEY = re.compile(r'[a-z0-9][a-z0-9_-]*')


def register(key: str, bot_type: type[Bot]) -> None:
    """Let bot files name ``bot_type`` as ``kind = "key"``.

    ``bot_type`` must be a dataclass ``Bot`` with a ``seed`` init field, and
    every other init field must have a supported parameter type.
    """
    if not _KEY.fullmatch(key):
        raise ValueError(
            f'invalid bot kind {key!r}; use lowercase letters, digits, - and _'
        )
    if key in _KINDS:
        raise ValueError(f'bot kind {key!r} is already registered')
    if not (isinstance(bot_type, type) and issubclass(bot_type, Bot)):
        raise TypeError(f'{bot_type!r} is not a Bot class')
    if not is_dataclass(bot_type) or 'seed' not in signature(bot_type).parameters:
        raise ValueError(
            f'{bot_type.__name__} must be a dataclass with a seed init field'
        )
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
    """Return each parameter field's name and type, in positional order.

    The type is a scalar type, ``tuple`` of a scalar type, or ``np.ndarray``.
    Raises ``ValueError`` for any other type.
    """
    if not is_dataclass(bot_type):
        raise ValueError(f'{bot_type.__name__} is not a dataclass')
    hints = get_type_hints(bot_type)
    result: dict[str, object] = {}
    for field in fields(bot_type):
        if not field.init:
            continue
        hint = hints[field.name]
        if not is_parameter_type(hint):
            raise ValueError(
                f'unsupported type {hint!r} for parameter '
                f'{bot_type.__name__}.{field.name}'
            )
        result[field.name] = hint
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
