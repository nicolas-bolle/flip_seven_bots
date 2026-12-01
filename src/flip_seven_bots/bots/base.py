"""The interface implemented by a bot."""

from collections.abc import Callable
from dataclasses import is_dataclass, replace
from inspect import signature

from flip_seven_bots.game import Bot

__all__ = ['Bot', 'BotFactory', 'fresh']

BotFactory = Callable[[int | None], Bot]
"""Construct a fresh bot with the supplied per-game seed."""


def fresh(bot: Bot, seed: int | None) -> Bot:
    """A new bot with the same parameters and a new seed, for one game.

    ``bot`` must be a dataclass bot with a ``seed`` init field. Parameter
    values are shared with ``bot``, not copied.
    """
    if not is_dataclass(bot) or 'seed' not in signature(type(bot)).parameters:
        raise TypeError(
            f'cannot build a fresh bot from {bot!r}; '
            'pass a bot factory taking a seed instead'
        )
    return replace(bot, seed=seed)
