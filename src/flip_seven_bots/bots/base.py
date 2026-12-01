"""The interface implemented by a bot."""

from collections.abc import Callable

from flip_seven_bots.game import Bot

__all__ = ['Bot', 'BotFactory']

BotFactory = Callable[[int | None], Bot]
"""Construct a fresh bot with the supplied per-game seed."""
