"""Bot interface, reusable decision functions, and example strategies."""

from . import kinds, policies, rollouts
from .base import Bot, BotFactory, fresh
from .files import BotSpec
from .library import available, resolve
from .simple import EVWithBonus, ExpectedValueBot, RandomBot, ThresholdBot

__all__ = [
    'Bot',
    'BotFactory',
    'BotSpec',
    'EVWithBonus',
    'ExpectedValueBot',
    'RandomBot',
    'ThresholdBot',
    'available',
    'fresh',
    'kinds',
    'policies',
    'resolve',
    'rollouts',
]
