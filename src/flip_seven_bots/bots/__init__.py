"""Bot interface, reusable decision functions, and example strategies."""

from . import kinds, policies, rollouts
from .base import Bot, BotFactory, fresh
from .decision import DecisionBot
from .files import BotSpec
from .library import available, resolve
from .nile import NileBot
from .simple import EVWithBonus, ExpectedValueBot, RandomBot, ThresholdBot

__all__ = [
    'Bot',
    'BotFactory',
    'BotSpec',
    'DecisionBot',
    'EVWithBonus',
    'ExpectedValueBot',
    'NileBot',
    'RandomBot',
    'ThresholdBot',
    'available',
    'fresh',
    'kinds',
    'policies',
    'resolve',
    'rollouts',
]
