"""Rate bots against each other through the Python API and ``flip7 tournament``."""

from .core import GameRecord, TournamentResult, play_tournament, run_tournament
from .ratings import (
    PairwiseResults,
    elo_update,
    fit_bradley_terry,
    rating_differences,
    rating_intervals,
)

__all__ = [
    'GameRecord',
    'PairwiseResults',
    'TournamentResult',
    'elo_update',
    'fit_bradley_terry',
    'play_tournament',
    'rating_differences',
    'rating_intervals',
    'run_tournament',
]
