"""Persist tournament results and reproducibility information."""

import json
from pathlib import Path

from flip_seven_bots.bots.base import Bot, BotFactory
from flip_seven_bots.bots.files import BotSpec
from flip_seven_bots.provenance import git_commit

from .config import TournamentOptions
from .core import TournamentResult


def _describe(bot: Bot | BotFactory) -> dict[str, str]:
    if isinstance(bot, BotSpec) and bot.source is not None and bot.sha256 is not None:
        return {'source': bot.source, 'sha256': bot.sha256}
    if isinstance(bot, Bot):
        return {'bot': repr(bot)}
    return {'factory': repr(bot)}


def save_results(
    result: TournamentResult, directory: Path, options: TournamentOptions | None = None
) -> tuple[Path, Path]:
    """Write result CSVs and, when provided, settings and optional plots."""
    metadata = None
    if options is not None:
        metadata = {
            'bots': {name: _describe(bot) for name, bot in options.bots.items()},
            'games_requested': options.games,
            'games_played': int(result.games['game'].nunique()),
            'players_per_game': options.players_per_game,
            'random_state': options.random_state,
            'vengeance': options.vengeance,
            'brutal': options.brutal,
            'k_factor': options.k_factor,
            'k_half_life': options.k_half_life,
            'initial_rating': options.initial_rating,
            'jobs': options.jobs,
            'git_commit': git_commit(),
        }
    directory.mkdir(parents=True, exist_ok=True)
    games, summary = directory / 'games.csv', directory / 'summary.csv'
    result.games.to_csv(games, index=False)
    result.summary.to_csv(summary)
    result.differences.to_csv(directory / 'differences.csv')
    if metadata is not None and options is not None:
        (directory / 'settings.json').write_text(
            json.dumps(metadata, indent=2) + '\n', encoding='utf-8'
        )
        if options.plots:
            result.plot_ratings().write_html(directory / 'ratings.html')
            result.plot_elo().write_html(directory / 'elo.html')
    return games, summary
