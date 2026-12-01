"""Rebuild games from the replay data in bug reports."""

import json
import re
from pathlib import Path
from typing import Any

from .game import Game
from .model import Hit, Move, PickCard, Stay, TakeBonus, Target
from .rules import Rules, VengeanceRules

REPORT_FORMAT = 1
_REPLAY_BLOCK = re.compile(
    r'^## Replay$.*?^```json\n(.*?)^```$', re.MULTILINE | re.DOTALL
)


def replay(report: Path | str, *, moves: int | None = None) -> Game:
    """Rebuild the reported game by replaying its first ``moves`` moves."""
    if moves is not None and moves < 0:
        raise ValueError('moves must not be negative')
    blocks = _REPLAY_BLOCK.findall(Path(report).read_text(encoding='utf-8'))
    if not blocks:
        raise ValueError('report has no replay data')
    data = json.loads(blocks[-1])
    if data['format'] not in (REPORT_FORMAT, 2):
        raise ValueError(f'unsupported report format: {data["format"]}')
    if data['format'] == 2:
        if data.get('mode') != 'vengeance' or not isinstance(data.get('brutal'), bool):
            raise ValueError('invalid Vengeance replay rules')
        rules = VengeanceRules(
            target_score=data['target_score'],
            flip_seven_bonus=data['flip_seven_bonus'],
            brutal=data['brutal'],
        )
    else:
        rules = Rules(
            target_score=data['target_score'], flip_seven_bonus=data['flip_seven_bonus']
        )
    game = Game(
        data['players'],
        # Reports written before the rename store the game's random state as game_seed.
        random_state=data.get('game_random_state', data.get('game_seed')),
        dealer=data['starting_dealer'],
        rules=rules,
    )
    for index, move in enumerate(data['moves'][:moves], start=1):
        if game.current_player != move['player']:
            raise ValueError(
                f'replay diverged at move {index}: expected player {move["player"]}, '
                f'game is waiting for {game.current_player}'
            )
        game.apply(_move(move))
    return game


def move_json(player: int, move: Move) -> dict[str, object]:
    """A move as bug reports save it; ``replay`` reads it back."""
    data: dict[str, object] = {'player': player}
    match move:
        case Hit():
            data['action'] = 'hit'
        case Stay():
            data['action'] = 'stay'
        case TakeBonus():
            data['action'] = 'take_bonus'
        case Target(seat=seat):
            data |= {'action': 'choose_target', 'target': seat}
        case PickCard(owner=owner, index=index):
            data |= {'action': 'choose_card', 'target': owner, 'card_index': index}
    return data


def _move(data: dict[str, Any]) -> Move:
    """Read a move saved by a bug report."""
    match data['action']:
        case 'hit':
            return Hit()
        case 'stay':
            return Stay()
        case 'take_bonus':
            return TakeBonus()
        case 'choose_target':
            return Target(data['target'])
        case 'choose_card':
            return PickCard(data['target'], data['card_index'])
        case action:
            raise ValueError(f'unknown replay action: {action!r}')
