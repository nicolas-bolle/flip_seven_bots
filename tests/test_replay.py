import json
from pathlib import Path
from random import Random

import pytest

from flip_seven_bots.game import (
    Game,
    Hit,
    Move,
    MoveChosen,
    PickCard,
    Rules,
    Stay,
    TakeBonus,
    Target,
    VengeanceRules,
)
from flip_seven_bots.game.replay import replay


def saved(move: Move, player: int) -> dict[str, object]:
    """A move as bug reports save it."""
    match move:
        case Hit():
            return {'player': player, 'action': 'hit'}
        case Stay():
            return {'player': player, 'action': 'stay'}
        case TakeBonus():
            return {'player': player, 'action': 'take_bonus'}
        case Target(seat=seat):
            return {'player': player, 'action': 'choose_target', 'target': seat}
        case PickCard(owner=owner, index=index):
            return {
                'player': player,
                'action': 'choose_card',
                'target': owner,
                'card_index': index,
            }


def write_report(path: Path, data: dict[str, object]) -> Path:
    path.write_text(
        f'# Bug\n\n## Replay\n\n```json\n{json.dumps(data)}\n```\n', encoding='utf-8'
    )
    return path


def played(rules: Rules, random_state: int) -> tuple[Game, list[dict[str, object]]]:
    rng = Random(random_state)
    game = Game(3, random_state=random_state, dealer=1, rules=rules)
    moves = []
    while not game.is_finished:
        player = game.current_player
        assert player is not None
        move = rng.choice(game.legal_moves)
        moves.append(saved(move, player))
        game.apply(move)
    return game, moves


@pytest.mark.parametrize(
    ('rules', 'header'),
    [
        (Rules(), {'format': 1}),
        (VengeanceRules(), {'format': 2, 'mode': 'vengeance', 'brutal': False}),
        (
            VengeanceRules(brutal=True),
            {'format': 2, 'mode': 'vengeance', 'brutal': True},
        ),
    ],
    ids=['format-1', 'vengeance', 'brutal'],
)
def test_replay_rebuilds_the_reported_game(
    tmp_path: Path, rules: Rules, header: dict[str, object]
) -> None:
    game, moves = played(rules, random_state=5)
    data = header | {
        'players': 3,
        'game_random_state': 5,
        'starting_dealer': 1,
        'target_score': rules.target_score,
        'flip_seven_bonus': rules.flip_seven_bonus,
        'moves': moves,
    }
    rebuilt = replay(write_report(tmp_path / 'report.md', data))
    assert rebuilt.history == game.history
    assert rebuilt.winners == game.winners


def test_replay_stops_after_the_requested_number_of_moves(tmp_path: Path) -> None:
    _, moves = played(Rules(), random_state=2)
    data = {
        'format': 1,
        'players': 3,
        'game_random_state': 2,
        'starting_dealer': 1,
        'target_score': 200,
        'flip_seven_bonus': 15,
        'moves': moves,
    }
    rebuilt = replay(write_report(tmp_path / 'report.md', data), moves=4)
    assert rebuilt.current_player == moves[4]['player']
    assert sum(isinstance(event, MoveChosen) for event in rebuilt.history) == 4


def test_replay_reports_where_the_moves_diverge(tmp_path: Path) -> None:
    data = {
        'format': 1,
        'players': 2,
        'game_random_state': 2,
        'starting_dealer': 0,
        'target_score': 200,
        'flip_seven_bonus': 15,
        'moves': [{'player': 0, 'action': 'hit'}],
    }
    with pytest.raises(ValueError, match='diverged at move 1'):
        replay(write_report(tmp_path / 'report.md', data))


def test_replay_rejects_reports_without_replay_data(tmp_path: Path) -> None:
    path = tmp_path / 'report.md'
    path.write_text('# Bug\n', encoding='utf-8')
    with pytest.raises(ValueError, match='no replay data'):
        replay(path)
