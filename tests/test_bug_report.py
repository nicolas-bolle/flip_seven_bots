from datetime import datetime
from pathlib import Path

import pytest

from flip_seven_bots.bots import RandomBot, ThresholdBot
from flip_seven_bots.game import (
    Bot,
    Card,
    CardType,
    Deck,
    Game,
    GameView,
    Move,
    PickCard,
    Target,
    VengeanceRules,
)
from flip_seven_bots.gui.play.bug_report import replay, write_report
from flip_seven_bots.gui.play.table import Seat, Table

NOW = datetime(2026, 11, 21, 16, 30, 5)


def public(game: Game) -> tuple[object, ...]:
    """Everything a player can see, including the history of how it came about."""
    return (
        [(p.status, p.cards, p.unresolved, p.total_score) for p in game.players],
        game.state.discard,
        game.decision,
        game.history,
    )


def played_table(moves: int = 25) -> Table:
    table = Table(
        [
            Seat('Ann'),
            Seat('Rando', RandomBot(random_state=3)),
            Seat('Thresh', ThresholdBot(threshold=20)),
        ],
        random_state=11,
        bot_delay_ms=0,
    )
    for _ in range(moves):
        if table.round_summary is not None:
            table.dismiss_summary()
        if table.human_to_act is not None:
            table.choose(table.view.legal_moves[0])
        else:
            table.update(0)
    return table


def test_report_describes_the_table_and_message(tmp_path: Path) -> None:
    table = played_table()
    path = write_report(table, 'Scores look wrong\nafter a freeze', tmp_path, now=NOW)

    assert path == tmp_path / '2026-11-21_16-30-05.md'
    text = path.read_text()
    assert 'Scores look wrong\nafter a freeze' in text
    assert '| 1 | Rando | RandomBot |' in text
    assert '| 2 | Thresh | ThresholdBot(threshold=20) |' in text
    assert f'**Round:** {table.game.round_number}' in text
    assert f'<summary>{len(table.game.hidden_deck())} cards' in text
    assert '## Error' not in text
    assert 'flip_seven_bots.game.replay.replay(path)' in text


def test_replay_rebuilds_the_reported_game(tmp_path: Path) -> None:
    table = played_table()
    path = write_report(table, 'check', tmp_path, now=NOW)

    game = replay(path)
    assert public(game) == public(table.game)
    assert game.hidden_deck() == table.game.hidden_deck()
    assert (
        replay(path, moves=0).history
        == Game(3, random_state=table.game_random_state).history
    )


def test_replay_reads_reports_written_before_the_random_state_rename(
    tmp_path: Path,
) -> None:
    table = played_table()
    path = write_report(table, 'check', tmp_path, now=NOW)
    path.write_text(path.read_text().replace('"game_random_state"', '"game_seed"'))

    assert public(replay(path)) == public(table.game)


def test_replaying_a_crash_report_reproduces_the_crash(tmp_path: Path) -> None:
    class IllegalBot(Bot):
        def choose(self, view: GameView) -> Move:
            return Target(5)

    table = Table(
        [Seat('Bot 1', IllegalBot()), Seat('Bot 2', IllegalBot())],
        random_state=1,
        bot_delay_ms=0,
    )
    with pytest.raises(ValueError, match='illegal move') as crash:
        table.update(0)
    path = write_report(table, 'crashed', tmp_path, error=str(crash.value), now=NOW)

    assert path.name == '2026-11-21_16-30-05_crash.md'
    assert '## Error' in path.read_text()
    with pytest.raises(ValueError, match='illegal move'):
        replay(path)


def test_reports_written_in_the_same_second_get_distinct_names(tmp_path: Path) -> None:
    table = played_table(moves=0)
    paths = [write_report(table, f'report {n}', tmp_path, now=NOW) for n in range(3)]
    assert [p.name for p in paths] == [
        '2026-11-21_16-30-05.md',
        '2026-11-21_16-30-05-2.md',
        '2026-11-21_16-30-05-3.md',
    ]


def test_custom_games_are_reported_without_replay_data(tmp_path: Path) -> None:
    draws = [Card(CardType.NUMBER, 4)] * 3
    table = Table(
        [Seat('You'), Seat('Rival')],
        new_game=lambda count, _seed: Game(count, deck=Deck.stacked(draws)),
    )
    path = write_report(table, 'stacked', tmp_path, now=NOW)

    assert 'Not available' in path.read_text()
    with pytest.raises(ValueError, match='no replay data'):
        replay(path)


def test_replay_ignores_replay_data_typed_into_the_message(tmp_path: Path) -> None:
    table = played_table()
    fake = '## Replay\n\n```json\n{"format": 1, "players": 1}\n```'
    path = write_report(table, fake, tmp_path, now=NOW)
    assert public(replay(path)) == public(table.game)


@pytest.mark.parametrize('brutal', [False, True])
def test_vengeance_report_replays_card_choices_and_rules(
    tmp_path: Path, brutal: bool
) -> None:
    table = Table(
        [Seat('Ann'), Seat('Ben'), Seat('Cam')],
        random_state=4,
        rules=VengeanceRules(brutal=brutal, target_score=1000),
    )
    chosen_card = False
    for _ in range(250):
        if table.round_summary is not None:
            table.dismiss_summary()
        if table.game.is_finished:
            break
        choices = table.view.legal_moves
        card_choices = [move for move in choices if isinstance(move, PickCard)]
        move = card_choices[-1] if card_choices else choices[0]
        chosen_card |= isinstance(move, PickCard)
        table.choose(move)
    assert chosen_card
    path = write_report(table, 'check', tmp_path, now=NOW)
    assert '"card_index":' in path.read_text()
    game = replay(path)
    assert isinstance(game.rules, VengeanceRules) and game.rules.brutal is brutal
    assert public(game) == public(table.game)
    assert game.hidden_deck() == table.game.hidden_deck()
