"""Write bug reports describing a table, and rebuild games from them."""

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from flip_seven_bots.bots import Bot, ThresholdBot
from flip_seven_bots.game import (
    ChooseCard,
    ChooseTarget,
    FlipSevenBonus,
    Hit,
    Move,
    PickCard,
    Rules,
    Stay,
    TakeBonus,
    Target,
    VengeanceRules,
)
from flip_seven_bots.game.replay import REPORT_FORMAT, move_json
from flip_seven_bots.game.replay import replay as replay  # noqa: PLC0414
from flip_seven_bots.provenance import git_commit

from ..common.text import card_label, event_text
from .table import RecordedMove, Table


def describe_bot(bot: Bot | None) -> str:
    """Return a readable seat controller and its relevant configuration."""
    match bot:
        case None:
            return 'human'
        case ThresholdBot(threshold=threshold):
            return f'ThresholdBot(threshold={threshold})'
        case _:
            return type(bot).__name__


_git_commit = git_commit


def _cell(text: str) -> str:
    return text.replace('|', '\\|').replace('\n', ' ')


def _move_text(move: Move, names: tuple[str, ...]) -> str:
    match move:
        case PickCard(owner=owner, index=index):
            return f"choose {names[owner]}'s card at index {index}"
        case Target(seat=seat):
            return f'choose {names[seat]}'
        case Hit():
            return 'hit'
        case Stay():
            return 'stay'
        case TakeBonus():
            return 'take_bonus'


def _replay_json(data: Mapping[str, object], moves: list[RecordedMove]) -> str:
    """Pretty-print replay data with one move per line, so long games stay readable."""
    fields = [
        f'  {json.dumps(key)}: {json.dumps(value)}' for key, value in data.items()
    ]
    move_lines = ',\n'.join(
        f'    {json.dumps(move_json(move.player, move.move))}' for move in moves
    )
    fields.append(f'  "moves": [\n{move_lines}\n  ]' if moves else '  "moves": []')
    return '{\n' + ',\n'.join(fields) + '\n}'


def _replayable(table: Table) -> bool:
    # Subclasses may change the deck or scoring, which replay data cannot describe.
    return table.replayable and type(table.game.rules) in (Rules, VengeanceRules)


def _status(table: Table) -> str:
    game = table.game
    view = table.view
    if game.is_finished:
        return 'Game over; winners: ' + ', '.join(table.names[i] for i in game.winners)
    player = view.current_player
    assert player is not None  # unfinished games await a decision
    match view.decision:
        case ChooseCard(card=card):
            decision = f'choose a card for {card_label(card)}'
        case FlipSevenBonus():
            decision = 'take the Flip 7 bonus or subtract it from a player'
        case ChooseTarget(card=card):
            decision = f'choose a player for {card_label(card)}'
        case _:
            decision = 'hit or stay'
    status = f'Waiting for {table.names[player]} to {decision}'
    if table.round_summary is not None:
        status += f' (round {table.round_summary.round_number} summary on screen)'
    return status


def report_markdown(
    table: Table, message: str, *, created: datetime, error: str | None = None
) -> str:
    """Describe the table's current game, including hidden information, as Markdown."""
    game = table.game
    names = table.names
    view = table.view
    lines = [
        '# Flip 7 bug report',
        '',
        f'- **Reported:** {created:%Y-%m-%d %H:%M:%S}',
        f'- **Commit:** {_git_commit()}',
        '',
        '## Message',
        '',
        message.strip() or '(no message)',
        '',
    ]
    if error is not None:
        lines += ['## Error', '', '```text', error.rstrip(), '```', '']

    rules = game.rules
    mode = (
        'With a Vengeance (Brutal Mode)'
        if isinstance(rules, VengeanceRules) and rules.brutal
        else 'With a Vengeance'
        if isinstance(rules, VengeanceRules)
        else 'Flip 7'
    )
    random_state = 'random' if table.random_state is None else str(table.random_state)
    lines += [
        '## Table',
        '',
        (
            f'- **Table random state:** {random_state}; '
            f'**game random state:** {table.game_random_state}'
        ),
        f'- **Mode:** {mode}',
        (
            f'- **Rules:** target score {rules.target_score}, '
            f'Flip 7 bonus {rules.flip_seven_bonus}'
        ),
        '',
        '| Seat | Name | Player | Status | Cards | Unresolved | Round score | Total |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for player in view.players:
        seat = table.seats[player.seat]
        cards = ', '.join(card_label(card) for card in player.cards) or '-'
        unresolved = ', '.join(card_label(card) for card in player.unresolved) or '-'
        lines.append(
            f'| {player.seat} | {_cell(seat.name)} | {describe_bot(seat.bot)} '
            f'| {player.status.name.lower()} | {cards} | {unresolved} '
            f'| {view.score(player.seat)} | {player.total_score} |'
        )

    lines += [
        '',
        '## Current state',
        '',
        f'- **Round:** {view.round_number}; **dealer:** {names[view.dealer]}',
        f'- **Status:** {_status(table)}',
    ]
    if view.legal_moves:
        moves = ', '.join(_move_text(move, names) for move in view.legal_moves)
        lines.append(f'- **Legal actions:** {moves}')
    if view.last_round is not None:
        result = view.last_round
        scores = ', '.join(
            f'{names[i]} {score:+d} (total {total})'
            for i, (score, total) in enumerate(zip(result.scores, result.totals))
        )
        lines.append(f'- **Last round ({result.round_number}):** {scores}')
    discard = ', '.join(card_label(card) for card in view.discard) or 'empty'
    lines += [f'- **Discard pile:** {discard}', '', "### This round's events", '']
    events = [e for e in game.history if e.round_number == view.round_number]
    lines += [
        f'{index}. {event_text(event, names)}'
        for index, event in enumerate(events, start=1)
    ]

    deck = game.hidden_deck()
    lines += [
        '',
        '## Hidden deck',
        '',
        f'<details><summary>{len(deck)} cards, next card first</summary>',
        '',
        ', '.join(card_label(card) for card in deck) or 'empty',
        '',
        '</details>',
        '',
        '## Replay',
        '',
    ]
    if _replayable(table):
        replay_data: dict[str, object] = {
            'format': 2 if isinstance(rules, VengeanceRules) else REPORT_FORMAT,
            'players': len(table.seats),
            'game_random_state': table.game_random_state,
            'starting_dealer': table.starting_dealer,
            'target_score': rules.target_score,
            'flip_seven_bonus': rules.flip_seven_bonus,
        }
        if isinstance(rules, VengeanceRules):
            replay_data['mode'] = 'vengeance'
            replay_data['brutal'] = rules.brutal
        lines += [
            (
                f'{len(table.moves)} moves so far. Rebuild the game with '
                '`flip_seven_bots.game.replay.replay(path)`.'
            ),
            '',
            '```json',
            _replay_json(replay_data, list(table.moves)),
            '```',
        ]
    else:
        lines.append('Not available: this table used a custom deck or game factory.')
    return '\n'.join(lines) + '\n'


def write_report(
    table: Table,
    message: str,
    directory: Path,
    *,
    error: str | None = None,
    now: datetime | None = None,
) -> Path:
    """Write a report to a new, timestamped Markdown file in ``directory``."""
    created = now if now is not None else datetime.now()
    text = report_markdown(table, message, created=created, error=error)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'{created:%Y-%m-%d_%H-%M-%S}' + ('_crash' if error is not None else '')
    for attempt in range(1, 1000):
        path = directory / (f'{stem}.md' if attempt == 1 else f'{stem}-{attempt}.md')
        try:
            with path.open('x', encoding='utf-8') as file:
                file.write(text)
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f'too many reports named {stem} in {directory}')
