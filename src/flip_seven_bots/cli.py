"""Discoverable entry point for the game and tournament interfaces."""

import argparse
from collections.abc import Sequence


def _tournament(argv: list[str]) -> None:
    from .tournament.cli import parse_launch

    launch = parse_launch(argv)
    if launch.gui:
        from .gui.tournament.app import main as window

        window(launch.options, show_setup=launch.show_setup)
    else:
        from .tournament.cli import run

        run(launch.options)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog='flip7', description='Flip 7 games and bot experiments'
    )
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('play', help='play in a window', add_help=False)
    commands.add_parser('tournament', help='run a tournament', add_help=False)
    commands.add_parser('bots', help='list available bots')
    replay = commands.add_parser('replay', help='rebuild a game from a bug report')
    replay.add_argument('report')
    replay.add_argument('--moves', type=int, help='replay only this many moves')
    compare = commands.add_parser('compare', help='compare two bots')
    compare.add_argument('first', metavar='[NAME=]BOT', help='a bot name or .toml path')
    compare.add_argument(
        'second', metavar='[NAME=]BOT', help='a bot name or .toml path'
    )
    trace = commands.add_parser('trace', help="inspect a bot's decisions in one game")
    trace.add_argument(
        '--bot',
        action='append',
        metavar='[NAME=]BOT',
        help='add a bot name or .toml path (default: threshold-30, random)',
    )
    trace.add_argument(
        '--seat', type=int, default=0, help='seat to inspect (default: 0)'
    )
    trace.add_argument('--random-state', type=int, default=1)
    trace.add_argument(
        '--step', action='store_true', help='wait for Enter after each decision'
    )
    trace.add_argument('--vengeance', action='store_true')
    trace.add_argument('--brutal', action='store_true')
    args, rest = parser.parse_known_args(argv)
    if args.command == 'play':
        from .gui.play.options import parse_options

        options = parse_options(rest)
        from .gui.play.app import main as play

        play(options)
    elif args.command == 'tournament':
        _tournament(rest)
    elif args.command == 'compare':
        _tournament(['--bot', args.first, '--bot', args.second, *rest])
    elif args.command == 'bots':
        if rest:
            parser.error(f'unrecognized arguments: {" ".join(rest)}')
        from .bots import kinds
        from .bots.library import available, location, resolve

        try:
            names = available()
        except ValueError as error:
            parser.error(str(error))
        for name in names:
            origin = location(name) or 'preset'
            try:
                kind = kinds.kind_of(resolve(name).bot_type)
            except ValueError as error:
                print(f'{name}  {origin}  (invalid: {error})')
                continue
            print(f'{name}  {kind}  {origin}')
    elif args.command == 'trace':
        if rest:
            parser.error(f'unrecognized arguments: {" ".join(rest)}')
        from random import Random

        from .bots.library import resolve
        from .game import (
            MAX_PLAYERS_PER_GAME,
            MIN_PLAYERS_PER_GAME,
            Bot,
            GameView,
            Move,
            Rules,
            VengeanceRules,
        )
        from .simulation import play_game

        try:
            loaded = [
                resolve(text) for text in (args.bot or ['threshold-30', 'random'])
            ]
        except ValueError as error:
            parser.error(str(error))
        if not MIN_PLAYERS_PER_GAME <= len(loaded) <= MAX_PLAYERS_PER_GAME:
            parser.error(
                f'trace needs between {MIN_PLAYERS_PER_GAME} and '
                f'{MAX_PLAYERS_PER_GAME} bots'
            )
        if not 0 <= args.seat < len(loaded):
            parser.error('--seat must identify a bot')
        rng = Random(args.random_state)
        bots = [bot(rng.getrandbits(64)) for bot in loaded]
        bot = bots[args.seat]

        class TracedBot(Bot):
            def choose(self, view: GameView) -> Move:
                move = bot.choose(view)
                print(
                    f'Round {view.round_number}, seat {view.seat}: '
                    f'{view.decision!r} -> {move!r}'
                )
                if args.step:
                    input('Press Enter for the next decision...')
                return move

            def on_game_start(self, seat: int, player_count: int, rules: Rules) -> None:
                bot.on_game_start(seat, player_count, rules)

            def on_game_end(self, view: GameView) -> None:
                bot.on_game_end(view)

        bots[args.seat] = TracedBot()
        rules = (
            VengeanceRules(brutal=args.brutal)
            if args.vengeance or args.brutal
            else None
        )
        result = play_game(bots, random_state=args.random_state, rules=rules)
        print(
            f'Winners: {result.winners}; scores: '
            + ', '.join(str(player.total_score) for player in result.players)
        )
    else:
        if rest:
            parser.error(f'unrecognized arguments: {" ".join(rest)}')
        from .game.replay import replay as replay_game

        game = replay_game(args.report, moves=args.moves)
        print(
            f'Round {game.round_number}; scores: '
            + ', '.join(str(player.total_score) for player in game.players)
        )
        print(f'Current player: {game.current_player}; winners: {game.winners}')
