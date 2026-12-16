import pytest

from flip_seven_bots.bots import ThresholdBot
from flip_seven_bots.game import (
    Bot,
    Card,
    CardType,
    Game,
    GameView,
    Move,
    Rules,
    Target,
)
from flip_seven_bots.simulation import play_game, run


class ZeroDeckRules(Rules):
    def build_deck(self) -> list[Card]:
        return [Card(CardType.NUMBER, 0)] * 20


def test_seeded_game_completes_reproducibly() -> None:
    first = play_game(
        [ThresholdBot(threshold=0), ThresholdBot(threshold=0)], random_state=42
    )
    second = play_game(
        [ThresholdBot(threshold=0), ThresholdBot(threshold=0)], random_state=42
    )

    assert first.history == second.history
    assert first.winners
    assert max(player.total_score for player in first.players) >= 200
    assert first.current_player is None


def test_game_hooks_receive_seat_and_a_view_of_the_finished_game() -> None:
    class ObservingBot(ThresholdBot):
        def __init__(self) -> None:
            super().__init__(threshold=0)
            self.started: tuple[int, int, int] | None = None
            self.finished: GameView | None = None

        def on_game_start(self, seat: int, player_count: int, rules: Rules) -> None:
            self.started = (seat, player_count, rules.target_score)

        def on_game_end(self, view: GameView) -> None:
            self.finished = view

    bot = ObservingBot()
    play_game(
        [ThresholdBot(threshold=0), bot], random_state=2, rules=Rules(target_score=20)
    )
    assert bot.started == (1, 2, 20)
    assert bot.finished is not None
    assert bot.finished.seat == 1 and bot.finished.winners


def test_simulation_rejects_illegal_bot_move() -> None:
    class IllegalBot(Bot):
        def choose(self, view: GameView) -> Move:
            return Target(99)

    with pytest.raises(ValueError, match='illegal move'):
        play_game([IllegalBot(), IllegalBot()], random_state=42)


def test_simulation_stops_endless_game() -> None:
    with pytest.raises(RuntimeError, match='exceeded 100000 decisions'):
        play_game(
            [ThresholdBot(threshold=10), ThresholdBot(threshold=10)],
            random_state=1,
            rules=ZeroDeckRules(),
        )


def test_run_stops_when_condition_is_met() -> None:
    game = Game(
        2,
        random_state=42,
        bots=[ThresholdBot(threshold=10), ThresholdBot(threshold=10)],
    )
    run(game, stop=lambda g: g.round_number > 1)
    assert game.round_number == 2
    assert not game.is_finished


def test_run_rejects_a_seat_without_a_bot() -> None:
    game = Game(2, random_state=42, bots=[None, None])
    with pytest.raises(ValueError, match='has no bot'):
        run(game)


def test_playing_bots_stops_when_a_human_must_decide() -> None:
    game = Game(
        3,
        random_state=6,
        bots=[ThresholdBot(threshold=10), None, ThresholdBot(threshold=10)],
    )
    game.play_bots()
    assert game.current_player == 1
