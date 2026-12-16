from random import Random

import numpy as np
import pytest

from flip_seven_bots.bots import (
    DecisionBot,
    EVWithBonus,
    ExpectedValueBot,
    RandomBot,
    ThresholdBot,
    fresh,
    policies,
    resolve,
    rollouts,
)
from flip_seven_bots.bots.library import PRESETS
from flip_seven_bots.game import (
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    Bot,
    Card,
    CardType,
    ChooseTarget,
    Deck,
    Game,
    GameView,
    Hit,
    HitOrStay,
    Move,
    Rules,
    Stay,
    Target,
    VengeanceRules,
)
from flip_seven_bots.tournament import play_tournament

FLIP_THREE = Card(CardType.FLIP_THREE)
FREEZE = Card(CardType.FREEZE)
SECOND_CHANCE = Card(CardType.SECOND_CHANCE)


@pytest.mark.parametrize('name', PRESETS)
@pytest.mark.parametrize('mode', ['base', 'vengeance', 'brutal'])
@pytest.mark.parametrize('player_count', [MIN_PLAYERS_PER_GAME, MAX_PLAYERS_PER_GAME])
def test_preset_bots_play_legal_reproducible_games(
    name: str, mode: str, player_count: int
) -> None:
    config = resolve(name)
    rules = (
        Rules(target_score=25)
        if mode == 'base'
        else VengeanceRules(target_score=25, brutal=mode == 'brutal')
    )

    def play() -> list[Move]:
        game = Game(player_count, random_state=13, rules=rules)
        bots = [config(seat + 1) for seat in range(player_count)]
        moves: list[Move] = []
        while not game.is_finished:
            assert len(moves) < 1000
            player = game.current_player
            assert player is not None
            move = bots[player].choose(game.view(player))
            assert move in game.legal_moves
            moves.append(move)
            game.apply(move)
        return moves

    assert play() == play()


def number(value: int) -> Card:
    return Card(CardType.NUMBER, value)


def holding_twelve() -> GameView:
    game = Game(2, deck=Deck.stacked([number(12), number(1), number(2)]))
    assert game.decision == HitOrStay(1, True)
    return game.view(1)


def flip_three_for_seat_one(*rest: Card) -> GameView:
    """Seat 1 holds a 7 and seat 0 a 4; seat 1 then hits a Flip Three."""
    game = Game(2, deck=Deck.stacked([number(7), number(4), FLIP_THREE, *rest]))
    game.apply(Hit())
    assert game.decision == ChooseTarget(1, FLIP_THREE, (0, 1))
    return game.view(1)


def test_random_bot_selects_legal_moves_reproducibly() -> None:
    game = Game(3, random_state=10)
    assert game.current_player is not None
    view = game.view(game.current_player)
    first = RandomBot(random_state=42)
    second = RandomBot(random_state=42)

    first_choices = [first.choose(view) for _ in range(10)]
    assert all(move in view.legal_moves for move in first_choices)
    assert first_choices == [second.choose(view) for _ in range(10)]


def test_threshold_bot_hits_below_threshold_and_stays_at_threshold() -> None:
    view = holding_twelve()
    assert ThresholdBot(threshold=13).choose(view) == Hit()
    assert ThresholdBot(threshold=12).choose(view) == Stay()


def test_threshold_bot_hits_when_it_cannot_stay() -> None:
    game = Game(
        2,
        deck=Deck.stacked([Card(CardType.ZERO), number(1), number(2)]),
        rules=VengeanceRules(),
    )
    assert game.decision == HitOrStay(1, False)
    assert ThresholdBot(threshold=0).choose(game.view(1)) == Hit()


def test_threshold_bot_prefers_an_opponent() -> None:
    assert ThresholdBot(threshold=30).choose(flip_three_for_seat_one()) == Target(0)


def test_preferring_an_opponent_targets_self_when_no_one_else_is_eligible() -> None:
    assert policies.prefer_opponent(ChooseTarget(1, FREEZE, (1,))) == Target(1)


@pytest.mark.parametrize(
    'bot',
    [RandomBot(), ThresholdBot(threshold=30), ExpectedValueBot()],
    ids=['random', 'threshold', 'expected'],
)
def test_bots_reject_views_whose_seat_is_not_deciding(
    bot: RandomBot | ThresholdBot | ExpectedValueBot,
) -> None:
    view = flip_three_for_seat_one()
    with pytest.raises(ValueError, match='no legal moves'):
        bot.choose(GameView(view.state, view.rules, 0))


class WeightsBot(Bot):
    def __init__(self, *, weights: np.ndarray, random_state: int | None = None) -> None:
        self.weights = weights

    def choose(self, view: GameView) -> Move:
        return view.legal_moves[0]


def test_fresh_bot_shares_parameters_and_reseeds_game_state() -> None:
    weights = np.arange(3.0)
    prototype = WeightsBot(weights=weights)
    copy = fresh(prototype, 5)
    assert copy is not prototype and isinstance(copy, WeightsBot)
    assert copy.weights is weights

    reseeded = fresh(RandomBot(random_state=9), 1)
    assert isinstance(reseeded, RandomBot)
    assert reseeded._random.random() == Random(1).random()


def test_fresh_rejects_bots_that_cannot_be_rebuilt() -> None:
    class Unseeded(ThresholdBot):
        def __init__(self) -> None:
            super().__init__(threshold=30)

    class Unstored(ThresholdBot):
        def __init__(self, *, limit: int, random_state: int | None = None) -> None:
            super().__init__(threshold=limit)

    class Variadic(ThresholdBot):
        def __init__(self, *args: int) -> None:
            super().__init__(threshold=args[0])

    class Positional(ThresholdBot):
        def __init__(self, threshold: int, *, random_state: int | None = None) -> None:
            super().__init__(threshold=threshold)

    with pytest.raises(TypeError, match=r"store its parameter 'limit' as self\.limit"):
        fresh(Unstored(limit=3), 1)
    with pytest.raises(TypeError, match=r'must name each parameter, not take \*args'):
        fresh(Variadic(3), 1)
    with pytest.raises(TypeError, match='must accept random_state'):
        fresh(Unseeded(), 1)
    with pytest.raises(TypeError, match="'threshold' as a keyword-only argument"):
        fresh(Positional(3), 1)
    with pytest.raises(TypeError, match='bot factory'):
        play_tournament(
            {'a': Unstored(limit=3), 'b': ThresholdBot(threshold=30)}, games=1
        )
    assert repr(Unstored(limit=3)).startswith('<')


def test_threshold_must_not_be_negative() -> None:
    with pytest.raises(ValueError, match='threshold'):
        ThresholdBot(threshold=-1)


def test_rollouts_target_self_with_flip_three_when_the_remaining_cards_are_safe() -> (
    None
):
    # Seat 1 holds a 7 and the unseen cards are 8, 9, and 10 in some order, so
    # flipping three for itself is worth more than giving the cards to seat 0.
    view = flip_three_for_seat_one(number(8), number(9), number(10))
    best = rollouts.best_move(view, ThresholdBot(threshold=0), samples=5, rng=Random(0))
    assert best == Target(1)


def test_rollouts_target_an_opponent_who_would_bust() -> None:
    view = flip_three_for_seat_one(*[number(4)] * 6)
    best = rollouts.best_move(view, ThresholdBot(threshold=0), samples=5, rng=Random(0))
    assert best == Target(0)


def test_rollouts_evaluate_hit_or_stay_decisions() -> None:
    # Every unseen card duplicates the 7 already held, so hitting always busts.
    game = Game(
        2, deck=Deck.stacked([number(7), number(1), number(7), number(7), number(7)])
    )
    assert game.decision == HitOrStay(1, True)
    view = game.view(1)
    assert (
        rollouts.best_move(view, ThresholdBot(threshold=0), samples=3, rng=Random(0))
        == Stay()
    )


def test_rollouts_leave_the_view_unchanged() -> None:
    view = flip_three_for_seat_one(number(8), number(9), number(10))
    before = (view.state.mark(), [list(p.cards) for p in view.players], view.discard)
    rollouts.best_move(view, ThresholdBot(threshold=0), samples=3, rng=Random(0))
    assert (view.state.mark(), [list(p.cards) for p in view.players], view.discard) == (
        before
    )


def test_rollouts_need_at_least_one_sample() -> None:
    with pytest.raises(ValueError, match='samples'):
        rollouts.best_move(
            holding_twelve(), ThresholdBot(threshold=0), samples=0, rng=Random(0)
        )


@pytest.mark.parametrize(
    ('unseen', 'expected', 'move'),
    [((5, 3), 4, Stay()), ((5, 3, 3), 16 / 3, Hit())],
    ids=['bust-risk-too-high', 'worth-the-risk'],
)
def test_expected_value_bot_compares_hit_average_with_current_score(
    unseen: tuple[int, ...], expected: float, move: Move
) -> None:
    # Holding a 5: drawing the other 5 busts (0), while a 3 makes 8.
    game = Game(
        2, deck=Deck.stacked([number(5), number(1), *(number(v) for v in unseen)])
    )
    view = game.view(1)
    decision = view.decision
    assert isinstance(decision, HitOrStay)

    assert policies.expected_hit_score(view, decision) == pytest.approx(expected)
    assert ExpectedValueBot().choose(view) == move


@pytest.mark.parametrize(
    ('opponent', 'draws', 'aggression', 'conservativeness', 'move'),
    [
        (10, (5, 3), 19, 0, Stay()),
        (10, (5, 3), 21, 0, Hit()),
        (10, (5, 5), 1000, 0, Stay()),
        (1, (5, 3, 3), 0, 12, Hit()),
        (1, (5, 3, 3), 0, 13, Stay()),
    ],
)
def test_decision_bot_weights_live_lag_and_lead_by_the_odds(
    opponent: int,
    draws: tuple[int, ...],
    aggression: float,
    conservativeness: float,
    move: Move,
) -> None:
    game = Game(
        2,
        deck=Deck.stacked([number(5), number(opponent), *(number(v) for v in draws)]),
        rules=Rules(target_score=50),
    )
    bot = DecisionBot(
        losing_aggression=aggression, winning_conservativeness=conservativeness
    )
    assert bot.choose(game.view(1)) == move


def test_hit_outlook_counts_busts_that_end_the_round() -> None:
    game = Game(2, deck=Deck.stacked([number(1), number(5), number(5), number(3)]))
    game.apply(Stay())
    view = game.view(0)
    decision = view.decision
    assert isinstance(decision, HitOrStay)
    assert policies.hit_outlook(view, decision) == (4, 0.5)


@pytest.mark.parametrize(('draw', 'target'), [(7, 1), (9, 2)])
def test_decision_bot_freezes_itself_if_it_would_stay_or_the_leading_opponent(
    draw: int, target: int
) -> None:
    game = Game(
        3, deck=Deck.stacked([number(7), number(10), number(4), FREEZE, number(draw)])
    )
    game.apply(Hit())
    assert DecisionBot().choose(game.view(1)) == Target(target)


def test_decision_bot_gives_spare_second_chance_to_the_lowest_live_score() -> None:
    game = Game(
        3,
        deck=Deck.stacked([SECOND_CHANCE, number(4), number(10), SECOND_CHANCE]),
    )
    game.apply(Hit())
    assert DecisionBot().choose(game.view(1)) == Target(2)


def test_decision_bot_evaluates_a_small_flip_three_tree_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_sample(view: GameView, rng: Random | None = None) -> Card:
        pytest.fail('a small draw tree should not need sampling')

    monkeypatch.setattr(GameView, 'draw', unexpected_sample)
    view = flip_three_for_seat_one(number(8), number(9), number(10))
    before = view.mark()
    assert DecisionBot().choose(view) == Target(1)
    assert view.mark() == before


def test_decision_bot_bounds_and_repeats_flip_three_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = flip_three_for_seat_one(*(number(i) for i in (1, 2, 3, 5, 6, 8, 9, 10)))
    before = view.mark()
    deal = GameView.deal
    draw = GameView.draw
    exact_draws = 0
    sampled: list[Card] = []

    def count_exact(view: GameView, card: Card) -> None:
        nonlocal exact_draws
        exact_draws += 1
        deal(view, card)

    def track_sample(view: GameView, rng: Random | None = None) -> Card:
        card = draw(view, rng)
        sampled.append(card)
        return card

    monkeypatch.setattr(GameView, 'deal', count_exact)
    monkeypatch.setattr(GameView, 'draw', track_sample)

    assert DecisionBot().choose(view) == Target(1)
    assert exact_draws == 0
    assert len(sampled) == 2 * 64 * 3  # All draws are safe for both targets.
    assert view.mark() == before
    first = sampled.copy()
    sampled.clear()
    assert DecisionBot().choose(view) == Target(1)
    assert sampled == first
    assert view.mark() == before

    # When fewer than 3 cards remain before a reshuffle, exact search still
    # runs and stops cleanly once the 64-draw budget is reached.
    reshuffle_view = flip_three_for_seat_one(number(1))
    reshuffle_view.state.extend(
        reshuffle_view.state.discard,
        [number(i) for i in (2, 3, 5, 6, 8, 9, 10, 11, 12)],
    )
    sampled.clear()
    assert DecisionBot().choose(reshuffle_view) == Target(1)
    assert 0 < exact_draws <= 2 * 64
    assert sampled


def test_decision_bot_flips_for_the_highest_scoring_opponent_when_everyone_would_bust() -> (
    None
):
    game = Game(
        3,
        deck=Deck.stacked(
            [number(7), number(12), number(4), FLIP_THREE, *[number(4)] * 3]
        ),
    )
    game.apply(Hit())
    assert DecisionBot().choose(game.view(1)) == Target(2)


def test_decision_bot_compares_expected_live_scores_before_ranking_opponents() -> None:
    game = Game(
        3,
        deck=Deck.stacked(
            [
                number(2),
                number(6),
                number(3),
                FLIP_THREE,
                number(2),
                number(2),
                number(4),
                number(5),
            ]
        ),
    )
    game.apply(Hit())
    # Flipping for seat 0 leaves it with 0 or 14, each half the time. Its
    # expected score of 7 is the highest rival score, so the bot trails by 5.
    # Flipping for itself always busts, leaving it 6 behind.
    assert DecisionBot().choose(game.view(1)) == Target(0)


@pytest.mark.parametrize(
    ('bonuses', 'expected', 'move'),
    [
        ((0, 0, 0, 0, 0, 0), 4, Stay()),
        ((0, 2, 0, 0, 0, 0), 5, Stay()),
        ((0, 3, 0, 0, 0, 0), 5.5, Hit()),
        ((100, 0, 100, 0, 0, 0), 4, Stay()),
    ],
    ids=['no-bonus', 'bonus-ties', 'bonus-beats-staying', 'other-counts-ignored'],
)
def test_ev_with_bonus_adds_the_bonus_for_the_resulting_card_count_unless_busting(
    bonuses: tuple[float, ...], expected: float, move: Move
) -> None:
    # Holding a 5: drawing the other 5 busts (0, no bonus), while a 3 makes 8
    # with two number cards.
    game = Game(2, deck=Deck.stacked([number(5), number(1), number(5), number(3)]))
    view = game.view(1)
    decision = view.decision
    assert isinstance(decision, HitOrStay)

    assert policies.expected_hit_score(view, decision, bonuses) == pytest.approx(
        expected
    )
    v1, v2, v3, v4, v5, v6 = bonuses
    bot = EVWithBonus(
        value_1=v1, value_2=v2, value_3=v3, value_4=v4, value_5=v5, value_6=v6
    )
    assert bot.choose(view) == move
