import math
from pathlib import Path
from random import Random

import pytest

from flip_seven_bots.bots import BotSpec, DecisionBot, ReinforcementBot, resolve
from flip_seven_bots.bots.reinforcement import (
    FEATURE_NAMES,
    NUM_FEATURES,
    GameTask,
    action_values,
    evaluate_state,
    explore,
    extract_features,
    extract_features_for_seats,
    hit_or_stay_values,
    play_game_task,
    sigmoid,
    target_values,
)
from flip_seven_bots.game import (
    MAX_PLAYERS_PER_GAME,
    MIN_PLAYERS_PER_GAME,
    Card,
    CardType,
    ChooseCard,
    ChooseTarget,
    Deck,
    FlipSevenBonus,
    Game,
    GameView,
    Hit,
    HitOrStay,
    PlayerStatus,
    Rules,
    Stay,
    TakeBonus,
    Target,
    VengeanceRules,
)

FLIP_THREE = Card(CardType.FLIP_THREE)
FREEZE = Card(CardType.FREEZE)
SECOND_CHANCE = Card(CardType.SECOND_CHANCE)
SIZES = range(MIN_PLAYERS_PER_GAME, MAX_PLAYERS_PER_GAME + 1)


def number(value: int) -> Card:
    return Card(CardType.NUMBER, value)


def bot_with(**weights: float) -> ReinforcementBot:
    """A bot using the named features' weights at every table size."""
    unknown = weights.keys() - set(FEATURE_NAMES)
    assert not unknown
    vector = tuple(weights.get(name, 0.0) for name in FEATURE_NAMES)
    return ReinforcementBot.from_weights([vector] * len(SIZES))


def feature(view: GameView, name: str, seat: int | None = None) -> float:
    features = extract_features(view, view.seat if seat is None else seat)
    return features[FEATURE_NAMES.index(name)]


def set_totals(view: GameView, *totals: int) -> None:
    for player, total in zip(view.players, totals):
        view.state.set(player, 'total_score', total)


def test_weights_must_have_one_finite_number_per_feature() -> None:
    zeros = (0.0,) * NUM_FEATURES
    from_lists: dict[str, object] = {f'weights_{n}': list(zeros) for n in SIZES}
    assert ReinforcementBot(**from_lists).weights_4 == zeros  # type: ignore[arg-type]
    for bad in (
        zeros[:-1],
        (*zeros, 0.0),
        'a' * NUM_FEATURES,
        (*zeros[:-1], True),
        (*zeros[:-1], math.nan),
        (*zeros[:-1], math.inf),
        (*zeros[:-1], -math.inf),
    ):
        params: dict[str, object] = {f'weights_{n}': zeros for n in SIZES}
        params['weights_7'] = bad
        with pytest.raises(ValueError, match='weights_7'):
            ReinforcementBot(**params)  # type: ignore[arg-type]


def test_one_weight_vector_is_needed_per_table_size() -> None:
    with pytest.raises(ValueError, match='table sizes'):
        ReinforcementBot.from_weights([(0.0,) * NUM_FEATURES] * 3)


def test_weights_are_chosen_by_table_size() -> None:
    bot = ReinforcementBot.from_weights(
        [(float(n),) + (0.0,) * (NUM_FEATURES - 1) for n in SIZES]
    )
    for n in SIZES:
        assert bot.weights_for(n)[0] == n
    for n in (MIN_PLAYERS_PER_GAME - 1, MAX_PLAYERS_PER_GAME + 1):
        with pytest.raises(ValueError, match='no weights'):
            bot.weights_for(n)


def test_bot_spec_round_trip_uses_toml_only(tmp_path: Path) -> None:
    bot = bot_with(over_target_status=1.5)
    spec = BotSpec.from_bot(bot, name='Test Reinforcement')
    path = tmp_path / 'test-reinforcement.toml'
    spec.dump(path)
    assert list(tmp_path.iterdir()) == [path]
    assert 'kind = "reinforcement"' in path.read_text()
    loaded = resolve(str(path))
    assert loaded.bot_type is ReinforcementBot
    assert loaded.params == spec.params


def test_preset_loads() -> None:
    spec = resolve('reinforcement')
    assert spec.bot_type is ReinforcementBot
    assert set(spec.params) == {f'weights_{n}' for n in SIZES}


def test_sigmoid_is_stable_and_symmetric() -> None:
    assert sigmoid(0.0) == 0.5
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == 0.0
    assert sigmoid(2.0) + sigmoid(-2.0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ('winners', 'seat', 'value'),
    [((0,), 0, 1.0), ((0,), 1, 0.0), ((0, 1), 0, 0.5), ((0, 1), 2, 0.0)],
)
def test_finished_games_are_valued_exactly_whatever_the_weights(
    winners: tuple[int, ...], seat: int, value: float
) -> None:
    rules = Rules()
    state = rules.new_state(3, draw_pile=[number(1)] * 10)
    state.set(state, 'winners', winners)
    view = GameView(state, rules, seat)
    assert evaluate_state(view, seat, (5.0,) * NUM_FEATURES) == value
    assert evaluate_state(view, seat, (-5.0,) * NUM_FEATURES) == value


def test_untrained_bot_values_states_at_one_half_and_breaks_ties_to_stay() -> None:
    game = Game(2, deck=Deck.stacked([number(7), number(4), number(3)]))
    view = game.view(1)
    bot = ReinforcementBot.zero()
    weights = bot.weights_for(2)
    assert evaluate_state(view, 1, weights) == 0.5
    decision = view.decision
    assert isinstance(decision, HitOrStay)
    assert hit_or_stay_values(view, decision, weights) == (0.5, 0.5)
    assert bot.choose(view) == Stay()


def test_features_describe_a_mid_round_state() -> None:
    # Seat 1 holds 7; seat 0 holds 4; seat 2 holds 2.
    game = Game(
        3,
        deck=Deck.stacked(
            [number(7), number(2), number(4), SECOND_CHANCE, number(2), number(7)]
        ),
    )
    view = game.view(1)
    assert view.decision is not None
    names = dict(zip(FEATURE_NAMES, extract_features(view, 1)))
    assert names['bias'] == 1.0
    assert names['lead_margin'] == pytest.approx((7 - 4) / 200)
    assert names['field_margin'] == pytest.approx((7 - 3) / 200)
    assert names['my_second_chance'] == 0.0
    assert names['my_raw_continuation'] == pytest.approx((2 / 3) ** 2)

    game.apply(Hit())
    view = game.view(2)
    assert feature(view, 'my_second_chance', 1) == 1.0
    assert feature(view, 'opp_second_chance', 2) > 0.0
    assert feature(view, 'opp_second_chance', 1) == 0.0


def test_between_rounds_every_in_round_feature_is_zero() -> None:
    game = Game(2, deck=Deck.stacked([number(7), number(4), number(1), number(2)]))
    view = game.view(1)
    before = extract_features(view, 1)
    view.apply(Stay())
    view.apply(Stay())
    assert view.round_number == 2
    assert view.card_for is not None
    assert all(not player.cards for player in view.players)
    boundary = extract_features(view, 1)
    assert boundary[:5] == before[:5]
    assert boundary[5:] == (0.0,) * 10


def test_continuation_features_handle_a_reshuffle_and_a_shield() -> None:
    game = Game(2, deck=Deck.stacked([number(5), number(8)]))
    view = game.view(1)
    view.state.extend(
        view.me.cards,
        [number(1), number(2), number(3), SECOND_CHANCE, Card(CardType.MULTIPLY, 2)],
    )
    view.state.extend(
        view.state.discard,
        [number(5), number(5), number(12), Card(CardType.ADD, 6), FREEZE],
    )
    assert view.cards_remaining == 0
    features = extract_features(view, 1)
    assert features[5:12] == pytest.approx((0.6**2, 1.0, 0.5, 0.0, 1.0, 0.11, 28 / 60))


def test_features_and_value_are_finite_in_extreme_brutal_states_and_weights() -> None:
    game = Game(3, random_state=5, rules=VengeanceRules(brutal=True))
    view = game.view(1)
    set_totals(view, -40_000, -100, -25_000)
    features = extract_features(view, 1)
    assert len(features) == NUM_FEATURES
    assert all(map(math.isfinite, features))
    assert features[1] == features[2] == 1.5
    for weight in (1e308, -1e308):
        value = evaluate_state(view, 1, (weight,) * NUM_FEATURES)
        assert 0.0 <= value <= 1.0
    mixed_extreme = (1e308, -1e308) + (0.0,) * (NUM_FEATURES - 2)
    assert 0.0 <= evaluate_state(view, 1, mixed_extreme) <= 1.0


def test_empty_draw_pile_keeps_features_finite_and_rejects_hit_lookahead() -> None:
    rules = Rules()
    state = rules.new_state(2, draw_pile=[])
    view = GameView(state, rules, 0)
    assert view.next_cards() == ()
    for seat in (0, 1):
        features = extract_features(view, seat)
        assert len(features) == NUM_FEATURES
        assert all(math.isfinite(f) for f in features)
    decision = HitOrStay(0, can_stay=True)
    state.set_waiting(decision)
    with pytest.raises(ValueError, match='no cards are available to draw'):
        hit_or_stay_values(view, decision, (0.0,) * NUM_FEATURES)


@pytest.mark.parametrize('mode', ['base', 'vengeance', 'brutal'])
@pytest.mark.parametrize('player_count', [MIN_PLAYERS_PER_GAME, MAX_PLAYERS_PER_GAME])
def test_features_are_finite_throughout_random_games(
    mode: str, player_count: int
) -> None:
    rules = (
        Rules(target_score=60)
        if mode == 'base'
        else VengeanceRules(target_score=60, brutal=mode == 'brutal')
    )
    rng = Random(7)
    game = Game(player_count, random_state=3, rules=rules)
    steps = 0
    while not game.is_finished:
        steps += 1
        assert steps < 5000
        player = game.current_player
        assert player is not None
        view = game.view(player)
        for seat in range(player_count):
            features = extract_features(view, seat)
            assert len(features) == NUM_FEATURES
            assert all(math.isfinite(f) for f in features)
            assert 0.0 < evaluate_state(view, seat, (0.3,) * NUM_FEATURES) < 1.0
        game.apply(rng.choice(game.legal_moves))


def test_over_target_status_marks_the_sudden_death_cliff() -> None:
    game = Game(3, deck=Deck.stacked([number(2)] * 3 + [number(1)] * 5))
    view = game.view(0)
    cases = [
        ((100, 150, 150), 0.0),
        ((198, 150, 150), 1.0),
        ((198, 198, 150), 0.25),
        ((150, 198, 150), -1.0),
        ((150, 150, 150), 0.0),
    ]
    for totals, expected in cases:
        set_totals(view, *totals)
        assert feature(view, 'over_target_status', 0) == expected


def test_trailing_a_stayed_leader_past_the_target_means_hitting() -> None:
    view = Game(
        2, deck=Deck.stacked([number(2), number(10), number(5), number(12)])
    ).view(1)
    view.state.set(view.players[0], 'status', PlayerStatus.STAYED)
    set_totals(view, 195, 196)
    assert bot_with(over_target_status=10.0).choose(view) == Hit()


def test_leading_everyone_past_the_target_means_staying() -> None:
    view = Game(
        2, deck=Deck.stacked([number(10), number(2), number(5), number(12)])
    ).view(1)
    view.state.set(view.players[0], 'status', PlayerStatus.STAYED)
    set_totals(view, 190, 195)
    assert bot_with(bias=1.0, lead_margin=-5.0).choose(view) == Stay()


def test_hit_counts_draw_copies_and_resolves_a_forced_self_freeze() -> None:
    game = Game(
        2, deck=Deck.stacked([number(12), number(5), FREEZE, number(12), number(12)])
    )
    view = game.view(1)
    view.state.set(view.players[0], 'status', PlayerStatus.STAYED)
    set_totals(view, 199, 193)
    decision = view.decision
    assert isinstance(decision, HitOrStay)
    values = hit_or_stay_values(view, decision, ReinforcementBot.zero().weights_for(2))
    assert values == pytest.approx((1.0 / 3, 1.0))


def test_hit_is_forced_when_staying_is_illegal() -> None:
    view = Game(2, deck=Deck.stacked([number(3), number(4), number(5)])).view(1)
    view.state.set_waiting(HitOrStay(1, can_stay=False))
    assert bot_with(bias=0.0, lead_margin=-100.0).choose(view) == Hit()


def flip_three_for_seat_one(*rest: Card) -> GameView:
    game = Game(2, deck=Deck.stacked([number(7), number(4), FLIP_THREE, *rest]))
    game.apply(Hit())
    return game.view(1)


def test_choosing_leaves_the_view_unchanged() -> None:
    view = flip_three_for_seat_one(number(8), number(9), number(10))
    before = view.mark()
    bot_with(lead_margin=3.0).choose(view)
    assert view.mark() == before


def test_freeze_targets_the_race_leader_not_a_distant_straggler() -> None:
    game = Game(
        3,
        deck=Deck.stacked(
            [number(5), number(2), number(2), FREEZE, number(2), number(3), number(4)]
        ),
    )
    game.apply(Hit())
    for pair, expected in (((150, 30), 0), ((30, 150), 2)):
        view = game.view(1)
        set_totals(view, pair[0], 100, pair[1])
        assert bot_with(opp_active_continuation=-5.0).choose(view) == Target(expected)


def test_spare_second_chance_goes_to_a_distant_straggler_not_the_race_leader() -> None:
    game = Game(
        3,
        deck=Deck.stacked(
            [SECOND_CHANCE, number(2), number(2), SECOND_CHANCE, number(3), number(4)]
        ),
    )
    game.apply(Hit())
    for pair, expected in (((150, 30), 2), ((30, 150), 0)):
        view = game.view(1)
        set_totals(view, pair[0], 100, pair[1])
        assert bot_with(opp_second_chance=-5.0).choose(view) == Target(expected)


def test_freeze_targets_itself_to_bank_a_large_unbanked_score() -> None:
    game = Game(
        3,
        deck=Deck.stacked(
            [number(12), number(2), number(2), FREEZE, number(1), number(3), number(4)]
        ),
    )
    game.apply(Hit())
    view = game.view(1)
    assert view.decision == ChooseTarget(1, FREEZE, (0, 1, 2))
    assert bot_with(my_unbanked_exposure=-3.0).choose(view) == Target(1)
    assert bot_with(my_unbanked_exposure=3.0).choose(view) != Target(1)


def test_flip_three_resolves_duplicate_second_chance_on_the_third_draw() -> None:
    game = Game(
        3,
        deck=Deck.stacked(
            [
                number(5),
                number(2),
                number(2),
                FLIP_THREE,
                SECOND_CHANCE,
                number(8),
                SECOND_CHANCE,
            ]
        ),
    )
    game.apply(Hit())
    view = game.view(1)
    set_totals(view, 150, 100, 30)
    bot = bot_with(opp_second_chance=-5.0)
    decision = view.decision
    assert isinstance(decision, ChooseTarget)
    values = target_values(view, decision, bot.weights_for(3))
    assert values is not None
    # Flipping on seat 1 draws [SC, 8, duplicate SC] and gives the spare SC to
    # straggler seat 2 rather than leader seat 0, leaving opp_second_chance low.
    with view.trial():
        view.apply(Target(1))
        view.deal(SECOND_CHANCE)
        view.deal(number(8))
        view.deal(SECOND_CHANCE)
        assert isinstance(view.decision, ChooseTarget)
        view.apply(Target(2))
        expected = evaluate_state(view, 1, bot.weights_for(3))
    assert values[1] == pytest.approx(expected)


def test_flip_three_samples_repeatably_when_the_branches_are_too_many(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = flip_three_for_seat_one(*(number(i) for i in (1, 2, 3, 5, 6, 8, 9, 10)))
    before = view.mark()
    draw = GameView.draw
    sampled: list[Card] = []

    def track(view: GameView, rng: Random | None = None) -> Card:
        card = draw(view, rng)
        sampled.append(card)
        return card

    monkeypatch.setattr(GameView, 'draw', track)
    bot = bot_with(lead_margin=5.0)
    assert bot.choose(view) == Target(1)
    assert sampled
    assert view.mark() == before
    first = sampled.copy()
    sampled.clear()
    assert bot.choose(view) == Target(1)
    assert sampled == first


def test_brutal_flip_seven_is_valued_after_taking_the_bonus() -> None:
    game = Game(
        2,
        rules=VengeanceRules(brutal=True),
        deck=Deck.stacked([number(i) for i in range(1, 9)]),
    )
    game.apply(Hit())
    game.apply(Stay())
    for _ in range(4):
        game.apply(Hit())
    decision = game.decision
    assert isinstance(decision, HitOrStay)
    assert decision.player == 1
    view = game.view(1)
    weights = bot_with(lead_margin=5.0).weights_for(2)
    with view.trial():
        view.apply(Hit())
        view.deal(number(8))
        assert isinstance(view.decision, FlipSevenBonus)
        view.apply(TakeBonus())
        expected = evaluate_state(view, 1, weights)
    hit, stay = hit_or_stay_values(view, decision, weights)
    assert hit == expected
    assert hit > stay


def test_action_values_cover_the_decisions_the_model_scores() -> None:
    weights = bot_with(lead_margin=5.0).weights_for(2)
    view = flip_three_for_seat_one(number(8), number(9), number(10))
    decision = view.decision
    assert isinstance(decision, ChooseTarget)
    values = action_values(view, decision, weights)
    assert values is not None
    assert len(values) == len(decision.moves)
    assert values[1] > values[0]

    forced = HitOrStay(1, can_stay=False)
    view.state.set_waiting(forced)
    assert len(action_values(view, forced, weights) or ()) == 1


@pytest.mark.parametrize('kind', [CardType.FLIP_FOUR, CardType.SWAP, CardType.STEAL])
def test_variant_moves_use_decision_bot_fallbacks(kind: CardType) -> None:
    game = Game(
        3,
        rules=VengeanceRules(),
        deck=Deck.stacked(
            [number(5), number(3), number(2), Card(kind), *[number(6)] * 6]
        ),
    )
    game.apply(Hit())
    view = game.view(1)
    bot = bot_with(lead_margin=5.0)
    if isinstance(view.decision, ChooseTarget):
        assert target_values(view, view.decision, bot.weights_for(3)) is None
    else:
        assert isinstance(view.decision, ChooseCard)
    assert bot.choose(view) == DecisionBot().choose(view)


def test_multi_seat_features_and_rollout_task_are_deterministic() -> None:
    spec = resolve('reinforcement')
    opponent = resolve('threshold-20')
    task = GameTask(
        factories=(spec, opponent, spec),
        bot_random_states=(1, 2, 3),
        learners=(0, 2),
        tau=0.05,
        game_random_state=11,
        rules=Rules(target_score=45),
    )
    first = play_game_task(task)
    second = play_game_task(task)
    assert first == second
    assert set(first.states) == {0, 2}

    game = Game(3, random_state=7)
    batch = extract_features_for_seats(game.state, game.rules, (0, 1, 2))
    assert batch == [extract_features(game.view(seat), seat) for seat in range(3)]
    assert extract_features_for_seats(game.state, game.rules, ()) == []

    rng = Random(4)
    view = game.view(game.current_player or 0)
    assert explore(view, ReinforcementBot.zero(), 0.05, rng) in game.legal_moves
