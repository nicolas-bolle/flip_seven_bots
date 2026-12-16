import copy
import math
from collections import Counter
from pathlib import Path
from random import Random
from types import ModuleType

import pytest

from flip_seven_bots.bots import BotSpec, ReinforcementBot, resolve
from flip_seven_bots.bots.reinforcement import NUM_FEATURES
from flip_seven_bots.game import Game, Hit, Rules, Stay

REPOSITORY = Path(__file__).resolve().parents[1]


@pytest.fixture
def training(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip('torch')
    monkeypatch.syspath_prepend(str(REPOSITORY))
    from bots.training import reinforcement

    return reinforcement


def small_options(training: ModuleType, tmp_path: Path, **changes: object):
    settings: dict[str, object] = {
        'checkpoint': tmp_path / 'checkpoint.pt',
        'updates': 2,
        'anneal_updates': 4,
        'games_per_update': 4,
        'snapshot_every': 2,
        'checkpoint_every': 2,
        'jobs': 1,
        'quiet': True,
    }
    return training.TrainingOptions(**{**settings, **changes})


@pytest.mark.parametrize(
    ('terminal', 'td_lambda', 'expected'),
    [
        (0.5, 0.0, [0.9, 0.4, 0.5]),
        (1.0, 0.5, [0.5 * 0.9 + 0.5 * 0.7, 0.7, 1.0]),
        (0.5, 1.0, [0.5, 0.5, 0.5]),
    ],
)
def test_td_lambda_returns(
    training: ModuleType, terminal: float, td_lambda: float, expected: list[float]
) -> None:
    assert training.td_lambda_returns([0.2, 0.9, 0.4], terminal, td_lambda) == (
        pytest.approx(expected)
    )
    assert training.td_lambda_returns([], terminal, td_lambda) == []


def test_target_model_moves_toward_the_model(training: ModuleType) -> None:
    torch = pytest.importorskip('torch')

    model = training.ValueModel()
    target = copy.deepcopy(model)
    with torch.no_grad():
        model.weights += 1.0
    before = target.weights.clone()
    training.update_target(target, model, 0.75)
    assert torch.allclose(target.weights, before + 0.25)


def test_exploration_follows_the_values_as_the_temperature_falls(
    training: ModuleType,
) -> None:
    bot = ReinforcementBot.from_weights([(0.0, 5.0) + (0.0,) * (NUM_FEATURES - 2)] * 9)
    game = Game(3, random_state=1)
    game.apply(Hit())
    view = game.view(game.current_player or 0)
    rng = Random(0)
    cold = {training.explore(view, bot, 1e-6, rng) for _ in range(20)}
    assert cold == {bot.choose(view)}
    hot = {training.explore(view, bot, 100.0, rng) for _ in range(60)}
    assert hot == {Hit(), Stay()}


def test_training_games_record_decision_and_round_boundary_states(
    training: ModuleType,
) -> None:
    bots = [
        ReinforcementBot.zero(),
        resolve('threshold-20')(1),
        ReinforcementBot.zero(),
    ]
    rules = Rules(target_score=60)
    episode = training.play_training_game(
        bots, [0, 2], tau=0.05, random_state=5, rules=rules
    )
    assert episode.table_size == 3
    assert episode.winners
    assert set(episode.states) == {0, 2}
    for states in episode.states.values():
        assert len(states) > 5
        assert all(len(f) == NUM_FEATURES for f in states)
        assert all(math.isfinite(x) for f in states for x in f)
        assert any(not any(f[5:]) for f in states)
    again = training.play_training_game(
        [
            ReinforcementBot.zero(),
            resolve('threshold-20')(1),
            ReinforcementBot.zero(),
        ],
        [0, 2],
        tau=0.05,
        random_state=5,
        rules=rules,
    )
    assert again == episode


def test_batch_targets_are_lambda_returns_of_the_target_model(
    training: ModuleType,
) -> None:
    episode = training.Episode(
        3, (0, 1), {0: [(1.0,) + (0.0,) * 14] * 3, 2: [(1.0,) + (0.0,) * 14] * 2}
    )
    target = training.ValueModel(initial=(0.0,) * NUM_FEATURES)
    features, targets = training.build_batch([episode], target, 1.0)
    assert features.shape == (5, NUM_FEATURES)
    assert targets.tolist() == [0.5, 0.5, 0.5, 0.0, 0.0]
    _, bootstrapped = training.build_batch([episode], target, 0.0)
    assert bootstrapped.tolist() == [0.5, 0.5, 0.5, 0.5, 0.0]


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('updates', 0),
        ('anneal_updates', 0),
        ('games_per_update', 0),
        ('td_lambda', 1.5),
        ('td_lambda', math.nan),
        ('ema_decay', 1.0),
        ('lr', 0.0),
        ('tau_end', math.nan),
        ('players', 1),
        ('players', 11),
        ('init_players', 11),
        ('init', Path('bot.toml')),
        ('init_players', 3),
        ('jobs', 0),
        ('output', Path('bot.pt')),
    ],
)
def test_options_reject_invalid_settings(
    training: ModuleType, name: str, value: object
) -> None:
    with pytest.raises(training.TrainingConfigurationError):
        training.TrainingOptions(**{name: value})


def test_checkpoint_resume_matches_uninterrupted_training(
    training: ModuleType, tmp_path: Path
) -> None:
    checkpoint = tmp_path / 'nested' / 'resume.pt'
    output = tmp_path / 'result.toml'

    first = training.train(small_options(training, tmp_path, checkpoint=checkpoint))
    assert checkpoint.is_file()
    assert len(first) == NUM_FEATURES

    with pytest.raises(
        training.TrainingConfigurationError, match='incompatible.*td_lambda'
    ):
        training.train(
            small_options(
                training, tmp_path, checkpoint=checkpoint, updates=4, td_lambda=0.5
            )
        )
    with pytest.raises(training.TrainingConfigurationError, match='below'):
        training.train(
            small_options(training, tmp_path, checkpoint=checkpoint, updates=1)
        )

    resumed = training.train(
        small_options(
            training, tmp_path, checkpoint=checkpoint, output=output, updates=4
        )
    )
    uninterrupted_path = tmp_path / 'uninterrupted.pt'
    uninterrupted = training.train(
        small_options(training, tmp_path, checkpoint=uninterrupted_path, updates=4)
    )
    assert resumed == uninterrupted
    assert BotSpec.load(output).params['weights_2'] == resumed

    left = training.torch.load(checkpoint, weights_only=True)
    right = training.torch.load(uninterrupted_path, weights_only=True)
    assert left['update'] == right['update'] == 4
    assert left['rng'] == right['rng']
    assert left['archive'] == right['archive']
    for key in ('model', 'target'):
        for param_name in left[key]:
            assert training.torch.equal(left[key][param_name], right[key][param_name])


def test_corrupt_checkpoint_raises_configuration_error(
    training: ModuleType, tmp_path: Path
) -> None:
    corrupt = tmp_path / 'corrupt.pt'
    corrupt.write_bytes(b'not a torch checkpoint')
    with pytest.raises(training.TrainingConfigurationError, match='cannot resume'):
        training.train(small_options(training, tmp_path, checkpoint=corrupt))


def test_parallel_rollouts_match_single_process_training(
    training: ModuleType, tmp_path: Path
) -> None:
    torch = pytest.importorskip('torch')
    single_ckpt = tmp_path / 'single.pt'
    parallel_ckpt = tmp_path / 'parallel.pt'
    single = training.train(
        small_options(training, tmp_path, checkpoint=single_ckpt, updates=2, jobs=1)
    )
    parallel = training.train(
        small_options(training, tmp_path, checkpoint=parallel_ckpt, updates=2, jobs=2)
    )
    assert single == parallel
    left = torch.load(single_ckpt, weights_only=True)
    right = torch.load(parallel_ckpt, weights_only=True)
    assert left['rng'] == right['rng']
    assert left['archive'] == right['archive']
    for key in ('model', 'target'):
        for param_name in left[key]:
            assert torch.equal(left[key][param_name], right[key][param_name])


def test_command_line_prints_params_and_reports_bad_options(
    training: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checkpoint = tmp_path / 'checkpoint.pt'
    common = [
        '--checkpoint', str(checkpoint), '--updates', '1', '--anneal-updates', '2',
        '--games-per-update', '2', '--players', '2', '--jobs', '1', '--quiet',
    ]  # fmt: skip
    training.main(common)
    out = capsys.readouterr().out
    assert '[params]' in out
    assert 'weights_2 = [' in out
    assert 'weights_3' not in out

    with pytest.raises(SystemExit):
        training.main([*common, '--td-lambda', '0.1'])
    assert 'incompatible checkpoint settings' in capsys.readouterr().err


def test_warm_start_seeds_from_the_chosen_size_and_output_keeps_other_sizes(
    training: ModuleType, tmp_path: Path
) -> None:
    bot_file = tmp_path / 'bot.toml'
    seed = tuple(0.01 * i for i in range(NUM_FEATURES))
    untouched = (0.5,) * NUM_FEATURES
    by_size = [untouched] * 9
    by_size[1] = seed
    BotSpec.from_bot(ReinforcementBot.from_weights(by_size), name='Mine').dump(bot_file)
    options = small_options(
        training, tmp_path, init=bot_file, init_players=3, output=bot_file
    )
    assert options.effective_tau_start == training.WARM_TAU_START
    initial = training.initial_weights(options)
    assert initial == seed
    model = training._new_run(options, initial).model
    assert model.export() == pytest.approx(seed)

    trained = training.train(options)
    saved = BotSpec.load(bot_file)
    assert saved.name == 'Mine'
    assert saved.params['weights_2'] == trained
    assert saved.params['weights_3'] == seed
    assert saved.params['weights_10'] == untouched

    with pytest.raises(
        training.TrainingConfigurationError, match='incompatible.*initial_weights'
    ):
        training.train(small_options(training, tmp_path, updates=4))


def test_planned_games_use_the_truncated_league_or_snapshots(
    training: ModuleType, tmp_path: Path
) -> None:
    options = small_options(training, tmp_path, players=5)
    league = [resolve(name) for name in training.LEAGUE[:4]]
    league_names = Counter(spec.name for spec in league)
    zeros = ReinforcementBot.zero()
    learner = BotSpec.from_bot(zeros, name='Learner')
    snapshot = BotSpec.from_bot(zeros, name='Snapshot')
    rng = Random(0)
    mixed = 0
    for snapshots in ([snapshot], []):
        for _ in range(300):
            task = training._plan_league_game(
                rng, options, 0.05, learner, league, snapshots
            )
            others = [
                spec.name
                for seat, spec in enumerate(task.factories)
                if seat not in task.learners
            ]
            assert all(task.factories[seat] is learner for seat in task.learners)
            if len(task.learners) <= 2:
                mixed += 1
                assert Counter(others) <= league_names
                assert len(others) == 5 - len(task.learners)
            elif snapshots:
                assert set(others) <= {'Snapshot'}
            else:
                assert Counter(others).keys() <= league_names.keys()
    assert 0.2 < mixed / 600 < 0.4
