import tomllib
from pathlib import Path
from pickle import dumps, loads
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flip_seven_bots.bots import (
    BotSpec,
    DecisionBot,
    EVWithBonus,
    ExpectedValueBot,
    RandomBot,
    ReinforcementBot,
    ThresholdBot,
    available,
    kinds,
    resolve,
)
from flip_seven_bots.bots.library import PRESETS
from flip_seven_bots.game import Bot, GameView, Move
from flip_seven_bots.tournament import run_tournament


class NetBot(Bot):
    def __init__(
        self,
        *,
        scale: float,
        layers: tuple[int, ...],
        weights: np.ndarray,
        random_state: int | None = None,
    ) -> None:
        if weights.shape != layers:
            raise ValueError(f'weights must have shape {layers}')
        self.scale = scale
        self.layers = layers
        self.weights = weights

    def choose(self, view: GameView) -> Move:
        return view.legal_moves[0]


@pytest.fixture
def net_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kinds, '_KINDS', dict(kinds._KINDS))
    kinds.register('net', NetBot)


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_saved_scalar_bot_loads_back_with_its_parameters(tmp_path: Path) -> None:
    path = tmp_path / 'nested' / 't27.toml'
    bot = ThresholdBot(threshold=np.int64(27))  # pyright: ignore[reportArgumentType]
    BotSpec.from_bot(bot, name='Threshold 27').dump(path)
    assert 'commit = ' in path.read_text()
    assert not path.with_suffix('.npz').exists()

    loaded = BotSpec.load(path)
    assert loaded.name == 'Threshold 27' and loaded.source == str(path)
    assert loaded.bot_type is ThresholdBot and loaded.params['threshold'] == 27
    assert type(loaded.params['threshold']) is int


def test_saved_array_bot_loads_back_with_dtype_and_name(
    tmp_path: Path, net_kind: None
) -> None:
    weights = np.arange(6, dtype=np.float32).reshape(2, 3)
    path = tmp_path / 'net.toml'
    BotSpec.from_bot(NetBot(scale=2, layers=(2, 3), weights=weights), name='Net').dump(
        path
    )
    assert 'arrays = "net.npz"' in path.read_text()

    loaded = BotSpec.load(path)
    assert loaded.name == 'Net'
    bot = loaded(7)
    assert isinstance(bot, NetBot)
    assert bot.scale == 2.0 and type(bot.scale) is float
    assert bot.layers == (2, 3)
    assert bot.weights.dtype == np.float32
    np.testing.assert_array_equal(bot.weights, weights)


def test_loaded_bot_survives_pickling(tmp_path: Path, net_kind: None) -> None:
    path = tmp_path / 'net.toml'
    BotSpec.from_bot(
        NetBot(scale=1.5, layers=(2,), weights=np.ones(2)), name='Net'
    ).dump(path)
    loaded = loads(dumps(BotSpec.load(path)))
    assert isinstance(loaded, BotSpec)
    bot = loaded(1)
    assert isinstance(bot, NetBot) and bot.weights.tolist() == [1, 1]


def test_hash_covers_both_files(tmp_path: Path, net_kind: None) -> None:
    path = tmp_path / 'net.toml'
    BotSpec.from_bot(
        NetBot(scale=1.0, layers=(2,), weights=np.ones(2)), name='Net'
    ).dump(path)
    first = BotSpec.load(path).sha256
    assert BotSpec.load(path).sha256 == first
    BotSpec.from_bot(
        NetBot(scale=1.0, layers=(2,), weights=np.zeros(2)), name='Net'
    ).dump(path)
    assert BotSpec.load(path).sha256 != first


def test_in_memory_serialization_round_trips_scalar_and_array_bots(
    net_kind: None,
) -> None:
    scalar = BotSpec.from_bot(ThresholdBot(threshold=27), name='Threshold 27')
    text, arrays = scalar.dumps()
    assert arrays is None
    restored = BotSpec.loads(text)
    assert restored.source is None and restored.sha256 is not None
    assert restored.name == scalar.name and restored.params == scalar.params

    weights = np.arange(6, dtype=np.float32).reshape(2, 3)
    original = BotSpec.from_bot(
        NetBot(scale=1.5, layers=(2, 3), weights=weights), name='Net'
    )
    text, arrays = original.dumps(arrays_name='net.npz')
    assert arrays is not None
    assert tomllib.loads(text)['arrays'] == 'net.npz'
    restored = BotSpec.loads(text, arrays, source='memory')
    assert restored.source == 'memory'
    bot = restored(5)
    assert isinstance(bot, NetBot)
    np.testing.assert_array_equal(bot.weights, weights)
    assert bot.weights.dtype == np.float32
    with pytest.raises(ValueError, match='missing arrays data'):
        BotSpec.loads(text)
    with pytest.raises(ValueError, match='unexpected arrays data'):
        BotSpec.loads(scalar.dumps()[0], arrays)


def test_saving_checks_parameter_types_and_constructor_constraints(
    tmp_path: Path,
) -> None:
    path = tmp_path / 'invalid.toml'
    spec = BotSpec(name='Invalid', bot_type=ThresholdBot, params={'threshold': True})
    with pytest.raises(ValueError, match='must be int, not bool'):
        spec.dump(path)
    assert not path.exists()
    spec = BotSpec(name='Invalid', bot_type=ThresholdBot, params={'threshold': -1})
    with pytest.raises(ValueError, match='must not be negative'):
        spec.dump(path)
    assert not path.exists()


def test_dump_requires_a_toml_path(tmp_path: Path) -> None:
    path = tmp_path / 'bot.npz'
    spec = BotSpec.from_bot(ThresholdBot(threshold=1), name='T1')
    with pytest.raises(ValueError, match=r'must end in \.toml'):
        spec.dump(path)
    assert not path.exists()


@pytest.mark.parametrize(
    ('text', 'message'),
    [
        ('kind = "nope"\nname = "x"', "unknown kind 'nope'"),
        ('name = "x"', 'missing kind'),
        ('kind = "random"', 'missing name'),
        ('kind = "random"\nname = "  "', 'name must not be blank'),
        ('kind = "threshold"\nextra = 1', 'unknown keys: extra'),
        ('kind = "threshold"\nname = "x"', 'missing parameters: threshold'),
        (
            'kind = "threshold"\nname = "x"\n[params]\nthreshold = 3\nbonus = 1',
            'unknown parameters: bonus',
        ),
        (
            'kind = "threshold"\nname = "x"\n[params]\nthreshold = 3.5',
            'must be int, not float',
        ),
        (
            'kind = "threshold"\nname = "x"\n[params]\nthreshold = true',
            'must be int, not bool',
        ),
        (
            'kind = "threshold"\nname = "x"\n[params]\nthreshold = -1',
            'must not be negative',
        ),
        ('kind = "random"\nname = "x"\narrays = "x.npz"', 'cannot read arrays file'),
        ('kind = ', 'invalid TOML'),
    ],
    ids=[
        'unknown-kind',
        'no-kind',
        'no-name',
        'blank-name',
        'unknown-key',
        'missing-parameter',
        'unknown-parameter',
        'wrong-type',
        'bool-for-int',
        'refused-value',
        'missing-arrays-file',
        'bad-toml',
    ],
)
def test_invalid_bot_files_are_rejected_with_their_path(
    tmp_path: Path, text: str, message: str
) -> None:
    path = write(tmp_path / 'bad.toml', text)
    with pytest.raises(ValueError, match=message) as error:
        BotSpec.load(path)
    assert str(error.value).startswith(f'{path}: ')


@pytest.mark.parametrize(
    ('arrays', 'layers', 'message'),
    [
        ({}, (2,), 'missing arrays: weights'),
        ({'weights': np.ones(2), 'bias': np.ones(2)}, (2,), 'unknown arrays: bias'),
        ({'weights': np.ones(3)}, (2,), r'weights must have shape \(2,\)'),
        ({'weights': np.ones(2)}, ('2',), 'must be int, not str'),
    ],
    ids=['missing', 'unexpected', 'wrong-shape', 'wrong-tuple-item'],
)
def test_invalid_arrays_are_rejected(
    tmp_path: Path,
    net_kind: None,
    arrays: dict[str, np.ndarray],
    layers: tuple[object, ...],
    message: str,
) -> None:
    np.savez(tmp_path / 'net.npz', allow_pickle=False, **arrays)
    layer_list = ', '.join(repr(layer).replace("'", '"') for layer in layers)
    path = write(
        tmp_path / 'net.toml',
        f'kind = "net"\nname = "Net"\narrays = "net.npz"\n[params]\nscale = 1\n'
        f'layers = [{layer_list}]',
    )
    with pytest.raises(ValueError, match=message) as error:
        BotSpec.load(path)
    assert str(error.value).startswith(f'{path}: ')


def test_array_parameters_require_an_arrays_file(
    tmp_path: Path, net_kind: None
) -> None:
    path = write(
        tmp_path / 'net.toml',
        'kind = "net"\nname = "Net"\n[params]\nscale = 1\nlayers = [2]',
    )
    with pytest.raises(ValueError, match='missing arrays file for weights'):
        BotSpec.load(path)


def test_registration_rejects_unsupported_bots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kinds, '_KINDS', dict(kinds._KINDS))

    class Listed(ThresholdBot):
        def __init__(
            self, *, threshold: int, extra: list[int], random_state: None
        ) -> None:
            super().__init__(threshold=threshold)
            self.extra = extra

    class Unannotated(ThresholdBot):
        def __init__(self, *, threshold, random_state: None) -> None:
            super().__init__(threshold=threshold)

    class Unseeded(ThresholdBot):
        def __init__(self, *, threshold: int) -> None:
            super().__init__(threshold=threshold)

    class Positional(ThresholdBot):
        def __init__(self, threshold: int, *, random_state: None = None) -> None:
            super().__init__(threshold=threshold)

    class Variadic(ThresholdBot):
        def __init__(self, **kwargs: int) -> None:
            super().__init__(**kwargs)

    with pytest.raises(ValueError, match='already registered'):
        kinds.register('threshold', ThresholdBot)
    with pytest.raises(ValueError, match='invalid bot kind'):
        kinds.register('Bad Kind', ThresholdBot)
    with pytest.raises(ValueError, match='unsupported type'):
        kinds.register('listed', Listed)
    with pytest.raises(ValueError, match='unsupported type None'):
        kinds.register('unannotated', Unannotated)
    with pytest.raises(ValueError, match='must name each parameter'):
        kinds.register('variadic', Variadic)
    with pytest.raises(ValueError, match='must accept random_state'):
        kinds.register('unseeded', Unseeded)
    with pytest.raises(ValueError, match="'threshold' as a keyword-only argument"):
        kinds.register('positional', Positional)
    assert 'positional' not in kinds.kinds()


def test_saving_an_unregistered_bot_fails(tmp_path: Path) -> None:
    class Unregistered(ThresholdBot):
        pass

    with pytest.raises(ValueError, match='not a registered bot kind'):
        BotSpec.from_bot(Unregistered(threshold=1), name='Unregistered').dump(
            tmp_path / 'x.toml'
        )


def test_presets_are_listed_in_order_and_match_the_bundled_files() -> None:
    folder = Path(kinds.__file__).parent / 'presets'
    assert {path.stem for path in folder.glob('*.toml')} == set(PRESETS)
    names = {name: resolve(name).name for name in PRESETS}
    assert names == {
        'random': 'Random',
        'threshold-20': 'Threshold 20',
        'threshold-30': 'Threshold 30',
        'threshold-40': 'Threshold 40',
        'expected': 'Expected value',
        'ev-bonus': 'EV With Bonus',
        'decision': 'Decision',
        'reinforcement': 'Reinforcement',
    }


def test_resolve_finds_presets_user_bots_and_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert available() == PRESETS
    BotSpec.from_bot(ThresholdBot(threshold=27), name='Z').dump(
        tmp_path / 'bots' / 'zeta.toml'
    )
    BotSpec.from_bot(ThresholdBot(threshold=12), name='Alpha').dump(
        tmp_path / 'bots' / 'alpha.toml'
    )
    BotSpec.from_bot(ThresholdBot(threshold=5), name='X').dump(
        tmp_path / 'elsewhere' / 'x.toml'
    )
    assert available() == (*PRESETS, 'alpha', 'zeta')

    preset = resolve('threshold-30')
    assert (preset.source, preset.name) == ('threshold-30', 'Threshold 30')
    assert preset.bot_type is ThresholdBot and preset.params['threshold'] == 30

    user = resolve('zeta')
    assert (user.source, user.name) == ('zeta', 'Z')
    assert user.bot_type is ThresholdBot and user.params['threshold'] == 27

    by_path = resolve(' mine = elsewhere/x.toml')
    assert (by_path.source, by_path.name) == ('elsewhere/x.toml', 'mine')
    assert by_path.bot_type is ThresholdBot and by_path.params['threshold'] == 5


def test_resolve_rejects_unknown_blank_and_duplicate_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="unknown bot 'nope'; choose from random,"):
        resolve('nope')
    with pytest.raises(ValueError, match='must not be blank'):
        resolve(' =random')
    with pytest.raises(ValueError, match='x.toml: cannot read'):
        resolve('x.toml')

    BotSpec.from_bot(ThresholdBot(threshold=1), name='Random').dump(
        tmp_path / 'bots' / 'random.toml'
    )
    with pytest.raises(
        ValueError, match=r"'random' is used by both.*bots/random\.toml"
    ):
        available()
    with pytest.raises(ValueError, match="'random' is used by both"):
        resolve('expected')


def preset_params(name: str) -> dict[str, Any]:
    """The ``[params]`` table of a bundled preset, read as plain TOML."""
    path = Path(kinds.__file__).parent / 'presets' / f'{name}.toml'
    return tomllib.loads(path.read_text())['params']


def test_tournament_from_bot_files_matches_one_from_instances() -> None:
    def play(bots: dict[str, Bot | BotSpec]) -> pd.DataFrame:
        return run_tournament(
            bots, games=4, random_state=9, progress=False, jobs=1
        ).games

    from_files = play({name: resolve(name) for name in PRESETS})
    from_instances = play(
        {
            'random': RandomBot(),
            'threshold-20': ThresholdBot(threshold=20),
            'threshold-30': ThresholdBot(threshold=30),
            'threshold-40': ThresholdBot(threshold=40),
            'expected': ExpectedValueBot(),
            # Read the tunable values from the file rather than repeating them.
            'ev-bonus': EVWithBonus(**preset_params('ev-bonus')),
            'decision': DecisionBot(**preset_params('decision')),
            'reinforcement': ReinforcementBot(**preset_params('reinforcement')),
        }
    )
    pd.testing.assert_frame_equal(from_files, from_instances)
