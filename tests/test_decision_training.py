import subprocess
import sys
from pathlib import Path

import pytest


def test_training_can_be_called_with_typed_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip('optuna')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    monkeypatch.setattr(sys, 'argv', ['caller', '--unrelated-option'])
    from bots.training.decision import (
        TrainingConfigurationError,
        TrainingOptions,
        train,
    )

    assert train(
        TrainingOptions(
            storage=tmp_path / 'decision.sqlite3',
            trials=1,
            search_games=8,
            validation_games=6,
            jobs=1,
            quiet=True,
        )
    ) == (0.0, 0.0)
    stderr = capsys.readouterr().err
    assert 'Search trial' not in stderr and 'Tournament:' not in stderr
    with pytest.raises(TrainingConfigurationError, match='different random states'):
        train(TrainingOptions(random_state=42, validation_random_state=42))


def test_training_persists_trials_and_resumes_with_the_same_search_protocol(
    tmp_path: Path,
) -> None:
    optuna = pytest.importorskip('optuna')
    script = Path(__file__).resolve().parents[1] / 'bots/training/decision.py'
    storage = tmp_path / 'decision.sqlite3'
    command = [
        sys.executable,
        str(script),
        '--storage',
        str(storage),
        '--validation-games',
        '6',
        '--jobs',
        '1',
    ]
    first = subprocess.run(
        [*command, '--trials', '1', '--search-games', '8'],
        check=True,
        capture_output=True,
        text=True,
    )
    assert 'Validation (6 games per candidate' in first.stdout
    assert 'losing_aggression = 0.0\nwinning_conservativeness = 0.0' in first.stdout
    search, validation = first.stderr.split('Validation 1/1:')
    assert 'Search trial 1/1:' in search and '8/8' in search
    assert 'Search trial 1/1 finished: rating ' in search
    assert 'Trial 0 finished' not in search
    assert '6/6' in validation

    study = optuna.load_study(study_name='decision', storage=f'sqlite:///{storage}')
    study.tell(study.ask(), state=optuna.trial.TrialState.FAIL)
    resumed = subprocess.run(
        [*command, '--trials', '2', '--search-games', '8'],
        check=True,
        capture_output=True,
        text=True,
    )
    assert 'Search trial 2/2:' in resumed.stderr
    assert 'Search trial 2/2 finished: rating ' in resumed.stderr
    assert 'Trial 2 finished' not in resumed.stderr
    completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    baseline, candidate = completed
    assert baseline.params == {
        'losing_aggression': 0.0,
        'winning_conservativeness': 0.0,
    }
    assert all(0 <= value <= 100 for value in candidate.params.values())
    for trial in completed:
        assert (
            trial.user_attrs['rating_low']
            <= trial.value
            <= trial.user_attrs['rating_high']
        )

    mismatch = subprocess.run(
        [*command, '--trials', '2', '--search-games', '9'],
        check=False,
        capture_output=True,
        text=True,
    )
    assert mismatch.returncode == 2
    assert 'search settings differ from the saved study' in mismatch.stderr
