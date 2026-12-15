import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pytest

from flip_seven_bots.bots import DecisionBot
from flip_seven_bots.tournament import TournamentResult


def test_smoothed_win_margin_uses_best_opponent_and_saturates_blowouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip('optuna')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from bots.training.decision import smoothed_win_margin

    games = pd.DataFrame(
        [
            # Game 1: Decision wins by 20 over best opponent (180 vs 160)
            {'game': 1, 'player': 'Decision', 'score': 180},
            {'game': 1, 'player': 'A', 'score': 160},
            {'game': 1, 'player': 'B', 'score': 120},
            # Game 2: Decision ties best opponent (200 vs 200) -> 0.5
            {'game': 2, 'player': 'Decision', 'score': 200},
            {'game': 2, 'player': 'A', 'score': 200},
            {'game': 2, 'player': 'B', 'score': 150},
            # Game 3: Extreme blowout loss (-20000 margin) stays finite near 0
            {'game': 3, 'player': 'Decision', 'score': 0},
            {'game': 3, 'player': 'A', 'score': 20000},
            {'game': 3, 'player': 'B', 'score': 100},
        ]
    )
    estimate = smoothed_win_margin(games, 'Decision', scale=20.0)
    expected = (1 / (1 + 2.718281828459045**-1) + 0.5 + 0.0) / 3
    assert estimate.value == pytest.approx(expected)
    assert estimate.low < estimate.value < estimate.high


def test_paired_win_rate_difference_splits_shared_first_place_ties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip('optuna')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from bots.training.decision import paired_win_rate_difference

    games = pd.DataFrame(
        [
            # Game 1: Finalist wins outright (+1)
            {'game': 1, 'player': 'Baseline', 'place': 2},
            {'game': 1, 'player': 'Finalist 1', 'place': 1},
            {'game': 1, 'player': 'Finalist 2', 'place': 3},
            # Game 2: Finalist 1 and Finalist 2 tie for 1st (+0.5 vs Baseline)
            {'game': 2, 'player': 'Baseline', 'place': 3},
            {'game': 2, 'player': 'Finalist 1', 'place': 1},
            {'game': 2, 'player': 'Finalist 2', 'place': 1},
            # Game 3: Baseline and Finalist 1 tie for 1st (0.0 diff)
            {'game': 3, 'player': 'Baseline', 'place': 1},
            {'game': 3, 'player': 'Finalist 1', 'place': 1},
            {'game': 3, 'player': 'Finalist 2', 'place': 3},
        ]
    )
    estimate = paired_win_rate_difference(
        games, 'Finalist 1', 'Baseline', confidence=0.95
    )
    assert estimate.value == pytest.approx(0.5)
    assert estimate.low < estimate.value < estimate.high


def test_finalist_tournament_uses_adjusted_differences_against_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip('optuna')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from bots.training import decision

    finalists = ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))
    calls = []

    def tournament(
        bots: Mapping[str, DecisionBot], **kwargs: object
    ) -> TournamentResult:
        calls.append(kwargs)
        assert tuple(bots) == ('Baseline', 'Finalist 1', 'Finalist 2', 'Finalist 3')
        assert [
            (bot.losing_aggression, bot.winning_conservativeness)
            for bot in bots.values()
        ] == [(0.0, 0.0), *finalists]
        # 25 games: Finalist 1 wins 2 (not significant), Finalist 2 wins 10,
        # Finalist 3 wins 13, Baseline wins 0.
        winners = ['Finalist 1'] * 2 + ['Finalist 2'] * 10 + ['Finalist 3'] * 13
        rows = [
            {
                'game': game,
                'player': name,
                'place': 1 if name == winner else 2,
            }
            for game, winner in enumerate(winners, 1)
            for name in bots
        ]
        return TournamentResult(pd.DataFrame(rows), pd.DataFrame(), pd.DataFrame())

    monkeypatch.setattr(decision, 'run_tournament', tournament)
    options = decision.TrainingOptions(
        validation_games=25, validation_random_state=8, quiet=True
    )
    assert decision._validate_finalists(finalists, options) == finalists[2]
    [call] = calls
    assert call['confidence'] == pytest.approx(1 - 0.05 / 3)
    assert (call['games'], call['random_state'], call['progress']) == (25, 8, False)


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
    assert 'Validation skipped: no distinct nonbaseline finalists.' in first.stdout
    assert 'losing_aggression = 0.0\nwinning_conservativeness = 0.0' in first.stdout
    search = first.stderr
    assert 'Search trial 1/1:' in search and '8/8' in search
    assert 'Search trial 1/1 finished: smoothed win margin ' in search
    assert 'Trial 0 finished' not in search
    assert '6/6' not in search

    study = optuna.load_study(study_name='decision', storage=f'sqlite:///{storage}')
    study.tell(study.ask(), state=optuna.trial.TrialState.FAIL)
    resumed = subprocess.run(
        [*command, '--trials', '2', '--search-games', '8'],
        check=True,
        capture_output=True,
        text=True,
    )
    assert 'Search trial 2/2:' in resumed.stderr
    assert 'Search trial 2/2 finished: smoothed win margin ' in resumed.stderr
    assert 'Trial 2 finished' not in resumed.stderr
    assert '6/6' in resumed.stderr
    assert (
        'Validation (6 games; 95.00% Bonferroni-adjusted split-tie win-rate intervals'
        in resumed.stdout
    )
    assert 'Finalist 1 vs. baseline:' in resumed.stdout
    completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    baseline, candidate = completed
    assert baseline.params == {
        'losing_aggression': 0.0,
        'winning_conservativeness': 0.0,
    }
    assert all(0 <= value <= 100 for value in candidate.params.values())
    for trial in completed:
        assert (
            trial.user_attrs['smoothed_win_margin_low']
            <= trial.value
            <= trial.user_attrs['smoothed_win_margin_high']
        )
        assert 0.0 <= trial.user_attrs['split_tie_win_rate'] <= 1.0

    mismatch = subprocess.run(
        [*command, '--trials', '2', '--search-games', '9'],
        check=False,
        capture_output=True,
        text=True,
    )
    assert mismatch.returncode == 2
    assert 'search settings differ from the saved study' in mismatch.stderr
