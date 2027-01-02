"""Regression tests for persistent tuning studies."""

import numpy as np
import optuna
import pandas as pd
import pytest

from src.ml import tuning


@pytest.fixture
def data():
    return pd.DataFrame({"feature": [1., 2., 3.]}), np.array([1., 2., 3.]), pd.Series(
        ["2019/2020", "2020/2021", "2021/2022"]
    )


@pytest.fixture
def storage(tmp_path):
    return f"sqlite:///{(tmp_path / 'studies.db').as_posix()}"


@pytest.fixture
def scores(monkeypatch):
    calls = []

    def score(params, X, y, folds):
        calls.append(len(folds))
        return 1.0, 10

    monkeypatch.setattr(tuning, "cv_score", score)
    return calls


def test_fresh_runs_do_not_reuse_trials(data, storage, scores):
    first = tuning.tune_xgb(*data, 2, storage=storage, model_version="v1")
    second = tuning.tune_xgb(*data, 2, storage=storage, model_version="v1")
    assert len(scores) == 4
    assert len(optuna.study.get_all_study_summaries(storage)) == 2
    assert first["cv_validation_cycles"] == second["cv_validation_cycles"] == ["2020/2021", "2021/2022"]


def test_resume_continues_only_matching_data_and_version(data, storage, scores):
    tuning.tune_xgb(*data, 1, storage=storage, model_version="v1")
    tuning.tune_xgb(*data, 2, storage=storage, model_version="v1", resume=True)
    assert len(scores) == 2
    X, y, cycles = data
    with pytest.raises(ValueError, match="data or validation"):
        tuning.tune_xgb(X.assign(feature=[4., 5., 6.]), y, cycles, 3, storage=storage, model_version="v1", resume=True)
    with pytest.raises(ValueError, match="data or validation"):
        tuning.tune_xgb(X, y + 1, cycles, 3, storage=storage, model_version="v1", resume=True)
    with pytest.raises(ValueError, match="No tuning study"):
        tuning.tune_xgb(*data, 1, storage=storage, model_version="v2", resume=True)
    tuning.tune_xgb(*data, 1, storage=storage, model_version="v2")
    assert len(optuna.study.get_all_study_summaries(storage)) == 2


def test_no_folds_is_an_error(data, storage):
    X, y, _ = data
    with pytest.raises(ValueError, match="No expanding-window"):
        tuning.tune_xgb(X, y, pd.Series(["2018/2019"] * 3), 1, storage=storage)
