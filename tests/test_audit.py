"""Regression tests for the December 2026 audit."""
from pathlib import Path
import runpy

import numpy as np
import optuna
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import StratifiedKFold

from optuml import AlgorithmBenchmark, Optimizer
from optuml.chemometrics import tanimoto_kernel


@pytest.mark.parametrize("benchmark", [False, True])
def test_custom_splitter_called_once(benchmark):
    class CountingCV(StratifiedKFold):
        calls = 0

        def split(self, *args, **kwargs):
            self.calls += 1
            yield from super().split(*args, **kwargs)

    cv = CountingCV(3, shuffle=True)
    X, y = load_iris(return_X_y=True)
    if benchmark:
        obj = AlgorithmBenchmark("classification", ["GaussianNB", "DecisionTreeClassifier"],
                                 cv=cv, n_trials=2)
    else:
        obj = Optimizer("DecisionTreeClassifier", cv=cv, n_trials=2)
    obj.fit(X, y)
    assert cv.calls == 1
    obj.fit(X, y)
    assert cv.calls == 2


def test_failed_refit_and_algorithm_switch_clear_state():
    X, y = load_iris(return_X_y=True)
    opt = Optimizer("GaussianNB", n_trials=1, cv=2).fit(X, y)
    previous = opt.study_
    with pytest.raises(RuntimeError):
        opt.set_params(scoring="unknown_metric").fit(X, y)
    assert opt.study_ is not previous
    assert not hasattr(opt, "best_score_")
    with pytest.raises(NotFittedError):
        opt.predict(X)
    opt.set_params(scoring=None).fit(X, y).set_params(algorithm="Ridge")
    for attr in ("classes_", "study_", "best_estimator_", "n_trials_completed_"):
        assert not hasattr(opt, attr)


def test_nested_selection_repeats_and_preserves_groups(monkeypatch):
    X, y = load_iris(return_X_y=True)
    groups = np.arange(len(y)) // 2
    seen = []
    original = AlgorithmBenchmark.fit

    def observe(self, X, y, groups=None):
        seen.append(set(groups))
        result = original(self, X, y, groups)
        assert len(result.optimizers_) == 2
        for opt in result.optimizers_.values():
            assert isinstance(opt.study_.sampler, optuna.samplers.RandomSampler)
            for train, test in opt._optimizer._make_cv():
                assert set(groups[train]).isdisjoint(groups[test])
        return result

    monkeypatch.setattr(AlgorithmBenchmark, "fit", observe)
    bench = AlgorithmBenchmark("classification", ["GaussianNB", "DecisionTreeClassifier"],
                               cv=2, n_trials=1, random_state=4, sampler="random",
                               scoring="neg_log_loss")
    scores = bench.nested_score(X, y, 3, groups=groups, n_repeats=2)
    assert scores.shape == (6,) and np.all(scores < 0)
    assert len(seen) == 6 and seen[:3] != seen[3:]
    assert not hasattr(bench, "best_algorithm_")


def test_repeated_optimizer_scores_and_validation():
    X, y = load_iris(return_X_y=True)
    opt = Optimizer("DecisionTreeClassifier", n_trials=2, cv=2, sampler="random", random_state=2)
    scores = opt.nested_score(X, y, outer_cv=3, n_repeats=2)
    assert scores.shape == (6,)
    np.testing.assert_array_equal(scores, clone(opt).nested_score(X, y, 3, n_repeats=2))
    with pytest.raises(ValueError, match="n_repeats"):
        opt.nested_score(X, y, n_repeats=0)
    with pytest.raises(ValueError, match="sampler"):
        Optimizer(sampler="unknown")


def test_tanimoto_values_and_overflow():
    bits = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.uint8)
    expected = [[1, 0, 0], [0, 1, .5], [0, .5, 1]]
    X = np.tile(bits, (1, 256))
    np.testing.assert_allclose(tanimoto_kernel(csr_matrix(X), X), expected)


@pytest.mark.parametrize("name", ["PLSDA", "TanimotoSVC", "TanimotoSVR", "TanimotoKernelRidge"])
def test_chemometrics(name):
    X, y = load_iris(return_X_y=True)
    if name in ("PLSDA", "TanimotoSVC"):
        y = y.astype(str)
    opt = Optimizer(name, n_trials=2, cv=3, random_state=42).fit(X, y)
    assert opt.predict(X).shape == y.shape
    assert np.isfinite(opt.best_score_)
    if name == "PLSDA":
        assert opt.decision_function(X).shape == (150, 3)
        opt.fit(X[:100], y[:100])
        assert opt.decision_function(X).shape == (150,)
    if name == "TanimotoSVC":
        assert opt.predict_proba(X).shape == (150, 3)


def test_missing_pairs_and_failed_timing(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "benchmark"
    plot = runpy.run_path(str(folder / "benchmark-plot.py"))
    assert plot["gain_counts"](np.array([np.nan, 0, 1, -1, np.nan])) == (1, 1, 1, 2)
    run = runpy.run_path(str(folder / "benchmark.py"))["run_algo"]

    def fail(*args):
        raise ValueError("bad input")

    for name in ("score_default", "score_optuml"):
        monkeypatch.setitem(run.__globals__, name, fail)
    row, trials = run("PLSDA", "classification", None, None, None, None, "accuracy")
    assert not trials
    for phase in ("default", "quick", "full"):
        assert row[phase + "_s"] > 0
        assert "bad input" in row[phase + "_error"]
    assert row["time_s"] == row["default_s"] + row["quick_s"] + row["full_s"]
