# test_optimizer.py

import inspect

import pytest
import numpy as np
from sklearn.datasets import load_iris, load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, log_loss
from optuml import Optimizer, AlgorithmBenchmark

# Suppress warnings for cleaner test output
import warnings
warnings.filterwarnings('ignore')


def _skip_unless_supported(*algorithms):
    """Skip when an algorithm is missing here.

    Not the same as importing the package: imodels <= 3.0.4 cannot be imported at all
    on scikit-learn >= 1.10, so ``importorskip`` would raise TypeError instead of
    skipping. OptuML's supported list already accounts for that.
    """
    supported = Optimizer._get_supported_algorithms()
    missing = [a for a in algorithms if a not in supported]
    if missing:
        pytest.skip(f"not supported in this environment: {', '.join(missing)}")


@pytest.fixture(scope="module")
def classification_data():
    """Fixture for classification dataset."""
    X, y = load_iris(return_X_y=True)
    return train_test_split(X, y, test_size=0.2, random_state=42)


@pytest.fixture(scope="module")
def classification_data_binary():
    """Fixture for classification dataset."""
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.2, random_state=42)



@pytest.fixture(scope="module")
def regression_data():
    """Fixture for regression dataset."""
    X, y = load_diabetes(return_X_y=True)
    return train_test_split(X, y, test_size=0.2, random_state=42)


def test_optimizer_initialization():
    """Test initialization of the Optimizer with supported and unsupported algorithms."""
    # Test with a supported algorithm
    optimizer = Optimizer(algorithm="SVC")
    assert optimizer.algorithm == "SVC"
    
    # Test with an unsupported algorithm
    with pytest.raises(ValueError):
        optimizer = Optimizer(algorithm="UnsupportedAlgorithm")


def test_optimizer_fit_predict_score_classification(classification_data):
    """Test fitting, predicting, and scoring for a classification task."""
    X_train, X_test, y_train, y_test = classification_data
    optimizer = Optimizer(
        algorithm="RandomForestClassifier",
        n_trials=5,
        random_state=42
    )
    optimizer.fit(X_train, y_train)
    predictions = optimizer.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    score = optimizer.score(X_test, y_test)
    
    assert isinstance(predictions, np.ndarray)
    assert 0 <= accuracy <= 1
    assert accuracy == pytest.approx(score)


def test_optimizer_fit_predict_score_regression(regression_data):
    """Test fitting, predicting, and scoring for a regression task."""
    X_train, X_test, y_train, y_test = regression_data
    optimizer = Optimizer(
        algorithm="RandomForestRegressor",
        n_trials=5,
        random_state=42
    )
    optimizer.fit(X_train, y_train)
    predictions = optimizer.predict(X_test)
    r2 = r2_score(y_test, predictions)
    score = optimizer.score(X_test, y_test)
    
    assert isinstance(predictions, np.ndarray)
    assert -np.inf < r2 <= 1
    assert r2 == pytest.approx(score)


def test_predict_proba_supported_classifier(classification_data):
    """Test predict_proba method on a classifier that supports it."""
    X_train, X_test, y_train, y_test = classification_data
    optimizer = Optimizer(
        algorithm="RandomForestClassifier",
        n_trials=5,
        random_state=42
    )
    optimizer.fit(X_train, y_train)
    proba_predictions = optimizer.predict_proba(X_test)
    
    assert isinstance(proba_predictions, np.ndarray)
    assert proba_predictions.shape == (len(X_test), len(np.unique(y_train)))
    assert np.all(proba_predictions >= 0) and np.all(proba_predictions <= 1)
    assert np.allclose(proba_predictions.sum(axis=1), 1)


def test_predict_proba_supported_classifier_auc(classification_data_binary):
    """Test predict_proba method on a classifier that supports it."""
    X_train, X_test, y_train, y_test = classification_data_binary
    optimizer = Optimizer(
        algorithm="KNeighborsClassifier",
        n_trials=5,
        random_state=42,
        scoring="roc_auc"
    )
    optimizer.fit(X_train, y_train)
    proba_predictions = optimizer.predict_proba(X_test)
    
    assert isinstance(proba_predictions, np.ndarray)
    assert proba_predictions.shape == (len(X_test), len(np.unique(y_train)))
    assert np.all(proba_predictions >= 0) and np.all(proba_predictions <= 1)
    assert np.allclose(proba_predictions.sum(axis=1), 1)



def test_predict_proba_unsupported_estimator(regression_data):
    """Test predict_proba method on an estimator that does not support it."""
    X_train, X_test, y_train, y_test = regression_data
    optimizer = Optimizer(
        algorithm="RandomForestRegressor",
        n_trials=5,
        random_state=42
    )
    optimizer.fit(X_train, y_train)
    
    with pytest.raises(AttributeError):
        optimizer.predict_proba(X_test)


def test_optimizer_best_params_attribute(classification_data):
    """Test that best_params_ attribute is set after fitting."""
    X_train, X_test, y_train, y_test = classification_data
    optimizer = Optimizer(
        algorithm="SVC",
        n_trials=5,
        random_state=42
    )
    optimizer.fit(X_train, y_train)
    
    assert optimizer.best_params_ is not None
    assert isinstance(optimizer.best_params_, dict)
    assert "C" in optimizer.best_params_
    assert "kernel" in optimizer.best_params_
    # gamma is only present when kernel != "linear"
    if optimizer.best_params_["kernel"] != "linear":
        assert "gamma" in optimizer.best_params_


# def test_optimizer_exception_handling(classification_data):
#     """Test that the optimizer raises an exception when all trials fail."""
#     X_train, X_test, y_train, y_test = classification_data

#     # Introduce invalid data to cause a cross-validation failure
#     X_train_invalid = X_train.copy()
#     X_train_invalid[:, 0] = np.nan  # Introduce NaNs

#     optimizer = Optimizer(
#         algorithm="RandomForestClassifier",
#         n_trials=5,
#         random_state=42,
#         verbose=True
#     )

#     with pytest.raises(ValueError):
#         optimizer.fit(X_train_invalid, y_train)


def test_optimizer_with_different_scoring(classification_data):
    """Test optimizer with a custom scoring method."""
    X_train, X_test, y_train, y_test = classification_data
    optimizer = Optimizer(
        algorithm="KNeighborsClassifier",
        n_trials=5,
        scoring="f1_macro",
        random_state=42
    )
    optimizer.fit(X_train, y_train)
    predictions = optimizer.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    assert isinstance(predictions, np.ndarray)
    assert 0 <= accuracy <= 1


def test_optimizer_timeout(classification_data):
    """Test that the optimizer respects the timeout parameter."""
    X_train, X_test, y_train, y_test = classification_data
    timeout, cv_timeout = 5, 10
    optimizer = Optimizer(
        algorithm="RandomForestClassifier",  # cheap trials, so CPU contention cannot prune them all
        n_trials=1000,           # Large number of trials
        timeout=timeout,         # Short study timeout
        cv_timeout=cv_timeout,   # Caps the one in-flight trial that can overrun it
        random_state=42
    )
    optimizer.fit(X_train, y_train)

    # Primary intent: the timeout must stop the study well before all 1000 trials run.
    assert optimizer.n_trials_completed_ < 1000
    # Optuna only checks `timeout` between trials, so one in-flight trial can overrun
    # it - but by at most `cv_timeout`, after which that trial is pruned. The bound is
    # therefore independent of machine speed (slow CI runners used to exceed a fixed
    # 15 s bound when cv_timeout was the 120 s default).
    assert optimizer.study_time_ <= timeout + cv_timeout + 3


def test_optimizer_direction_minimize(regression_data):
    """Test that the optimizer can minimize a metric."""
    X_train, X_test, y_train, y_test = regression_data
    optimizer = Optimizer(
        algorithm="SVR",
        n_trials=5,
        direction="minimize",
        scoring="neg_mean_squared_error",
        random_state=42
    )
    optimizer.fit(X_train, y_train)
    
    # Ensure that best_params_ is set
    assert optimizer.best_params_ is not None
    # Since direction is 'minimize', the best_value should be negative
    # (as neg_mean_squared_error returns negative values)
    # We can check that the best score is less than zero
    assert optimizer.best_estimator_ is not None


def test_optimizer_invalid_cv(classification_data):
    """Test that the optimizer raises an error with invalid cv parameter."""
    X_train, X_test, y_train, y_test = classification_data

    # optimizer = Optimizer(
    #     algorithm="SVC",
    #     n_trials=5,
    #     cv=-1,  # Invalid cv value
    #     random_state=42
    # )

    with pytest.raises(ValueError, match="cv must be at least 2"):
        optimizer = Optimizer(
            algorithm="SVC",
            n_trials=5,
            cv=-1,  # Invalid cv value
            random_state=42
        )


# ---------------------------------------------------------------------------
# New algorithm tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("algorithm", [
    "ExtraTreesClassifier",
    "GradientBoostingClassifier",
    "HistGradientBoostingClassifier",
    "RidgeClassifier",
])
def test_new_classifiers(algorithm, classification_data):
    """Test that newly added classifiers fit, predict, and score correctly."""
    X_train, X_test, y_train, y_test = classification_data
    optimizer = Optimizer(algorithm=algorithm, n_trials=5, random_state=42)
    optimizer.fit(X_train, y_train)
    predictions = optimizer.predict(X_test)
    score = optimizer.score(X_test, y_test)

    assert isinstance(predictions, np.ndarray)
    assert len(predictions) == len(y_test)
    assert 0 <= score <= 1
    assert optimizer.best_params_ is not None
    assert optimizer.best_estimator_ is not None


@pytest.mark.parametrize("algorithm", [
    "ExtraTreesRegressor",
    "GradientBoostingRegressor",
    "HistGradientBoostingRegressor",
    "Ridge",
    "Lasso",
    "ElasticNet",
])
def test_new_regressors(algorithm, regression_data):
    """Test that newly added regressors fit, predict, and score correctly."""
    X_train, X_test, y_train, y_test = regression_data
    optimizer = Optimizer(algorithm=algorithm, n_trials=5, random_state=42)
    optimizer.fit(X_train, y_train)
    predictions = optimizer.predict(X_test)
    score = optimizer.score(X_test, y_test)

    assert isinstance(predictions, np.ndarray)
    assert len(predictions) == len(y_test)
    assert optimizer.best_params_ is not None
    assert optimizer.best_estimator_ is not None


def test_lgbm_classifier(classification_data):
    """Test LGBMClassifier (skipped if lightgbm not installed)."""
    pytest.importorskip("lightgbm")
    X_train, X_test, y_train, y_test = classification_data
    optimizer = Optimizer(algorithm="LGBMClassifier", n_trials=5, random_state=42)
    optimizer.fit(X_train, y_train)
    predictions = optimizer.predict(X_test)
    assert isinstance(predictions, np.ndarray)
    assert 0 <= optimizer.score(X_test, y_test) <= 1


def test_lgbm_regressor(regression_data):
    """Test LGBMRegressor (skipped if lightgbm not installed)."""
    pytest.importorskip("lightgbm")
    X_train, X_test, y_train, y_test = regression_data
    optimizer = Optimizer(algorithm="LGBMRegressor", n_trials=5, random_state=42)
    optimizer.fit(X_train, y_train)
    predictions = optimizer.predict(X_test)
    assert isinstance(predictions, np.ndarray)


def test_extra_trees_predict_proba(classification_data):
    """ExtraTreesClassifier supports predict_proba."""
    X_train, X_test, y_train, y_test = classification_data
    optimizer = Optimizer(algorithm="ExtraTreesClassifier", n_trials=5, random_state=42)
    optimizer.fit(X_train, y_train)
    proba = optimizer.predict_proba(X_test)
    assert proba.shape == (len(X_test), len(np.unique(y_train)))
    assert np.allclose(proba.sum(axis=1), 1)


def test_ridge_classifier_no_predict_proba(classification_data):
    """RidgeClassifier does not support predict_proba."""
    X_train, X_test, y_train, y_test = classification_data
    optimizer = Optimizer(algorithm="RidgeClassifier", n_trials=5, random_state=42)
    optimizer.fit(X_train, y_train)
    with pytest.raises(AttributeError):
        optimizer.predict_proba(X_test)


def test_linear_regression_single_trial(regression_data):
    """LinearRegression should run exactly 1 Optuna trial (no hyperparameters)."""
    X_train, X_test, y_train, y_test = regression_data
    optimizer = Optimizer(
        algorithm="LinearRegression", n_trials=50, random_state=42
    )
    optimizer.fit(X_train, y_train)
    assert optimizer.n_trials_completed_ == 1
    assert optimizer.best_params_ == {}


def test_hist_gradient_boosting_max_depth_none(regression_data):
    """HistGradientBoostingRegressor: max_depth=None must not appear in best_estimator_ params."""
    X_train, X_test, y_train, y_test = regression_data
    optimizer = Optimizer(
        algorithm="HistGradientBoostingRegressor", n_trials=5, random_state=42
    )
    optimizer.fit(X_train, y_train)
    estimator_params = optimizer.best_estimator_.get_params()
    # If max_depth_none was True, max_depth should be None in the final estimator
    assert "max_depth_none" not in estimator_params


# ---------------------------------------------------------------------------
# Pipeline compatibility tests
# ---------------------------------------------------------------------------

def test_pipeline_clone_preserves_params():
    """sklearn.base.clone() must preserve all Optimizer params including cv_timeout."""
    from sklearn.base import clone
    opt = Optimizer(algorithm="SVC", n_trials=5, cv_timeout=60, random_state=7)
    cloned = clone(opt)
    assert cloned.get_params() == opt.get_params()
    assert cloned._optimizer.cv_timeout == opt.cv_timeout
    assert cloned._optimizer.random_state == opt.random_state


def test_pipeline_fit_predict_classification(classification_data):
    """Optimizer fits and predicts correctly when wrapped in a Pipeline."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X_train, X_test, y_train, y_test = classification_data
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("opt", Optimizer(algorithm="GaussianNB", n_trials=3, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    predictions = pipe.predict(X_test)
    score = pipe.score(X_test, y_test)

    assert isinstance(predictions, np.ndarray)
    assert len(predictions) == len(y_test)
    assert 0 <= score <= 1


def test_pipeline_fit_predict_regression(regression_data):
    """Optimizer fits and predicts correctly when wrapped in a Pipeline (regression)."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X_train, X_test, y_train, y_test = regression_data
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("opt", Optimizer(algorithm="Ridge", n_trials=3, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    predictions = pipe.predict(X_test)

    assert isinstance(predictions, np.ndarray)
    assert len(predictions) == len(y_test)


def test_pipeline_set_params():
    """Pipeline.set_params must propagate parameters into the nested Optimizer."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("opt", Optimizer(algorithm="SVC", n_trials=10, random_state=0)),
    ])
    pipe.set_params(opt__n_trials=3, opt__random_state=99)

    assert pipe.named_steps["opt"].n_trials == 3
    assert pipe.named_steps["opt"].random_state == 99
    assert pipe.named_steps["opt"]._optimizer.n_trials == 3
    assert pipe.named_steps["opt"]._optimizer.random_state == 99


def test_cross_val_score_with_optimizer(classification_data):
    """cross_val_score must work with Optimizer (clones estimator internally)."""
    from sklearn.model_selection import cross_val_score

    X_train, X_test, y_train, y_test = classification_data
    X = np.vstack([X_train, X_test])
    y = np.concatenate([y_train, y_test])

    opt = Optimizer(algorithm="GaussianNB", n_trials=3, random_state=42)
    scores = cross_val_score(opt, X, y, cv=2)

    assert len(scores) == 2
    assert all(0 <= s <= 1 for s in scores)


# ---------------------------------------------------------------------------
# AlgorithmBenchmark tests
# ---------------------------------------------------------------------------

_BENCHMARK_CLASSIFIERS = ["GaussianNB", "KNeighborsClassifier"]
_BENCHMARK_REGRESSORS = ["Ridge", "KNeighborsRegressor"]


def test_benchmark_invalid_task():
    with pytest.raises(ValueError, match="task must be"):
        AlgorithmBenchmark(task="clustering")


def test_benchmark_invalid_algorithm():
    with pytest.raises(ValueError, match="Unknown algorithms"):
        AlgorithmBenchmark(task="classification", algorithms=["Ridge"])


def test_benchmark_classification_fit_and_attributes(classification_data):
    """fit() populates all expected attributes for a classification benchmark."""
    X_train, X_test, y_train, y_test = classification_data

    bench = AlgorithmBenchmark(
        task="classification",
        algorithms=_BENCHMARK_CLASSIFIERS,
        n_trials=3,
        random_state=42,
        include_dummy=False,
    )
    bench.fit(X_train, y_train)

    assert hasattr(bench, "results_")
    assert hasattr(bench, "best_algorithm_")
    assert hasattr(bench, "best_score_")
    assert hasattr(bench, "best_estimator_")
    assert hasattr(bench, "best_params_")
    assert hasattr(bench, "optimizers_")

    assert bench.best_algorithm_ in _BENCHMARK_CLASSIFIERS
    assert 0 <= bench.best_score_ <= 1
    assert set(bench.optimizers_.keys()) == set(_BENCHMARK_CLASSIFIERS)
    assert len(bench.results_) == len(_BENCHMARK_CLASSIFIERS)


def test_benchmark_regression_fit_and_attributes(regression_data):
    """fit() populates all expected attributes for a regression benchmark."""
    X_train, X_test, y_train, y_test = regression_data

    bench = AlgorithmBenchmark(
        task="regression",
        algorithms=_BENCHMARK_REGRESSORS,
        n_trials=3,
        random_state=42,
    )
    bench.fit(X_train, y_train)

    assert bench.best_algorithm_ in _BENCHMARK_REGRESSORS
    assert bench.best_estimator_ is not None


def test_benchmark_best_estimator_can_predict(classification_data):
    """best_estimator_ from benchmark can predict on held-out data."""
    X_train, X_test, y_train, y_test = classification_data

    bench = AlgorithmBenchmark(
        task="classification",
        algorithms=_BENCHMARK_CLASSIFIERS,
        n_trials=3,
        random_state=42,
    )
    bench.fit(X_train, y_train)
    preds = bench.best_estimator_.predict(X_test)

    assert isinstance(preds, np.ndarray)
    assert len(preds) == len(y_test)


def test_benchmark_summary_returns_sorted_results(classification_data):
    """summary() returns results sorted by score descending."""
    X_train, X_test, y_train, y_test = classification_data

    bench = AlgorithmBenchmark(
        task="classification",
        algorithms=_BENCHMARK_CLASSIFIERS,
        n_trials=3,
        random_state=42,
    )
    bench.fit(X_train, y_train)
    summary = bench.summary()

    # Works whether pandas is available or not
    try:
        import pandas as pd
        assert isinstance(summary, pd.DataFrame)
        scores = summary["best_score"].tolist()
    except ImportError:
        assert isinstance(summary, list)
        scores = [r["best_score"] for r in summary]

    # NaNs (failures) are pushed to the end; valid scores are descending
    valid_scores = [s for s in scores if s == s]
    assert valid_scores == sorted(valid_scores, reverse=True)


def test_benchmark_summary_before_fit_raises():
    bench = AlgorithmBenchmark(task="classification", algorithms=_BENCHMARK_CLASSIFIERS)
    with pytest.raises(RuntimeError, match="Call fit\\(\\)"):
        bench.summary()


def test_benchmark_result_fields(classification_data):
    """Each entry in results_ has the expected keys (dummy entries have extra internal keys)."""
    X_train, _, y_train, _ = classification_data

    bench = AlgorithmBenchmark(
        task="classification",
        algorithms=_BENCHMARK_CLASSIFIERS,
        n_trials=3,
        random_state=42,
        include_dummy=False,
    )
    bench.fit(X_train, y_train)

    expected_keys = {"algorithm", "best_score", "best_params", "n_trials_completed",
                     "fit_time", "error", "optimizer"}
    for result in bench.results_:
        assert set(result.keys()) == expected_keys
        assert result["fit_time"] > 0
        assert result["error"] is None
        assert result["optimizer"] is not None


def test_benchmark_dummy_classification(classification_data):
    """Dummy classifier appears in results_, sets dummy_score_, never wins best_algorithm_."""
    X_train, X_test, y_train, y_test = classification_data

    bench = AlgorithmBenchmark(
        task="classification",
        algorithms=_BENCHMARK_CLASSIFIERS,
        n_trials=3,
        random_state=42,
        include_dummy=True,
    )
    bench.fit(X_train, y_train)

    dummy_results = [r for r in bench.results_ if r.get("_is_dummy")]
    assert len(dummy_results) == 1
    assert "DummyClassifier" in dummy_results[0]["algorithm"]
    assert 0 <= dummy_results[0]["best_score"] <= 1

    assert hasattr(bench, "dummy_score_")
    assert hasattr(bench, "dummy_estimator_")
    assert bench.dummy_estimator_ is not None
    assert "DummyClassifier" not in bench.best_algorithm_

    # dummy must not appear in optimizers_
    assert all("Dummy" not in k for k in bench.optimizers_)


def test_benchmark_dummy_regression(regression_data):
    """Dummy regressor appears in results_ and sets dummy_score_."""
    X_train, _, y_train, _ = regression_data

    bench = AlgorithmBenchmark(
        task="regression",
        algorithms=_BENCHMARK_REGRESSORS,
        n_trials=3,
        random_state=42,
        include_dummy=True,
    )
    bench.fit(X_train, y_train)

    dummy_results = [r for r in bench.results_ if r.get("_is_dummy")]
    assert len(dummy_results) == 1
    assert "DummyRegressor" in dummy_results[0]["algorithm"]

    assert hasattr(bench, "dummy_score_")
    assert "DummyRegressor" not in bench.best_algorithm_


def test_benchmark_dummy_in_summary(classification_data):
    """summary() includes the dummy row with is_dummy=True."""
    X_train, _, y_train, _ = classification_data

    bench = AlgorithmBenchmark(
        task="classification",
        algorithms=_BENCHMARK_CLASSIFIERS,
        n_trials=3,
        random_state=42,
        include_dummy=True,
    )
    bench.fit(X_train, y_train)
    summary = bench.summary()

    try:
        import pandas as pd
        dummy_rows = summary[summary["is_dummy"] == True]
        assert len(dummy_rows) == 1
        total_rows = len(summary)
    except ImportError:
        dummy_rows = [r for r in summary if r["is_dummy"]]
        assert len(dummy_rows) == 1
        total_rows = len(summary)

    assert total_rows == len(_BENCHMARK_CLASSIFIERS) + 1


def test_benchmark_include_dummy_false(classification_data):
    """include_dummy=False produces no dummy entry and no dummy_score_ attribute."""
    X_train, _, y_train, _ = classification_data

    bench = AlgorithmBenchmark(
        task="classification",
        algorithms=_BENCHMARK_CLASSIFIERS,
        n_trials=3,
        include_dummy=False,
    )
    bench.fit(X_train, y_train)

    assert not any(r.get("_is_dummy") for r in bench.results_)
    assert not hasattr(bench, "dummy_score_")
    assert len(bench.results_) == len(_BENCHMARK_CLASSIFIERS)


def _folds(cv, X, y):
    return [(tr.tolist(), te.tolist()) for tr, te in cv.split(X, y)]


@pytest.mark.parametrize("random_state", [None, 7])
def test_benchmark_shares_folds_across_algorithms_and_dummy(classification_data, random_state):
    """Every algorithm and the dummy are scored on identical folds, even without a seed."""
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import cross_val_score

    X_train, _, y_train, _ = classification_data
    bench = AlgorithmBenchmark(
        task="classification",
        algorithms=_BENCHMARK_CLASSIFIERS,
        n_trials=2,
        random_state=random_state,
    ).fit(X_train, y_train)

    reference = _folds(bench.cv_, X_train, y_train)
    for opt in bench.optimizers_.values():
        assert _folds(opt._optimizer._make_cv(), X_train, y_train) == reference

    expected_dummy = cross_val_score(
        DummyClassifier(strategy="most_frequent"), X_train, y_train, cv=bench.cv_, scoring="accuracy"
    ).mean()
    assert bench.dummy_score_ == pytest.approx(expected_dummy)


# ---------------------------------------------------------------------------
# Feature scaling (#3)
# ---------------------------------------------------------------------------

def test_scale_auto_wraps_scale_sensitive(classification_data):
    """scale='auto' wraps scale-sensitive algorithms (SVC) in a StandardScaler pipeline."""
    from sklearn.pipeline import Pipeline
    X_train, _, y_train, _ = classification_data
    opt = Optimizer(algorithm="SVC", n_trials=3, random_state=42).fit(X_train, y_train)
    assert isinstance(opt.best_estimator_, Pipeline)
    assert "scaler" in opt.best_estimator_.named_steps


def test_scale_auto_leaves_trees_unscaled(classification_data):
    """scale='auto' does NOT wrap scale-invariant algorithms (RandomForest)."""
    from sklearn.pipeline import Pipeline
    X_train, _, y_train, _ = classification_data
    opt = Optimizer(algorithm="RandomForestClassifier", n_trials=3, random_state=42).fit(X_train, y_train)
    assert not isinstance(opt.best_estimator_, Pipeline)


def test_scale_false_disables_scaling(classification_data):
    """scale=False keeps even scale-sensitive algorithms unwrapped."""
    from sklearn.pipeline import Pipeline
    X_train, _, y_train, _ = classification_data
    opt = Optimizer(algorithm="SVC", n_trials=3, random_state=42, scale=False).fit(X_train, y_train)
    assert not isinstance(opt.best_estimator_, Pipeline)


def test_scale_true_forces_scaling(regression_data):
    """scale=True wraps an otherwise scale-invariant algorithm."""
    from sklearn.pipeline import Pipeline
    X_train, _, y_train, _ = regression_data
    opt = Optimizer(algorithm="DecisionTreeRegressor", n_trials=3, random_state=42, scale=True).fit(X_train, y_train)
    assert isinstance(opt.best_estimator_, Pipeline)


def test_scale_invalid_value_raises():
    with pytest.raises(ValueError, match="scale must be"):
        Optimizer(algorithm="SVC", scale="sometimes")


def test_scale_param_is_cloned():
    """scale must round-trip through get_params/clone (sklearn compatibility)."""
    from sklearn.base import clone
    opt = Optimizer(algorithm="SVC", scale=False, random_state=1)
    assert opt.get_params()["scale"] is False
    assert clone(opt).get_params()["scale"] is False


# ---------------------------------------------------------------------------
# Seeded, shuffled cross-validation (#5)
# ---------------------------------------------------------------------------

def test_cv_splitter_is_shuffled_and_seeded():
    """int cv builds a shuffled, random_state-seeded stratified/plain KFold."""
    from optuml.optuml import ClassifierOptimizer, RegressorOptimizer
    from sklearn.model_selection import StratifiedKFold, KFold
    cv_c = ClassifierOptimizer(algorithm="SVC", cv=5, random_state=42)._make_cv()
    cv_r = RegressorOptimizer(algorithm="Ridge", cv=5, random_state=42)._make_cv()
    assert isinstance(cv_c, StratifiedKFold) and cv_c.shuffle and cv_c.random_state == 42
    assert isinstance(cv_r, KFold) and cv_r.shuffle and cv_r.random_state == 42


def test_same_seed_is_reproducible(regression_data):
    """Same random_state -> identical best_score_ (folds are seeded)."""
    X_train, _, y_train, _ = regression_data
    a = Optimizer(algorithm="Ridge", n_trials=6, random_state=1).fit(X_train, y_train).best_score_
    b = Optimizer(algorithm="Ridge", n_trials=6, random_state=1).fit(X_train, y_train).best_score_
    assert a == pytest.approx(b)


def test_custom_cv_splitter_accepted(classification_data):
    """A cross-validation splitter object passed as cv is used as-is."""
    from sklearn.model_selection import StratifiedKFold
    X_train, _, y_train, _ = classification_data
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=7)
    opt = Optimizer(algorithm="GaussianNB", n_trials=3, cv=splitter, random_state=0).fit(X_train, y_train)
    assert 0 <= opt.best_score_ <= 1


# ---------------------------------------------------------------------------
# Nested cross-validation (#4)
# ---------------------------------------------------------------------------

def test_nested_score_returns_per_fold_scores(classification_data):
    """nested_score returns one score per outer fold and a sane mean."""
    X_train, _, y_train, _ = classification_data
    opt = Optimizer(algorithm="GaussianNB", n_trials=3, random_state=42)
    scores = opt.nested_score(X_train, y_train, outer_cv=3)
    assert len(scores) == 3
    assert all(0 <= s <= 1 for s in scores)


def test_nested_score_does_not_require_fit(regression_data):
    """nested_score works on an unfitted optimizer (it refits per fold internally)."""
    X_train, _, y_train, _ = regression_data
    opt = Optimizer(algorithm="Ridge", n_trials=3, random_state=42)
    scores = opt.nested_score(X_train, y_train, outer_cv=3)
    assert len(scores) == 3
    # optimizer itself remains unfitted
    assert not hasattr(opt, "best_estimator_")


# ---------------------------------------------------------------------------
# XGBoost arbitrary-label support (#7)
# ---------------------------------------------------------------------------

def test_xgb_accepts_string_labels(classification_data):
    """XGBClassifier must handle arbitrary (string) labels like other classifiers."""
    pytest.importorskip("xgboost")
    X_train, X_test, y_train, y_test = classification_data
    y_train_str = np.array(["setosa", "versicolor", "virginica"])[y_train]
    opt = Optimizer(algorithm="XGBClassifier", n_trials=3, random_state=0)
    opt.fit(X_train, y_train_str)
    preds = opt.predict(X_test)
    # predictions are returned in the original label space
    assert set(np.unique(preds)).issubset({"setosa", "versicolor", "virginica"})
    assert set(opt.classes_) == {"setosa", "versicolor", "virginica"}
    proba = opt.predict_proba(X_test)
    assert proba.shape == (len(X_test), 3)
    assert np.allclose(proba.sum(axis=1), 1)


def test_xgb_accepts_noncontiguous_int_labels(classification_data):
    """XGBClassifier must handle non-contiguous integer labels (e.g. {1,2,3})."""
    pytest.importorskip("xgboost")
    X_train, X_test, y_train, y_test = classification_data
    opt = Optimizer(algorithm="XGBClassifier", n_trials=3, random_state=0)
    opt.fit(X_train, y_train + 1)  # labels {1,2,3}
    preds = opt.predict(X_test)
    assert set(np.unique(preds)).issubset({1, 2, 3})
    score = opt.score(X_test, y_test + 1)
    assert 0 <= score <= 1


# ---------------------------------------------------------------------------
# Regression tests for the science/compat review fixes
# ---------------------------------------------------------------------------

def test_facade_is_recognised_as_classifier_or_regressor():
    """sklearn >= 1.6 reads the estimator type from tags, not _estimator_type."""
    from sklearn.base import is_classifier, is_regressor
    from optuml.optuml import ClassifierOptimizer, RegressorOptimizer
    assert is_classifier(Optimizer(algorithm="SVC"))
    assert is_regressor(Optimizer(algorithm="SVR"))
    assert not is_regressor(Optimizer(algorithm="SVC"))
    assert is_classifier(ClassifierOptimizer(algorithm="GaussianNB"))
    assert is_regressor(RegressorOptimizer(algorithm="Ridge"))


def test_roc_auc_scoring_through_cross_val_score(classification_data_binary):
    """roc_auc used to silently return NaN (decision_function probed first)."""
    from sklearn.model_selection import cross_val_score
    X_train, _, y_train, _ = classification_data_binary
    opt = Optimizer(algorithm="GaussianNB", n_trials=3, random_state=0)
    scores = cross_val_score(opt, X_train, y_train, cv=3, scoring="roc_auc", error_score="raise")
    assert np.all(scores > 0.9)


def test_hasattr_reflects_real_method_availability(classification_data):
    X_train, _, y_train, _ = classification_data
    assert not hasattr(Optimizer(algorithm="SVR"), "predict_proba")
    assert not hasattr(Optimizer(algorithm="SVR"), "decision_function")
    ridge = Optimizer(algorithm="RidgeClassifier", n_trials=2, random_state=0).fit(X_train, y_train)
    assert not hasattr(ridge, "predict_proba")
    assert hasattr(ridge, "decision_function")
    nb = Optimizer(algorithm="GaussianNB", n_trials=2, random_state=0).fit(X_train, y_train)
    assert hasattr(nb, "predict_proba")
    assert not hasattr(nb, "decision_function")


def test_logistic_regression_saga_uses_l1_ratio():
    """l1_ratio must actually take effect on every supported sklearn version."""
    from optuml.optuml import _make_logistic_regression
    m = _make_logistic_regression(C=1.0, l1_ratio=0.5, solver="saga", max_iter=10)
    assert m.l1_ratio == 0.5
    if getattr(m, "penalty", "deprecated") != "deprecated":
        assert m.penalty == "elasticnet"


def test_scoring_survives_clone_and_algorithm_change():
    from sklearn.base import clone
    # Auto-selected scoring is re-resolved when algorithm switches task type.
    auto = clone(Optimizer(algorithm="SVC")).set_params(algorithm="SVR")
    assert auto._optimizer.scoring == "r2"
    # Explicit scoring is preserved across clone + algorithm change.
    explicit = clone(Optimizer(algorithm="SVC", scoring="f1_macro")).set_params(algorithm="RandomForestClassifier")
    assert explicit.scoring == "f1_macro"
    assert explicit._optimizer.scoring == "f1_macro"
    # Raw value round-trips through get_params.
    assert Optimizer(algorithm="SVC").get_params()["scoring"] is None
    # Setting scoring=None re-resolves the inner default.
    o = Optimizer(algorithm="SVC", scoring="f1_macro").set_params(scoring=None)
    assert o._optimizer.scoring == "accuracy"


def test_cv_folds_identical_across_trials_when_unseeded():
    """random_state=None used to reshuffle folds for every trial."""
    from optuml.optuml import ClassifierOptimizer
    X, y = load_iris(return_X_y=True)
    opt = ClassifierOptimizer(algorithm="GaussianNB", random_state=None)
    opt._init_cv_seed()
    a = [te.tolist() for _, te in opt._make_cv().split(X, y)]
    b = [te.tolist() for _, te in opt._make_cv().split(X, y)]
    assert a == b


def test_set_params_rejects_non_parameters():
    from optuml.optuml import ClassifierOptimizer
    with pytest.raises(ValueError):
        ClassifierOptimizer(algorithm="GaussianNB").set_params(fit=1)
    with pytest.raises(ValueError):
        Optimizer(algorithm="SVC").set_params(predict=1)


def test_lightgbm_subsample_is_effective(classification_data_binary):
    pytest.importorskip("lightgbm")
    X_train, _, y_train, _ = classification_data_binary
    opt = Optimizer(algorithm="LGBMClassifier", n_trials=2, random_state=0).fit(X_train, y_train)
    assert opt.best_estimator_.get_params()["subsample_freq"] == 1


def _unwrap(est):
    return est.named_steps["model"] if hasattr(est, "named_steps") and "model" in est.named_steps else est


def test_mlp_hidden_layers_string_choices(classification_data):
    X_train, _, y_train, _ = classification_data
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt = Optimizer(algorithm="MLPClassifier", n_trials=2, random_state=0).fit(X_train, y_train)
    assert not any("Choices for a categorical distribution" in str(w.message) for w in caught)
    hls = _unwrap(opt.best_estimator_).hidden_layer_sizes
    assert isinstance(hls, tuple) and all(isinstance(v, int) for v in hls)


def test_svc_probability_policy(classification_data_binary):
    from optuml.optuml import ClassifierOptimizer
    assert ClassifierOptimizer(algorithm="SVC", scoring="accuracy")._needs_proba() is False
    assert ClassifierOptimizer(algorithm="SVC", scoring="roc_auc")._needs_proba() is True
    X_train, X_test, y_train, _ = classification_data_binary
    opt = Optimizer(algorithm="SVC", n_trials=2, random_state=0).fit(X_train, y_train)
    assert opt.predict_proba(X_test).shape == (len(X_test), 2)


def test_needs_proba_recognises_scorer_objects():
    from sklearn.metrics import make_scorer, roc_auc_score, accuracy_score, log_loss
    from optuml.optuml import ClassifierOptimizer

    def needs(scoring):
        return ClassifierOptimizer(algorithm="SVC", scoring=scoring)._needs_proba()

    assert needs(None) is False
    assert needs("neg_log_loss") is True
    assert needs(make_scorer(roc_auc_score, response_method="predict_proba")) is True
    assert needs(make_scorer(log_loss, response_method="predict_proba", greater_is_better=False)) is True
    assert needs(make_scorer(accuracy_score)) is False
    # Opaque callable: response method unknown -> be safe and enable probabilities.
    assert needs(lambda est, X, y: 0.0) is True


def test_svc_with_custom_proba_scorer_completes(classification_data_binary):
    """A make_scorer(..., response_method='predict_proba') must not make SVC trials fail."""
    from sklearn.metrics import make_scorer, roc_auc_score

    X_train, _, y_train, _ = classification_data_binary
    scorer = make_scorer(roc_auc_score, response_method="predict_proba")
    opt = Optimizer(algorithm="SVC", scoring=scorer, n_trials=3, cv=3, random_state=0).fit(X_train, y_train)
    assert opt.n_trials_completed_ == 3
    assert 0.5 < opt.best_score_ <= 1.0


def test_cv_std_recorded(classification_data):
    X_train, _, y_train, _ = classification_data
    opt = Optimizer(algorithm="GaussianNB", n_trials=2, random_state=0).fit(X_train, y_train)
    assert opt.best_score_std_ >= 0
    assert "cv_std" in opt.study_.best_trial.user_attrs


def test_multivariate_tpe_sampler(classification_data):
    import optuna
    X_train, _, y_train, _ = classification_data
    opt = Optimizer(algorithm="GaussianNB", n_trials=2, random_state=0).fit(X_train, y_train)
    assert isinstance(opt.study_.sampler, optuna.samplers.TPESampler)


@pytest.mark.parametrize("algo,pkg", [
    ("LGBMClassifier", "lightgbm"), ("LGBMRegressor", "lightgbm"),
    ("XGBClassifier", "xgboost"), ("XGBRegressor", "xgboost"),
    ("HistGradientBoostingClassifier", None), ("HistGradientBoostingRegressor", None),
])
def test_search_space_sentinels_do_not_leak(algo, pkg, classification_data, regression_data):
    if pkg:
        pytest.importorskip(pkg)
    X_train, X_test, y_train, _ = classification_data if "Classifier" in algo else regression_data
    opt = Optimizer(algorithm=algo, n_trials=3, random_state=0).fit(X_train, y_train)
    assert len(opt.predict(X_test)) == len(X_test)
    keys = set(_unwrap(opt.best_estimator_).get_params())
    assert "max_depth_none" not in keys and "l2_zero" not in keys


def test_nan_allowed_only_for_nan_native_algorithms(classification_data_binary):
    X_train, X_test, y_train, y_test = classification_data_binary
    Xn = X_train.copy()
    Xn[::7, 3] = np.nan
    opt = Optimizer(algorithm="HistGradientBoostingClassifier", n_trials=2, random_state=0).fit(Xn, y_train)
    Xt = X_test.copy()
    Xt[0, 0] = np.nan
    assert opt.predict(Xt).shape == (len(X_test),)
    with pytest.raises(ValueError):
        Optimizer(algorithm="RandomForestClassifier", n_trials=2).fit(Xn, y_train)
    # inf is still rejected everywhere
    Xi = X_train.copy()
    Xi[0, 0] = np.inf
    with pytest.raises(ValueError):
        Optimizer(algorithm="HistGradientBoostingClassifier", n_trials=2).fit(Xi, y_train)


def test_target_scaling_for_scale_sensitive_regressors(regression_data):
    from sklearn.compose import TransformedTargetRegressor
    X_train, X_test, y_train, y_test = regression_data
    opt = Optimizer(algorithm="SVR", n_trials=8, random_state=0).fit(X_train, y_train)
    assert isinstance(opt.best_estimator_.named_steps["model"], TransformedTargetRegressor)
    assert opt.score(X_test, y_test) > 0.3
    # predictions are returned on the original target scale
    assert abs(np.mean(opt.predict(X_test)) - np.mean(y_train)) < np.std(y_train)
    off = Optimizer(algorithm="SVR", n_trials=2, random_state=0, scale=False).fit(X_train, y_train)
    assert not isinstance(off.best_estimator_, TransformedTargetRegressor)
    tree = Optimizer(algorithm="DecisionTreeRegressor", n_trials=2, random_state=0).fit(X_train, y_train)
    assert not isinstance(tree.best_estimator_, TransformedTargetRegressor)


def test_wrong_feature_count_rejected_and_refit_allowed(classification_data):
    X_train, X_test, y_train, _ = classification_data
    opt = Optimizer(algorithm="GaussianNB", n_trials=2, random_state=0).fit(X_train, y_train)
    with pytest.raises(ValueError):
        opt.predict(X_test[:, :2])
    with pytest.raises(ValueError):
        opt.score(X_test[:, :2], np.zeros(len(X_test)))
    # refitting on a different number of features must work
    opt.fit(X_train[:, :2], y_train)
    assert opt.predict(X_test[:, :2]).shape == (len(X_test),)


# ---------------------------------------------------------------------------
# fuzzy-rough-learn (optional)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("algorithm", ["FRNNClassifier", "FROVOCOClassifier"])
def test_frlearn_classifiers(algorithm, classification_data_binary):
    pytest.importorskip("frlearn")
    X_train, X_test, y_train, y_test = classification_data_binary
    opt = Optimizer(algorithm=algorithm, n_trials=4, random_state=0).fit(X_train, y_train)
    assert opt.score(X_test, y_test) > 0.85
    proba = opt.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert np.allclose(proba.sum(axis=1), 1)
    assert not hasattr(opt, "decision_function")
    # frlearn normalises feature ranges itself: no StandardScaler wrapper
    assert type(opt.best_estimator_).__name__ == algorithm


def test_frlearn_classifier_string_labels_and_clone(classification_data):
    pytest.importorskip("frlearn")
    from sklearn.base import clone
    from optuml.optuml import FRNNClassifier
    X_train, X_test, y_train, _ = classification_data
    labels = np.array(["setosa", "versicolor", "virginica"])
    est = clone(FRNNClassifier(upper_k=5, weights="exponential")).fit(X_train, labels[y_train])
    assert est.get_params()["upper_k"] == 5
    assert set(est.predict(X_test)).issubset(set(labels))
    assert list(est.classes_) == list(labels)


def test_frlearn_roc_auc_cross_val(classification_data_binary):
    pytest.importorskip("frlearn")
    from sklearn.model_selection import cross_val_score
    X_train, _, y_train, _ = classification_data_binary
    scores = cross_val_score(Optimizer(algorithm="FRNNClassifier", n_trials=2, random_state=0),
                             X_train, y_train, cv=3, scoring="roc_auc", error_score="raise")
    assert np.all(scores > 0.9)


def test_frlearn_regressor(regression_data):
    pytest.importorskip("frlearn")
    X_train, X_test, y_train, y_test = regression_data
    opt = Optimizer(algorithm="FRNNRegressor", n_trials=4, random_state=0).fit(X_train, y_train)
    assert opt.score(X_test, y_test) > 0.2
    assert set(opt.best_params_) <= {"k", "dissimilarity"}


def test_frlearn_rejects_sparse_input():
    pytest.importorskip("frlearn")
    from scipy.sparse import csr_matrix
    from optuml.optuml import FRNNClassifier
    with pytest.raises(TypeError):
        FRNNClassifier().fit(csr_matrix(np.eye(4)), [0, 1, 0, 1])


# ---------------------------------------------------------------------------
# Classic rough-set classifier
# ---------------------------------------------------------------------------

def test_rough_set_classifier_basic(classification_data):
    from optuml.optuml import RoughSetClassifier
    X_train, X_test, y_train, y_test = classification_data
    m = RoughSetClassifier().fit(X_train, y_train)
    assert m.score(X_test, y_test) > 0.8
    assert 0 < len(m.reduct_) <= X_train.shape[1]
    assert m.dependency_ <= m.dependency_full_ + 1e-12
    proba = m.predict_proba(X_test)
    assert proba.shape == (len(X_test), 3) and np.allclose(proba.sum(axis=1), 1)
    rules = m.describe_rules(feature_names=["sl", "sw", "pl", "pw"], max_rules=3)
    assert len(rules) == 3 and rules[0].startswith("IF ") and "THEN class=" in rules[0]


def test_rough_set_reduct_finds_the_informative_attribute():
    from optuml.optuml import RoughSetClassifier
    rng = np.random.RandomState(0)
    X = rng.rand(300, 5)
    y = rng.randint(0, 2, 300)
    X[:, 3] = np.where(y == 1, 0.8, 0.2) + rng.uniform(-0.1, 0.1, 300)  # only feature 3 matters
    m = RoughSetClassifier(n_bins=2, strategy="uniform").fit(X, y)
    assert list(m.reduct_) == [3]
    assert m.dependency_ == 1.0
    assert all(r["certain"] for r in m.rules_)


def test_rough_set_backoff_inconsistency_and_labels():
    from sklearn.base import clone
    from optuml.optuml import RoughSetClassifier
    X = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array(["a", "b", "b", "b", "a", "b"])  # rows 0/1 are indiscernible but disagree
    m = clone(RoughSetClassifier(n_bins=2, strategy="uniform")).fit(X, y)
    assert m.dependency_full_ < 1.0  # inconsistent decision table
    assert set(m.predict(X)) <= {"a", "b"}
    # unseen / out-of-range values fall back gracefully instead of crashing
    assert m.predict_proba(np.array([[5.0, -5.0]])).shape == (1, 2)
    strict = RoughSetClassifier(n_bins=2, strategy="uniform", use_possible_rules=False).fit(X, y)
    assert all(r["certain"] for r in strict.rules_)


def test_rough_set_caps_candidates_on_wide_data():
    """The greedy reduct scan is O(n_features^2); wide data must stay tractable.

    Regression test: on a 914-column fingerprint matrix the uncapped search ran
    for 19 h without finishing a single benchmark cell.
    """
    import time
    from optuml.optuml import RoughSetClassifier
    rng = np.random.RandomState(0)
    X = rng.rand(400, 300)
    y = rng.randint(0, 2, 400)

    started = time.monotonic()
    m = RoughSetClassifier(max_reduct_features=16).fit(X, y)
    assert time.monotonic() - started < 30
    assert m.n_candidates_ == 16
    assert len(m.reduct_) <= 16
    assert m.predict(X[:20]).shape == (20,)

    # narrow data is untouched by the cap, and the cap can be switched off
    narrow = RoughSetClassifier(max_reduct_features=16).fit(X[:, :5], y)
    assert narrow.n_candidates_ == 5
    assert RoughSetClassifier(max_reduct_features=None).fit(X[:, :5], y).n_candidates_ == 5
    with pytest.raises(ValueError, match="max_reduct_features"):
        RoughSetClassifier(max_reduct_features=0).fit(X[:, :5], y)


def test_rough_set_crosses_the_dependency_plateau():
    """Greedy must keep going while gamma is flat: one attribute purifies nothing.

    Guards against a 'stop when no attribute improves gamma' shortcut, which
    leaves the reduct empty so the model only ever predicts the class prior.
    """
    from optuml.optuml import RoughSetClassifier
    rng = np.random.RandomState(0)
    X = rng.normal(size=(400, 40))
    y = (rng.rand(400) < 0.3).astype(int)
    m = RoughSetClassifier().fit(X, y)
    assert m.dependency_full_ > 0.9  # rows are near-unique, so a reduct exists
    assert len(m.reduct_) > 0, "greedy stopped on the initial plateau"
    assert m.dependency_ > 0.9


def test_rough_set_via_optimizer(classification_data_binary):
    X_train, X_test, y_train, y_test = classification_data_binary
    opt = Optimizer(algorithm="RoughSetClassifier", n_trials=5, random_state=0).fit(X_train, y_train)
    assert opt.score(X_test, y_test) > 0.85
    assert set(opt.best_params_) == {"n_bins", "strategy", "reduct_epsilon", "min_support", "use_possible_rules"}
    assert type(opt.best_estimator_).__name__ == "RoughSetClassifier"  # not scaled


# --------------------------------------------------------------------------------------
# New estimators: LDA, GaussianProcess*, LinearSVC/SVR, KernelRidge, PLS, BayesianRidge, Huber
# --------------------------------------------------------------------------------------

_SENTINEL_KEYS = {"shrinkage_mode", "gamma_value", "max_depth_none", "l2_zero"}


def _assert_clean_params(opt):
    for k, v in opt.best_params_.items():
        assert isinstance(v, (str, int, float, bool)), (k, v)
        assert "Kernel" not in type(v).__name__ and "kernel" not in type(v).__name__.lower()
    est = opt.best_estimator_
    params = est.get_params(deep=True)
    leaked = {k for k in params if k.split("__")[-1] in _SENTINEL_KEYS}
    assert not leaked, leaked


@pytest.mark.parametrize("algorithm", ["LDA", "GaussianProcessClassifier", "LinearSVC"])
def test_new_classifiers_smoke(algorithm):
    X, y = load_breast_cancer(return_X_y=True)
    if algorithm == "GaussianProcessClassifier":
        X, y = X[:150], y[:150]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    opt = Optimizer(algorithm=algorithm, n_trials=4, cv=3, random_state=0).fit(X_train, y_train)
    assert opt.score(X_test, y_test) > 0.85
    _assert_clean_params(opt)
    if algorithm == "GaussianProcessClassifier":
        assert "kernel" in opt.best_params_ and isinstance(opt.best_params_["kernel"], str)


@pytest.mark.parametrize("algorithm", [
    "GaussianProcessRegressor", "KernelRidge", "PLSRegression",
    "BayesianRidge", "HuberRegressor", "LinearSVR",
])
def test_new_regressors_smoke(algorithm):
    X, y = load_diabetes(return_X_y=True)
    if algorithm == "GaussianProcessRegressor":
        X, y = X[:200], y[:200]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
    opt = Optimizer(algorithm=algorithm, n_trials=4, cv=3, random_state=0).fit(X_train, y_train)
    threshold = 0.1 if algorithm == "GaussianProcessRegressor" else 0.2
    assert opt.score(X_test, y_test) > threshold
    _assert_clean_params(opt)
    assert opt.predict(X_test).shape == (len(X_test),)


def test_linearsvc_has_decision_function_but_no_predict_proba():
    X, y = load_iris(return_X_y=True)
    opt = Optimizer(algorithm="LinearSVC", n_trials=2, cv=3, random_state=0)
    opt.fit(X, y)
    assert hasattr(opt, "decision_function")
    assert not hasattr(opt, "predict_proba")
    assert opt.decision_function(X[:5]).shape == (5, 3)


def test_lda_shrinkage_value_builds_valid_estimator():
    import optuna
    from optuml.optuml import ClassifierOptimizer
    X, y = load_iris(return_X_y=True)
    co = ClassifierOptimizer(algorithm="LDA", cv=3, random_state=0)
    co._init_cv_seed()
    trial = optuna.trial.FixedTrial({"solver": "lsqr", "shrinkage_mode": "value", "shrinkage": 0.3})
    assert np.isfinite(co._objective(trial, X, y))
    co.best_params_ = {"solver": "lsqr", "shrinkage_mode": "value", "shrinkage": 0.3}
    co._create_best_estimator()
    assert co.best_estimator_.shrinkage == 0.3
    co.best_estimator_.fit(X, y)
    for mode, expected in (("none", None), ("auto", "auto")):
        co.best_params_ = {"solver": "eigen", "shrinkage_mode": mode}
        co._create_best_estimator()
        assert co.best_estimator_.shrinkage == expected
        assert not hasattr(co.best_estimator_, "shrinkage_mode")
    co.best_params_ = {"solver": "svd"}
    co._create_best_estimator()
    assert co.best_estimator_.shrinkage is None


def test_pls_predict_is_one_dimensional():
    X, y = load_diabetes(return_X_y=True)
    opt = Optimizer(algorithm="PLSRegression", n_trials=2, cv=3, random_state=0).fit(X, y)
    pred = opt.predict(X[:10])
    assert pred.shape == (10,)
    assert 1 <= opt.best_params_["n_components"] <= X.shape[1]


# ---------------------------------------------------------------------------
# Interpretable models: EBM (interpret), RuleFit / FIGS (imodels) - optional
# ---------------------------------------------------------------------------

_TIER2 = [
    ("ExplainableBoostingClassifier", "interpret", "clf"),
    ("RuleFitClassifier", "imodels", "clf"),
    ("FIGSClassifier", "imodels", "clf"),
    ("ExplainableBoostingRegressor", "interpret", "reg"),
    ("RuleFitRegressor", "imodels", "reg"),
    ("FIGSRegressor", "imodels", "reg"),
]


@pytest.mark.parametrize("algorithm,module,task", _TIER2)
def test_interpretable_models(algorithm, module, task, classification_data_binary, regression_data):
    _skip_unless_supported(algorithm)
    data = classification_data_binary if task == "clf" else regression_data
    X_train, X_test, y_train, y_test = data
    X_train, y_train = X_train[:150], y_train[:150]  # keep RuleFit's inner LassoCV fast
    # FIGS is fast but noisy on 150 samples; trial 0 is the (overfitting) default.
    n_trials = 5 if algorithm.startswith("FIGS") else 2
    opt = Optimizer(algorithm=algorithm, n_trials=n_trials, cv=3, random_state=0).fit(X_train, y_train)
    score = opt.score(X_test, y_test)
    assert score > (0.85 if task == "clf" else 0.2)
    est_params = opt.best_estimator_.get_params()
    assert not any(k.endswith("_none") for k in est_params)  # sentinels stripped
    if task == "clf":
        assert opt.predict_proba(X_test).shape == (len(X_test), 2)
    if algorithm.startswith("ExplainableBoosting"):
        assert est_params["interactions"] == 0 and est_params["outer_bags"] == 4


def test_ebm_accepts_nan(classification_data_binary):
    pytest.importorskip("interpret")
    X_train, _, y_train, _ = classification_data_binary
    Xn = X_train.copy()
    Xn[::6, 1] = np.nan
    opt = Optimizer(algorithm="ExplainableBoostingClassifier", n_trials=1, cv=3, random_state=0).fit(Xn, y_train)
    assert opt.predict(Xn[:5]).shape == (5,)


def test_figs_sentinels_resolve_to_none():
    _skip_unless_supported("FIGSClassifier")
    from optuml.optuml import _figs_params
    p = _figs_params({"max_rules": 5, "max_trees_none": True, "max_depth_none": False, "max_depth": 3,
                      "min_impurity_decrease": 0.0})
    assert p == {"max_rules": 5, "max_trees": None, "max_depth": 3, "min_impurity_decrease": 0.0}


def test_import_does_not_load_imodels():
    """imodels pulls in matplotlib/mlxtend; optuml must only probe it lazily."""
    import subprocess, sys
    code = "import sys, optuml.optuml; print('imodels' in sys.modules, 'interpret' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split()[-2:] == ["False", "False"]


def test_rulefit_classifier_multiclass(classification_data):
    _skip_unless_supported("RuleFitClassifier")
    X_train, X_test, y_train, y_test = classification_data  # iris: 3 classes
    opt = Optimizer(algorithm="RuleFitClassifier", n_trials=1, cv=3, random_state=0).fit(X_train, y_train)
    assert opt.predict_proba(X_test).shape == (len(X_test), 3)
    assert len(opt.best_estimator_.estimators_) == 3


# ---------------------------------------------------------------------------
# Regression tests: labels, scorers, feature names, failure reporting, CV splits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scoring", ["roc_auc", "roc_auc_ovr"])
def test_xgb_probability_scoring(scoring):
    pytest.importorskip("xgboost")
    X, y = load_iris(return_X_y=True)
    if scoring == "roc_auc":
        X, y = X[y > 0], y[y > 0]
    opt = Optimizer("XGBClassifier", n_trials=2, cv=3, scoring=scoring, random_state=0).fit(X, y)
    assert opt.n_trials_completed_ == 2
    assert opt.best_score_ > 0.8


def test_label_encoding_wrapper_is_classifier():
    from sklearn.base import is_classifier
    from sklearn.naive_bayes import GaussianNB
    from optuml.optuml import _LabelEncodingClassifier
    assert is_classifier(_LabelEncodingClassifier(GaussianNB()))


@pytest.mark.parametrize("scale", ["auto", False])
def test_mlp_string_labels(scale):
    X, y = load_iris(return_X_y=True)
    labels = np.array(["a", "b", "c"])[y]
    opt = Optimizer("MLPClassifier", n_trials=2, cv=3, random_state=0, scale=scale).fit(X, labels)
    assert opt.n_trials_completed_ == 2
    assert set(opt.predict(X)) <= {"a", "b", "c"}
    assert opt.predict_proba(X).shape == (150, 3)


def test_catboost_multiclass_predict_is_1d():
    pytest.importorskip("catboost")
    X, y = load_iris(return_X_y=True)
    opt = Optimizer("CatBoostClassifier", n_trials=1, cv=3, random_state=0).fit(X, y)
    pred = opt.predict(X)
    assert pred.shape == y.shape
    assert np.mean(pred == y) == pytest.approx(opt.score(X, y))


@pytest.mark.parametrize("algorithm", ["GaussianNB", "Ridge"])
def test_dataframe_columns_checked_at_predict(algorithm):
    pytest.importorskip("pandas")
    X, y = load_iris(return_X_y=True, as_frame=True)
    opt = Optimizer(algorithm, n_trials=2, cv=3, random_state=0).fit(X, y)
    np.testing.assert_array_equal(opt.predict(X), opt.predict(X.to_numpy()))
    reordered = X[X.columns[::-1]]
    with pytest.raises(ValueError, match="same order"):
        opt.predict(reordered)
    with pytest.raises(ValueError, match="same order"):
        opt.score(reordered, y)
    with pytest.raises(ValueError, match="Missing"):
        opt.predict(X.rename(columns={X.columns[0]: "other"}))
    # Names must not survive a refit on an unnamed array.
    opt.fit(X.to_numpy()[:, :2], y)
    assert not hasattr(opt, "feature_names_in_")
    assert opt.predict(X.iloc[:, [1, 0]]).shape == y.shape


@pytest.mark.parametrize("direction, expected", [("maximize", ["hi", "lo"]), ("minimize", ["lo", "hi"])])
def test_benchmark_summary_puts_failures_last(direction, expected):
    bench = AlgorithmBenchmark("classification", algorithms=["GaussianNB"], direction=direction)
    row = dict(n_trials_completed=1, fit_time=0.0, error=None)
    bench.results_ = [
        dict(row, algorithm="lo", best_score=0.1),
        dict(row, algorithm="failed", best_score=float("nan"), error="boom"),
        dict(row, algorithm="hi", best_score=0.9),
    ]
    summary = bench.summary()
    names = [r["algorithm"] for r in summary] if isinstance(summary, list) else list(summary["algorithm"])
    assert names == expected + ["failed"]


def test_failure_reason_is_reported():
    X, y = load_iris(return_X_y=True)
    opt = Optimizer("GaussianNB", n_trials=2, scoring="roc_auc", random_state=0)
    with pytest.raises(RuntimeError, match="multi_class must be in"):
        opt.fit(X, y)
    assert all("ValueError" in t.user_attrs["failure_reason"] for t in opt.study_.trials)


def test_frlearn_k_clipped_to_class_size():
    pytest.importorskip("frlearn")
    from optuml.optuml import FRNNClassifier, FROVOCOClassifier, FRNNRegressor
    X, y = load_iris(return_X_y=True)
    keep = np.r_[0:8, 50:100, 100:150]  # smallest class has 8 samples
    X, y = X[keep], y[keep]
    for big, exact in [
        (FRNNClassifier(upper_k=500, lower_k=5), FRNNClassifier(upper_k=8, lower_k=5)),
        (FROVOCOClassifier(balanced_k=50), None),
        (FRNNRegressor(k=500), FRNNRegressor(k=len(y))),
    ]:
        big.fit(X, y)
        assert big.predict(X).shape == y.shape
        if isinstance(exact, FRNNRegressor):
            np.testing.assert_allclose(big.predict(X), exact.fit(X, y).predict(X))
        elif exact is not None:
            # only the smallest class is clipped, so its memberships match k = class size
            a, b = big.model_(X), exact.fit(X, y).model_(X)
            np.testing.assert_allclose(a[:, 0], b[:, 0])
            assert not np.allclose(a[:, 1], b[:, 1])


def test_generator_cv_used_by_every_trial():
    from sklearn.model_selection import StratifiedKFold
    X, y = load_iris(return_X_y=True)
    opt = Optimizer("GaussianNB", n_trials=5, random_state=0, cv=StratifiedKFold(3).split(X, y)).fit(X, y)
    assert opt.n_trials_completed_ == 5
    with pytest.raises(ValueError, match="no splits"):
        opt.fit(X, y)
    bench = AlgorithmBenchmark("classification", algorithms=["GaussianNB", "QDA"], n_trials=2,
                               cv=StratifiedKFold(3).split(X, y)).fit(X, y)
    assert [r["error"] for r in bench.results_] == [None] * 3


def test_logistic_regression_api_generations(monkeypatch):
    """The shim must build a valid model on all three LogisticRegression APIs.

    < 1.8 takes ``penalty``; 1.8-1.9 deprecates it in favour of ``l1_ratio`` + ``C``;
    >= 1.10 removes it and deprecates ``C`` in favour of ``alpha = 1 / C``.
    """
    import optuml.optuml as module

    class Old:  # sklearn < 1.8
        def __init__(self, C=1.0, penalty="l2", l1_ratio=None, solver="lbfgs"):
            self.C, self.penalty, self.l1_ratio, self.solver = C, penalty, l1_ratio, solver

    class Middle:  # sklearn 1.8 - 1.9
        def __init__(self, C=1.0, penalty="deprecated", l1_ratio=0.0, solver="lbfgs"):
            self.C, self.penalty, self.l1_ratio, self.solver = C, penalty, l1_ratio, solver

    class New:  # sklearn >= 1.10
        def __init__(self, alpha=1.0, l1_ratio=0.0, solver="auto"):
            self.alpha, self.l1_ratio, self.solver = alpha, l1_ratio, solver

    def use(cls, has_penalty, has_alpha, penalty_default=None):
        monkeypatch.setattr(module, "LogisticRegression", cls)
        monkeypatch.setattr(module, "_LOGREG_HAS_PENALTY", has_penalty)
        monkeypatch.setattr(module, "_LOGREG_HAS_ALPHA", has_alpha)
        params = dict(inspect.signature(cls).parameters)
        monkeypatch.setattr(module, "_LOGREG_PARAMS", params)
        return module

    # >= 1.10: C becomes alpha = 1 / C, and penalty is never passed.
    model = use(New, False, True)._make_logistic_regression(C=4.0, l1_ratio=0.5)
    assert (model.alpha, model.l1_ratio) == (0.25, 0.5)

    # 1.8 - 1.9: C and l1_ratio go straight through; penalty is left at its default.
    model = use(Middle, True, False)._make_logistic_regression(C=4.0, l1_ratio=0.5)
    assert (model.C, model.l1_ratio, model.penalty) == (4.0, 0.5, "deprecated")

    # < 1.8: l1_ratio is translated back into penalty.
    old_api = use(Old, True, False)
    assert old_api._make_logistic_regression(C=1.0, l1_ratio=0.0).penalty == "l2"
    assert old_api._make_logistic_regression(C=1.0, l1_ratio=1.0).penalty == "l1"
    assert old_api._make_logistic_regression(C=1.0, l1_ratio=0.3).penalty == "elasticnet"


def test_logistic_regression_search_space_uses_library_default_solver():
    """The sklearn default solver must stay reachable, whatever it is called."""
    from optuml.optuml import _LOGREG_DEFAULT_SOLVER, _LOGREG_SOLVERS, _DEFAULT_PARAMS
    from sklearn.linear_model import LogisticRegression

    assert _LOGREG_DEFAULT_SOLVER == inspect.signature(LogisticRegression).parameters["solver"].default
    assert _LOGREG_DEFAULT_SOLVER in _LOGREG_SOLVERS
    assert _DEFAULT_PARAMS["LogisticRegression"]["solver"] == _LOGREG_DEFAULT_SOLVER


def test_imodels_disabled_when_it_cannot_be_imported():
    """imodels <= 3.0.4 cannot be imported on sklearn >= 1.10, so it must not be offered."""
    from optuml.optuml import IMODELS_AVAILABLE, _LOGREG_HAS_PENALTY

    supported = Optimizer._get_supported_algorithms()
    offered = [a for a in supported if a.startswith(("RuleFit", "FIGS"))]
    assert bool(offered) == IMODELS_AVAILABLE
    if not _LOGREG_HAS_PENALTY:
        import importlib.metadata as md
        try:
            broken = tuple(int(p) for p in md.version("imodels").split(".")[:3] if p.isdigit()) <= (3, 0, 4)
        except md.PackageNotFoundError:
            broken = False
        if broken:
            assert not IMODELS_AVAILABLE and offered == []


# Library defaults as trial 0, and independence from feature / target units
# ---------------------------------------------------------------------------

def _all_algorithms():
    return Optimizer._get_supported_algorithms()


# Settings OptuML fixes on purpose, so they may differ from the library defaults.
_FIXED_SETTINGS = {
    "random_state", "max_iter", "tol", "dual", "probability", "verbose", "verbosity", "eval_metric",
    "allow_writing_files", "subsample_freq", "interactions", "outer_bags", "n_jobs",
}


@pytest.mark.parametrize("algorithm", _all_algorithms())
def test_default_params_match_library_defaults(algorithm, monkeypatch):
    """The enqueued trial 0 is valid in the search space and builds the default model."""
    import optuna
    from optuml.optuml import OptimizerBase, _DEFAULT_PARAMS

    captured = []
    monkeypatch.setattr(OptimizerBase, "_cross_val_with_timeout",
                        lambda self, model, X, y: captured.append(model) or np.zeros(2))
    X, y = load_iris(return_X_y=True)
    inner = Optimizer(algorithm, random_state=0)._optimizer
    inner.study_ = optuna.create_study(sampler=inner._make_sampler())
    inner._enqueue_defaults(X, y)
    trial = inner.study_.ask()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*out of (the )?range.*")
        inner._objective(trial, X, y)
    assert trial.params == _DEFAULT_PARAMS[algorithm]

    inner.best_params_ = trial.params
    inner._create_best_estimator()
    for model in (captured[0], inner.best_estimator_):
        model = getattr(model, "estimator", None) or model  # label-encoding / one-vs-rest wrapper
        library = type(model)().get_params()
        for name, value in model.get_params().items():
            default = library.get(name)
            if name in _FIXED_SETTINGS or name not in library:
                continue
            if type(model).__name__.startswith("XGB") and default is None:
                continue  # XGBoost reports unset defaults as None
            if name == "max_features" and {value, default} == {None, 1.0}:
                continue  # both mean "all features"
            if isinstance(default, float) and isinstance(value, (int, float)):
                assert value == pytest.approx(default, abs=1e-8, nan_ok=True), name
            else:
                assert value == default, name


def test_defaults_are_first_trial_and_a_lower_bound():
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier
    X, y = load_iris(return_X_y=True)
    for seed in range(3):
        opt = Optimizer("DecisionTreeClassifier", n_trials=5, random_state=seed).fit(X, y)
        default = cross_val_score(DecisionTreeClassifier(random_state=seed), X, y,
                                  cv=opt._optimizer._make_cv()).mean()
        assert opt.study_.trials[0].value == pytest.approx(default)
        assert opt.best_score_ >= default


def test_defaults_clipped_on_tiny_data():
    rng = np.random.RandomState(0)
    X, y = rng.rand(8, 1), rng.rand(8)
    for algorithm, name, expected in [("KNeighborsRegressor", "n_neighbors", 4), ("PLSRegression", "n_components", 1)]:
        opt = Optimizer(algorithm, n_trials=1, cv=2, random_state=0).fit(X, y)
        assert opt.best_params_[name] == expected


@pytest.mark.parametrize("algorithm", [
    "Lasso", "ElasticNet", "KernelRidge", "GaussianProcessRegressor", "XGBRegressor", "LGBMRegressor", "FIGSRegressor",
])
def test_regression_independent_of_target_units(algorithm):
    if algorithm not in _all_algorithms():
        pytest.skip("optional dependency missing")
    from sklearn.datasets import make_friedman1
    X, y = make_friedman1(120, 5, noise=1.0, random_state=0)
    # FIGS breaks split ties by floating-point noise, hence the loose tolerance.
    tol = 0.05 if algorithm == "FIGSRegressor" else 0.01
    fits = [Optimizer(algorithm, n_trials=5, cv=3, random_state=0).fit(X, y * a + b)
            for a, b in ((1, 0), (1e-4, 0), (1e4, 0), (1, 1000))]
    assert [o.best_score_ for o in fits] == pytest.approx([fits[0].best_score_] * 4, abs=tol)
    assert fits[0].best_score_ > 0.3
    assert fits[3].predict(X).mean() == pytest.approx(1000 + y.mean(), abs=2)


@pytest.mark.parametrize("algorithm", ["LDA", "QDA", "GaussianNB"])
def test_generative_classifiers_independent_of_feature_units(algorithm):
    X, y = load_iris(return_X_y=True)
    a, b = (Optimizer(algorithm, n_trials=10, cv=3, random_state=0).fit(X * s, y)
            for s in (1.0, np.array([1e4, 1.0, 1e-3, 1.0])))
    assert [t.value for t in a.study_.trials] == pytest.approx([t.value for t in b.study_.trials])


# ---------------------------------------------------------------------------
# Grouped data
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def grouped_data():
    """Near-duplicate rows within 40 groups whose labels are pure noise.

    A leaky split scores high by recognising the group; an honest one is at chance.
    """
    rng = np.random.RandomState(0)
    groups = np.repeat(np.arange(40), 5)
    X = rng.normal(size=(40, 4))[groups] + rng.normal(scale=0.01, size=(200, 4))
    y = rng.permutation(np.arange(40) % 2)[groups]
    order = rng.permutation(200)
    return X[order], y[order], np.array([f"g{g}" for g in groups])[order]


def _split_groups(splits, groups):
    return all(not set(groups[tr]) & set(groups[te]) for tr, te in splits)


@pytest.mark.parametrize("algorithm", ["KNeighborsClassifier", "KNeighborsRegressor"])
def test_groups_prevent_leakage(algorithm, grouped_data):
    X, y, groups = grouped_data
    chance = 0.5 if algorithm.endswith("Classifier") else 0.0
    opt = Optimizer(algorithm, n_trials=5, random_state=0)
    assert opt.fit(X, y).best_score_ > 0.9  # random folds: leakage
    opt.fit(X, y, groups=groups)
    assert opt.best_score_ < chance + 0.25
    splits = opt._optimizer._make_cv()
    assert len(splits) == 5 and _split_groups(splits, groups)
    assert sorted(np.concatenate([te for _, te in splits])) == list(range(200))
    # a later fit without groups must not reuse the grouped splits
    assert opt.fit(X, y).best_score_ > 0.9


def test_groups_reach_outer_and_inner_folds(grouped_data, monkeypatch):
    from optuml.optuml import ClassifierOptimizer
    pd = pytest.importorskip("pandas")
    X, y, groups = grouped_data
    seen = []
    original = ClassifierOptimizer.fit

    def spy(self, X, y, groups=None):
        original(self, X, y, groups=groups)
        seen.append((np.asarray(groups), self._make_cv()))
        return self

    monkeypatch.setattr(ClassifierOptimizer, "fit", spy)
    opt = Optimizer("KNeighborsClassifier", n_trials=3, cv=3, random_state=0)
    scores = opt.nested_score(pd.DataFrame(X, columns=list("abcd")), pd.Series(y, index=range(500, 700)),
                              outer_cv=4, groups=pd.Series(groups))
    assert scores.shape == (4,) and scores.mean() < 0.75
    assert len(seen) == 4
    for inner_groups, inner_splits in seen:
        assert _split_groups(inner_splits, inner_groups)
    # each group is held out by exactly one outer fold
    assert sum(len(set(g)) for g, _ in seen) == 3 * 40


def test_groups_with_splitters(grouped_data):
    from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
    X, y, groups = grouped_data
    few = np.array([int(g[1:]) % 4 for g in groups])
    opt = Optimizer("GaussianNB", n_trials=2, cv=LeaveOneGroupOut()).fit(X, y, groups=few)
    assert len(opt._optimizer._make_cv()) == 4
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        Optimizer("GaussianNB", n_trials=2, cv=GroupKFold(3)).fit(X, y, groups=groups)
    with pytest.warns(UserWarning, match="same group"):
        Optimizer("GaussianNB", n_trials=2, cv=KFold(3)).fit(X, y, groups=groups)


@pytest.mark.parametrize("bad, message", [
    (lambda g: g[:-1], "entries"),
    (lambda g: np.array([None, *g[1:]], dtype=object), "missing"),
    (lambda g: np.r_[np.nan, np.arange(1, len(g))], "missing"),
    (lambda g: np.arange(len(g)) % 3, "Cannot build 5 folds from 3"),
])
def test_invalid_groups_raise(grouped_data, bad, message):
    X, y, groups = grouped_data
    for est in (Optimizer("GaussianNB", n_trials=1),
                AlgorithmBenchmark("classification", algorithms=["GaussianNB"], n_trials=1)):
        with pytest.raises(ValueError, match=message):
            est.fit(X, y, groups=bad(groups))


def test_groups_in_pipeline_and_benchmark(grouped_data):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    X, y, groups = grouped_data
    pipe = Pipeline([("scaler", StandardScaler()), ("opt", Optimizer("KNeighborsClassifier", n_trials=3))])
    assert pipe.fit(X, y, opt__groups=groups).named_steps["opt"].best_score_ < 0.75

    bench = AlgorithmBenchmark("classification", algorithms=["KNeighborsClassifier", "GaussianNB"], n_trials=3)
    bench.fit(X, y, groups=groups)
    folds = [o._optimizer._make_cv() for o in bench.optimizers_.values()]
    assert _split_groups(folds[0], groups)
    for (_, a), (_, b) in zip(*folds):
        np.testing.assert_array_equal(a, b)
    assert bench.best_score_ < 0.75
    finalist = bench.optimizers_["KNeighborsClassifier"]
    assert finalist.nested_score(X, y, outer_cv=3, groups=groups).mean() < 0.75
