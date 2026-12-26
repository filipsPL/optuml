"""
OptuML Benchmark: Compare default vs optimized hyperparameters.

Runs benchmarks and saves two CSVs to ``benchmark/results/``:

- ``benchmark_results.csv``: one row per (dataset, algorithm) with default /
  quick / full CV and test scores.
- ``benchmark_trials.csv``: the per-trial trajectory of the full run (CV score
  of every trial plus the best-so-far value), used to plot how much the
  optimization gains over the default hyperparameters as trials accumulate.

The two toxicology datasets (SMILES in ``examples/tox/``) need RDKit; without it they are
skipped with a message and the rest of the benchmark still runs.

To generate plots and markdown:
    python benchmark/benchmark-plot.py

Usage:
    python benchmark/benchmark.py
    python benchmark/benchmark.py --datasets Iris Friedman1 --algorithms SVC SVR \
        --quick-trials 5 --full-trials 10 --output-dir /tmp/bench     # smoke run
"""

import argparse
import csv
import os
import sys
import time
import warnings
from typing import Callable, NamedTuple

import numpy as np
import optuna
from sklearn.datasets import (
    load_iris, load_wine, load_diabetes, load_breast_cancer, make_classification, make_friedman1,
)
from sklearn.metrics import get_scorer
from sklearn.model_selection import (
    GroupShuffleSplit, train_test_split, cross_val_score,
)

# Default-parameter estimator classes
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import (
    LogisticRegression, LinearRegression, Ridge, RidgeClassifier, Lasso, ElasticNet,
    SGDClassifier, SGDRegressor, BayesianRidge, HuberRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.cross_decomposition import PLSRegression

# Optional dependencies (only imported when the package is installed; optuml's own
# *_AVAILABLE flags decide which algorithms are supported, so mirror them here).
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except ImportError:
    pass

try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:
    pass

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except ImportError:
    pass

from optuml import Optimizer
from optuml.chemometrics import PLSDA, TanimotoKernelRidge, TanimotoSVC, TanimotoSVR
from optuml.optuml import (
    ClassifierOptimizer,
    RegressorOptimizer,
    RoughSetClassifier,
    FRNNClassifier,
    FROVOCOClassifier,
    FRNNRegressor,
    _make_ebm,
    _make_imodels,
    _make_splitter,
)

# RDKit is needed only for the two toxicology datasets (SMILES input); everything
# else runs without it.
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDKIT_AVAILABLE = True
    RDLogger.DisableLog("rdApp.*")
except ImportError:
    RDKIT_AVAILABLE = False

# Suppress noisy warnings
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
CV_FOLDS = 5
QUICK_TRIALS = 20
FULL_TRIALS = 50
SAMPLER = "tpe"
PER_ALGO_TIMEOUT = 60  # seconds per optimization run

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "results")
TOX_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "examples", "tox"))



def _load_synthetic_classification():
    """Harder classification task: Iris/Wine/Breast Cancer are near-saturated
    (accuracy ~0.95-1.0 with defaults), which leaves little room to show tuning
    gains. Label noise, overlapping classes and uninformative features do."""
    return make_classification(
        n_samples=600, n_features=20, n_informative=6, n_redundant=4, n_classes=3,
        n_clusters_per_class=2, class_sep=0.8, flip_y=0.05, random_state=RANDOM_STATE,
    )


def _load_friedman1():
    """Non-linear regression (Friedman #1) with 5 noise features; offline and deterministic."""
    return make_friedman1(n_samples=500, n_features=10, noise=1.0, random_state=RANDOM_STATE)


# --- Toxicology datasets (SMILES -> RDKit features, grouped by scaffold) ------
# Same featurization and grouping as examples/tox/scaffold_cross_validation.ipynb.

MIN_BIT_COUNT = 10  # drop Morgan bits set in fewer molecules than this

_TOX_DESCRIPTORS = (
    "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "RingCount", "NumAromaticRings", "FractionCSP3", "HeavyAtomCount",
)


def _load_tox(filename):
    """SMILES/activity CSV -> (X, y, scaffold groups).

    Features: Morgan fingerprint (radius 2, 1024 bits, bits set in >= MIN_BIT_COUNT
    molecules) plus ten physicochemical descriptors. Groups: Bemis-Murcko scaffold,
    with each acyclic molecule in a group of its own (its scaffold string is empty,
    so lumping them together would declare hundreds of unrelated compounds a family).
    Rows with an unparsable SMILES or a non-numeric activity are dropped.
    """
    if not RDKIT_AVAILABLE:
        raise RuntimeError("RDKit is required for the toxicology datasets: conda install -c conda-forge rdkit")

    smiles, activity = [], []
    with open(os.path.join(TOX_DIR, filename), newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                value = float(row["activity"])
            except (TypeError, ValueError):
                continue  # malformed record (a few lines of tox24-ttr.csv are merged)
            smiles.append(row["SMILES"])
            activity.append(value)

    mols = [Chem.MolFromSmiles(s) for s in smiles]
    keep_rows = [i for i, m in enumerate(mols) if m is not None]
    mols = [mols[i] for i in keep_rows]
    y = np.array([activity[i] for i in keep_rows], dtype=float)

    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fp = np.array([morgan.GetFingerprintAsNumPy(m) for m in mols], dtype=np.uint8)
    keep_bits = fp.sum(axis=0) >= MIN_BIT_COUNT
    funcs = [getattr(Descriptors, name) for name in _TOX_DESCRIPTORS]
    desc = np.array([[f(m) for f in funcs] for m in mols], dtype=float)
    X = np.hstack([fp[:, keep_bits].astype(float), desc])

    scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) for m in mols]
    groups = np.array([s if s else f"acyclic_{i}" for i, s in enumerate(scaffolds)])

    dropped = len(smiles) - len(mols)
    print(f"    {filename}: {len(mols)} molecules "
          f"({dropped} unparsable dropped), {X.shape[1]} features, "
          f"{len(set(groups.tolist()))} scaffold groups")
    return X, y, groups


def _load_tox21():
    """Tox21 NR-AhR (aryl hydrocarbon receptor activation), binary classification."""
    X, y, groups = _load_tox("tox21-nr-ahr.csv")
    return X, y.astype(int), groups


def _load_tox24():
    """Tox24 TTR (transthyretin binding), regression."""
    return _load_tox("tox24-ttr.csv")


class Dataset(NamedTuple):
    """A benchmark dataset: a loader, the metric to optimize and score with, and
    whether the loader also returns group labels (grouped CV + grouped test split)."""

    load: Callable          # () -> (X, y) or (X, y, groups)
    scoring: str
    grouped: bool = False
    needs_rdkit: bool = False


CLASSIFICATION_DATASETS = {
    "Iris": Dataset(lambda: load_iris(return_X_y=True), "accuracy"),
    "Wine": Dataset(lambda: load_wine(return_X_y=True), "accuracy"),
    "Breast Cancer": Dataset(lambda: load_breast_cancer(return_X_y=True), "accuracy"),
    "Synthetic 3-class": Dataset(_load_synthetic_classification, "accuracy"),
    "Tox21 NR-AhR": Dataset(_load_tox21, "roc_auc", grouped=True, needs_rdkit=True),
}

REGRESSION_DATASETS = {
    "Diabetes": Dataset(lambda: load_diabetes(return_X_y=True), "r2"),
    "Friedman1": Dataset(_load_friedman1, "r2"),
    "Tox24 TTR": Dataset(_load_tox24, "r2", grouped=True, needs_rdkit=True),
}

# The benchmarked algorithms are whatever OptuML supports in this environment
# (optional packages appear only when installed), so new algorithms are picked up
# automatically.
CLASSIFIER_NAMES = list(ClassifierOptimizer._get_supported_algorithms())
REGRESSOR_NAMES = list(RegressorOptimizer._get_supported_algorithms())

# name -> factory(random_state) building the *default-hyperparameter* estimator:
# library defaults plus the same fixed, non-tuned settings OptuML uses (iteration
# caps, verbosity off, EBM's _EBM_FIXED, ...), so only the tuned values differ.
DEFAULT_FACTORIES = {
    "PLSDA": lambda rs: PLSDA(),
    "TanimotoSVC": lambda rs: TanimotoSVC(random_state=rs),
    "TanimotoSVR": lambda rs: TanimotoSVR(),
    "TanimotoKernelRidge": lambda rs: TanimotoKernelRidge(),
    # --- classifiers ---
    "SVC": lambda rs: SVC(),
    "KNeighborsClassifier": lambda rs: KNeighborsClassifier(),
    "RandomForestClassifier": lambda rs: RandomForestClassifier(random_state=rs),
    "ExtraTreesClassifier": lambda rs: ExtraTreesClassifier(random_state=rs),
    "AdaBoostClassifier": lambda rs: AdaBoostClassifier(random_state=rs),
    "GradientBoostingClassifier": lambda rs: GradientBoostingClassifier(random_state=rs),
    "HistGradientBoostingClassifier": lambda rs: HistGradientBoostingClassifier(random_state=rs),
    "MLPClassifier": lambda rs: MLPClassifier(max_iter=1000, random_state=rs),
    "GaussianNB": lambda rs: GaussianNB(),
    "QDA": lambda rs: QDA(),
    "LDA": lambda rs: LDA(),
    "GaussianProcessClassifier": lambda rs: GaussianProcessClassifier(random_state=rs),
    "LinearSVC": lambda rs: LinearSVC(max_iter=5000, random_state=rs),
    "LogisticRegression": lambda rs: LogisticRegression(max_iter=1000, random_state=rs),
    "RidgeClassifier": lambda rs: RidgeClassifier(),
    "DecisionTreeClassifier": lambda rs: DecisionTreeClassifier(random_state=rs),
    "SGDClassifier": lambda rs: SGDClassifier(max_iter=1000, tol=1e-3, random_state=rs),
    "RoughSetClassifier": lambda rs: RoughSetClassifier(),
    "CatBoostClassifier": lambda rs: CatBoostClassifier(verbose=False, allow_writing_files=False, random_state=rs),
    "XGBClassifier": lambda rs: XGBClassifier(eval_metric="logloss", verbosity=0, random_state=rs),
    "LGBMClassifier": lambda rs: LGBMClassifier(verbosity=-1, random_state=rs),
    "FRNNClassifier": lambda rs: FRNNClassifier(),
    "FROVOCOClassifier": lambda rs: FROVOCOClassifier(),
    "ExplainableBoostingClassifier": lambda rs: _make_ebm("classifier", rs),
    "RuleFitClassifier": lambda rs: _make_imodels("RuleFitClassifier", rs),
    "FIGSClassifier": lambda rs: _make_imodels("FIGSClassifier", rs),
    # --- regressors ---
    "SVR": lambda rs: SVR(),
    "KNeighborsRegressor": lambda rs: KNeighborsRegressor(),
    "RandomForestRegressor": lambda rs: RandomForestRegressor(random_state=rs),
    "ExtraTreesRegressor": lambda rs: ExtraTreesRegressor(random_state=rs),
    "AdaBoostRegressor": lambda rs: AdaBoostRegressor(random_state=rs),
    "GradientBoostingRegressor": lambda rs: GradientBoostingRegressor(random_state=rs),
    "HistGradientBoostingRegressor": lambda rs: HistGradientBoostingRegressor(random_state=rs),
    "MLPRegressor": lambda rs: MLPRegressor(max_iter=1000, random_state=rs),
    "LinearRegression": lambda rs: LinearRegression(),
    "Ridge": lambda rs: Ridge(),
    "Lasso": lambda rs: Lasso(max_iter=5000),
    "ElasticNet": lambda rs: ElasticNet(max_iter=5000),
    "DecisionTreeRegressor": lambda rs: DecisionTreeRegressor(random_state=rs),
    "SGDRegressor": lambda rs: SGDRegressor(max_iter=1000, tol=1e-3, random_state=rs),
    "GaussianProcessRegressor": lambda rs: GaussianProcessRegressor(random_state=rs),
    "KernelRidge": lambda rs: KernelRidge(),
    "PLSRegression": lambda rs: PLSRegression(max_iter=1000),
    "BayesianRidge": lambda rs: BayesianRidge(),
    "HuberRegressor": lambda rs: HuberRegressor(max_iter=1000),
    "LinearSVR": lambda rs: LinearSVR(dual=True, max_iter=5000, random_state=rs),
    "CatBoostRegressor": lambda rs: CatBoostRegressor(verbose=False, allow_writing_files=False, random_state=rs),
    "XGBRegressor": lambda rs: XGBRegressor(verbosity=0, random_state=rs),
    "LGBMRegressor": lambda rs: LGBMRegressor(verbosity=-1, random_state=rs),
    "FRNNRegressor": lambda rs: FRNNRegressor(),
    "ExplainableBoostingRegressor": lambda rs: _make_ebm("regressor", rs),
    "RuleFitRegressor": lambda rs: _make_imodels("RuleFitRegressor", rs),
    "FIGSRegressor": lambda rs: _make_imodels("FIGSRegressor", rs),
}


def check_factories():
    """Fail loudly if a supported algorithm has no default-estimator factory."""
    missing = [n for n in CLASSIFIER_NAMES + REGRESSOR_NAMES if n not in DEFAULT_FACTORIES]
    if missing:
        raise RuntimeError(
            "benchmark.py has no default-estimator factory for supported algorithm(s): "
            + ", ".join(missing)
            + ". Add them to DEFAULT_FACTORIES so they are not silently skipped."
        )


check_factories()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_cv(task, grouped=False):
    """Same shuffled, seeded splitter OptuML builds for an int ``cv``."""
    return _make_splitter(CV_FOLDS, task == "classification", RANDOM_STATE, grouped=grouped)


def _unpack(loaded):
    """Loader output -> (X, y, groups|None)."""
    X, y, *rest = loaded
    return X, y, rest[0] if rest else None


def _split(X, y, groups, task):
    """80/20 hold-out. With groups, whole groups are held out (GroupShuffleSplit), so
    the test set is new chemistry rather than analogues of the training molecules."""
    if groups is None:
        stratify = y if task == "classification" else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
        )
        return X_train, X_test, y_train, y_test, None
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
                       .split(X, y, groups))
    return X[train], X[test], y[train], y[test], groups[train]


def score_default(algo_name, X_train, y_train, X_test, y_test, scoring, task, groups=None):
    """Evaluate an algorithm with default hyperparameters.

    The default estimator is wrapped with OptuML's own scaling logic (StandardScaler
    pipeline and target standardization where applicable), so the comparison
    against OptuML measures hyperparameter tuning only, not preprocessing.
    """
    model = DEFAULT_FACTORIES[algo_name](RANDOM_STATE)
    inner = Optimizer(algorithm=algo_name, random_state=RANDOM_STATE)._optimizer
    model = inner._wrap_model(model, X_train)
    cv = _make_cv(task, grouped=groups is not None)
    t0 = time.time()
    cv_scores = cross_val_score(model, X_train, y_train, groups=groups, cv=cv, scoring=scoring)
    model.fit(X_train, y_train)
    test_score = get_scorer(scoring)(model, X_test, y_test)
    elapsed = time.time() - t0
    return cv_scores.mean(), test_score, elapsed


def score_optuml(algorithm, X_train, y_train, X_test, y_test, scoring, cv, n_trials, groups=None):
    """Evaluate an algorithm with OptuML optimization."""
    opt = Optimizer(
        algorithm=algorithm,
        n_trials=n_trials,
        cv=cv,
        scoring=scoring,
        random_state=RANDOM_STATE,
        sampler=SAMPLER,
        timeout=PER_ALGO_TIMEOUT,
        cv_timeout=30,
    )
    t0 = time.time()
    opt.fit(X_train, y_train, groups=groups)
    # Not opt.score(): sklearn's score() is always accuracy / R^2, which would not be
    # comparable with a CV score measured in another metric (e.g. roc_auc).
    test_score = get_scorer(scoring)(opt, X_test, y_test)
    elapsed = time.time() - t0
    return opt.best_score_, opt.best_score_std_, test_score, elapsed, opt.study_


def study_trajectory(study):
    """Per-trial rows: trial number, CV value (NaN if the trial failed / was pruned),
    best-so-far CV value and seconds since the study started."""
    trials = sorted(study.trials, key=lambda t: t.number)
    starts = [t.datetime_start for t in trials if t.datetime_start is not None]
    t_start = min(starts) if starts else None
    maximize = study.direction == optuna.study.StudyDirection.MAXIMIZE
    best = float("nan")
    rows = []
    for t in trials:
        complete = t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
        value = float(t.value) if complete else float("nan")
        if complete and (np.isnan(best) or (value > best if maximize else value < best)):
            best = value
        elapsed = (
            (t.datetime_complete - t_start).total_seconds()
            if t.datetime_complete is not None and t_start is not None else float("nan")
        )
        rows.append({
            "trial": t.number + 1,
            "state": t.state.name,
            "value": value,
            "best_so_far": best,
            "elapsed_s": elapsed,
        })
    return rows


def run_algo(algo_name, task, X_train, y_train, X_test, y_test, scoring, groups=None):
    """Run default + quick + full for a single algorithm, with progress output."""
    sys.stdout.write(f"  {algo_name}... ")
    sys.stdout.flush()

    errors = {}
    # Default
    started = time.monotonic()
    try:
        def_cv, def_test, def_time = score_default(
            algo_name, X_train, y_train, X_test, y_test, scoring, task, groups)
    except Exception as e:
        def_cv, def_test, def_time = float("nan"), float("nan"), time.monotonic() - started
        errors["default_error"] = f"{type(e).__name__}: {e}"
        sys.stdout.write(f"[default failed: {e}] ")

    # OptuML quick
    started = time.monotonic()
    try:
        quick_cv, _, quick_test, quick_time, _ = score_optuml(
            algo_name, X_train, y_train, X_test, y_test, scoring, CV_FOLDS, QUICK_TRIALS, groups)
    except Exception as e:
        quick_cv, quick_test, quick_time = float("nan"), float("nan"), time.monotonic() - started
        errors["quick_error"] = f"{type(e).__name__}: {e}"
        sys.stdout.write(f"[quick failed: {e}] ")

    # OptuML full
    trajectory = []
    full_cv_std = float("nan")
    started = time.monotonic()
    try:
        full_cv, full_cv_std, full_test, full_time, study = score_optuml(
            algo_name, X_train, y_train, X_test, y_test, scoring, CV_FOLDS, FULL_TRIALS, groups)
        trajectory = study_trajectory(study)
    except Exception as e:
        full_cv, full_test, full_time = float("nan"), float("nan"), time.monotonic() - started
        errors["full_error"] = f"{type(e).__name__}: {e}"
        sys.stdout.write(f"[full failed: {e}] ")
    full_n_trials = sum(1 for r in trajectory if r["state"] == "COMPLETE")

    total_time = def_time + quick_time + full_time
    print(f"done ({total_time:.1f}s)")

    return {
        "algorithm": algo_name,
        "scoring": scoring,
        "grouped": int(groups is not None),
        "def_cv": def_cv,
        "def_test": def_test,
        "quick_cv": quick_cv,
        "quick_test": quick_test,
        "full_cv": full_cv,
        "full_cv_std": full_cv_std,
        "full_test": full_test,
        "full_n_trials": full_n_trials,
        "quick_trials": QUICK_TRIALS,
        "full_trials": FULL_TRIALS,
        "time_s": total_time,
        "sampler": SAMPLER,
        "timeout_s": PER_ALGO_TIMEOUT,
        "seed": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "default_s": def_time,
        "quick_s": quick_time,
        "full_s": full_time,
        **errors,
    }, trajectory


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "dataset", "task", "scoring", "grouped", "algorithm", "def_cv", "def_test",
    "quick_cv", "quick_test", "full_cv", "full_cv_std", "full_test",
    "full_n_trials", "quick_trials", "full_trials", "time_s",
    "sampler", "timeout_s", "seed", "cv_folds", "default_s", "quick_s", "full_s",
    "default_error", "quick_error", "full_error",
]
TRIAL_FIELDS = ["dataset", "task", "algorithm", "trial", "state", "value", "best_so_far", "elapsed_s"]


def save_csv(rows, path, fields=CSV_FIELDS, quiet=False):
    """Write benchmark rows to a CSV file, atomically (tmp file + rename)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    if not quiet:
        print(f"Saved: {path}")


def checkpoint(all_records, all_trials, quiet=True):
    """Persist results so far.

    Called after every algorithm: a full run is many hours and a single wedged
    algorithm used to lose every result, because the CSVs were written only
    after the last dataset.
    """
    save_csv(all_records, os.path.join(OUTPUT_DIR, "benchmark_results.csv"), quiet=quiet)
    save_csv(all_trials, os.path.join(OUTPUT_DIR, "benchmark_trials.csv"), TRIAL_FIELDS, quiet=quiet)


def _run_dataset(task, ds_name, X_train, y_train, X_test, y_test, scoring, algo_names,
                 all_records, all_trials, groups=None):
    for algo_name in algo_names:
        record, trajectory = run_algo(algo_name, task, X_train, y_train, X_test, y_test, scoring, groups)
        tag = {"dataset": ds_name, "task": task, "algorithm": algo_name}
        all_records.append({**record, **tag})
        all_trials.extend({**row, **tag} for row in trajectory)
        checkpoint(all_records, all_trials)


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------


def _run_task_benchmark(task, datasets, algo_names, all_records, all_trials):
    header = f"{task.upper()} BENCHMARK"
    print(("\n" if task == "regression" else "") + "=" * 115)
    print(header)
    print("=" * 115)

    for ds_name, ds in datasets.items():
        if ds.needs_rdkit and not RDKIT_AVAILABLE:
            print(f"\n--- {ds_name}: skipped (RDKit not installed) ---")
            continue
        print(f"\n--- {ds_name} ---")
        X, y, groups = _unpack(ds.load())
        X_train, X_test, y_train, y_test, g_train = _split(X, y, groups, task)

        shape = f"n={len(X)}, features={X.shape[1]}"
        if task == "classification":
            shape += f", classes={len(np.unique(y))}"
        split_kind = "grouped (GroupShuffleSplit hold-out, group-aware CV)" if groups is not None else "random"
        print(f"    {shape}, split: {split_kind}")
        print(f"    Scoring: {ds.scoring}, CV folds: {CV_FOLDS}, timeout: {PER_ALGO_TIMEOUT}s per run\n")

        _run_dataset(task, ds_name, X_train, y_train, X_test, y_test, ds.scoring,
                     algo_names, all_records, all_trials, groups=g_train)


def run_classification_benchmark(all_records, all_trials):
    """Run benchmark on classification datasets, appending records to all_records."""
    _run_task_benchmark("classification", CLASSIFICATION_DATASETS, CLASSIFIER_NAMES,
                        all_records, all_trials)


def run_regression_benchmark(all_records, all_trials):
    """Run benchmark on regression datasets, appending records to all_records."""
    _run_task_benchmark("regression", REGRESSION_DATASETS, REGRESSOR_NAMES,
                        all_records, all_trials)


def _parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sampler", choices=("tpe", "random"), default=SAMPLER)
    ap.add_argument("--timeout", type=float, default=PER_ALGO_TIMEOUT,
                    help="Soft time limit in seconds per optimization run")
    ap.add_argument("--datasets", nargs="+", help="subset of dataset names (default: all)")
    ap.add_argument("--algorithms", nargs="+", help="subset of algorithm names (default: all supported)")
    ap.add_argument("--quick-trials", type=int, default=QUICK_TRIALS)
    ap.add_argument("--full-trials", type=int, default=FULL_TRIALS)
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    return ap.parse_args()


def _apply_args(args):
    global QUICK_TRIALS, FULL_TRIALS, OUTPUT_DIR, CLASSIFIER_NAMES, REGRESSOR_NAMES
    global CLASSIFICATION_DATASETS, REGRESSION_DATASETS, SAMPLER, PER_ALGO_TIMEOUT
    if min(args.timeout, args.quick_trials, args.full_trials) <= 0:
        sys.exit("Timeout and trial counts must be positive")
    SAMPLER, PER_ALGO_TIMEOUT = args.sampler, args.timeout
    QUICK_TRIALS, FULL_TRIALS, OUTPUT_DIR = args.quick_trials, args.full_trials, args.output_dir
    if args.datasets:
        known = set(CLASSIFICATION_DATASETS) | set(REGRESSION_DATASETS)
        unknown = set(args.datasets) - known
        if unknown:
            sys.exit(f"Unknown dataset(s): {sorted(unknown)}; choose from {sorted(known)}")
        CLASSIFICATION_DATASETS = {k: v for k, v in CLASSIFICATION_DATASETS.items() if k in args.datasets}
        REGRESSION_DATASETS = {k: v for k, v in REGRESSION_DATASETS.items() if k in args.datasets}
    if args.algorithms:
        unknown = set(args.algorithms) - set(CLASSIFIER_NAMES) - set(REGRESSOR_NAMES)
        if unknown:
            sys.exit(f"Unknown or unavailable algorithm(s): {sorted(unknown)}")
        CLASSIFIER_NAMES = [a for a in CLASSIFIER_NAMES if a in args.algorithms]
        REGRESSOR_NAMES = [a for a in REGRESSOR_NAMES if a in args.algorithms]


if __name__ == "__main__":
    _apply_args(_parse_args())
    all_records, all_trials = [], []
    run_classification_benchmark(all_records, all_trials)
    run_regression_benchmark(all_records, all_trials)

    print()
    csv_path = os.path.join(OUTPUT_DIR, "benchmark_results.csv")
    checkpoint(all_records, all_trials, quiet=False)
    print("\nTo generate plots and markdown run:")
    print(f"  python benchmark/benchmark-plot.py {csv_path}")
