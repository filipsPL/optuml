# Benchmark results

- [tables](results/benchmark_results.md)
- [csv source](results/benchmark_results.csv) / [per-trial trajectories](results/benchmark_trials.csv)
- [plots](results/)

## Running

```bash
python benchmark/benchmark.py                 # full run: all datasets x all supported algorithms
python benchmark/benchmark-plot.py            # plots + markdown from results/*.csv

# quick smoke run on a subset
python benchmark/benchmark.py --datasets Iris Friedman1 --algorithms SVC SVR \
    --quick-trials 5 --full-trials 10 --output-dir /tmp/bench
python benchmark/benchmark-plot.py /tmp/bench/benchmark_results.csv
```

## Plots

- `benchmark_<dataset>.png`: absolute held-out score (default → quick → full) next to the
  gain over default (CV gain bars, test gain diamonds).
- `convergence_<dataset>.png`: per algorithm, best-so-far CV score minus default CV score vs trial number.
- `convergence_summary.png`: median/IQR of that gain across algorithms, per dataset, i.e. how many
  trials are needed to collect most of the gain.
- `gain_heatmap.png`: held-out test gain, algorithm × dataset.

## Notes

- The benchmarked algorithms are taken from `ClassifierOptimizer` / `RegressorOptimizer` `_get_supported_algorithms()`, so optional packages that are installed are included automatically.
- Datasets: Iris, Wine, Breast Cancer, a synthetic 3-class problem (`make_classification` with label noise; the real ones are near-saturated, which hides tuning gains), Tox21 NR-AhR, Diabetes, Friedman #1 and Tox24 TTR.
- The two toxicology datasets come from `examples/tox/` as SMILES plus an activity value and need RDKit
  (they are skipped with a message if it is not installed). They are featurized exactly as
  `examples/tox/scaffold_cross_validation.ipynb` does — Morgan fingerprint (radius 2, 1024 bits, bits set in
  at least 10 molecules) plus ten physicochemical descriptors — and are **grouped by Bemis–Murcko scaffold**:
  the hold-out split is a `GroupShuffleSplit` and `groups=` is passed to `fit`, so a chemical series sits
  entirely on one side of every fold boundary and the scores describe unseen chemistry rather than
  recognised analogues. Tox21 NR-AhR is scored with `roc_auc` (imbalanced binary endpoint), Tox24 TTR with `r2`.
- Each dataset carries its own metric (`scoring` column of the CSV). Both the default baseline and OptuML are
  evaluated on the held-out set with that same scorer, not with `.score()`, which is always accuracy / R².
- The default-hyperparameter baseline is scaled exactly like OptuML (StandardScaler pipeline for scale-sensitive algorithms, target standardization for some regressors) and uses the same shuffled, seeded CV splitter (group-aware where groups are given), so the comparison measures hyperparameter tuning only.
- OptuML evaluates the defaults as its first trial, so CV gain cannot be negative by construction (unless that trial times out).
- CV gain is optimistically biased (it is the best of many trials on the same folds); the held-out test gain is the honest number.

## Comparing sampling strategies

Use separate output directories and the same trial caps, dataset and time limit.

```bash
for sampler in tpe random; do
    python benchmark/benchmark.py --datasets Iris Diabetes \
        --algorithms PLSDA TanimotoSVC TanimotoSVR TanimotoKernelRidge \
        --sampler "$sampler" --timeout 60 --quick-trials 20 --full-trials 50 \
        --output-dir "/tmp/optuml-$sampler"
done
```

Both searches start with the default configuration. For trial comparisons, allow
enough time and check `full_n_trials`. For time comparisons, raise the trial caps
so that the time limit usually binds. The timeout is soft and a running trial may
finish after the limit. The CSV includes sampler, seed, fold count, time limit,
phase durations and failure messages. Historical CSV files predate those columns.
The archived reports describe the earlier candidate set and have been regenerated
without rerunning model fits.
