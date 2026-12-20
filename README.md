# evo-featuresel

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![C/Cython Optimized](https://img.shields.io/badge/core-C/Cython-red.svg)](https://cython.org/)
[![OpenMP Parallel](https://img.shields.io/badge/parallel-OpenMP-orange.svg)](https://www.openmp.org/)

High-performance **Binary Evolutionary Algorithm** for joint feature selection, classifier selection, and hyperparameter optimization, accelerated with **C/Cython**, **OpenMP**, **Fortran column-major `SharedMemory`**, **inner-fold cutoff racing**, and **canonical phenotype memoization**.

---

## Key Features

- **C/Cython + OpenMP Bit-Packed Engine**: MSB-first `uint8` bit-packed chromosomes (8x smaller than byte arrays), $O(P)$ geometric-skip `SplitMix64` PRNG mutation for sparse $p_m \to 1/L$ rates, 64-bit word segment-aware uniform crossover, bit-packed popcount, and single-pass binary & Gorodkin multiclass MCC in C (`nogil`). Automatically falls back to pure NumPy (`evo/_core_fallback.py`) when no C compiler is available.
- **High-Throughput Worker Pool**: Spawns one persistent `pebble.ProcessPool` attached to read-only Fortran-contiguous (`order='F'`) `multiprocessing.shared_memory` views, deduplicates both raw genomes and canonical decoded phenotypes, dispatches tasks Longest-Processing-Time-First (LPT), prunes dominated inner-CV candidates after Fold 0 via exact cutoff racing, and exchanges `<128 bytes` of scalar telemetry per candidate.
- **Leak-Free Scientific Evaluation**: Fits optional `SimpleImputer`, `StandardScaler`/`MinMaxScaler`, and `PCA`/`LDA` strictly inside training splits; supports **Nested Stratified K-Fold Cross-Validation**, automatic 3-fold inner Stratified CV when no explicit validation CSV is given, and one-shot held-out test evaluation.
- **Safe Personalized Fitness Functions**: Zero-`exec` stdlib AST sandbox (`evo/fitness.py`) supporting expressions, multi-line formulas, and `def custom_fitness(...)` with 6-scenario pre-flight dry-run validation.
- **Three Clean Interfaces**:
  1. **Scikit-Learn Estimator API**: `EvoClassifier` (`ClassifierMixin`, `@available_if` `predict_proba` / `decision_function`) and `EvoFeatureSelector` (pure unscaled `SelectorMixin` column selector for `Pipeline`).
  2. **First-Class Headless CLI** (`evo-featuresel`): `.evoconf` configuration files, `--demo` instant run, `--workers`, `--validate-fitness`, `--jsonl` telemetry streaming, and reproducibility `manifest.json`.
  3. **Optional PySide6 Dashboard** (`evo-featuresel-gui`, `pip install ".[gui]"`): Okabe-Ito colorblind-safe Pareto frontier + convergence telemetry, Light/Dark theme (`Ctrl+T`), 1-click PDF/SVG/PNG publication figure export, and isolated CLI subprocess execution.

---

## Installation

### Headless Core & CLI (Linux / macOS / Windows / HPC Clusters)
```bash
pip install .
```
For local editable development with in-place Cython compilation:
```bash
pip install -e ".[dev]"
```

### With Interactive Desktop Dashboard (`PySide6` + `matplotlib`)
```bash
pip install ".[gui]"
```
*(If no C compiler is installed, `setup.py` automatically skips native compilation and installs the pure-NumPy fallback.)*

---

## Usage

### 1. Scikit-Learn Python API
```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from evo import EvoClassifier, EvoFeatureSelector

# Option A: Joint feature + model + hyperparameter search as a classifier
clf = EvoClassifier(
    pop_size=40,
    generations=15,
    penalty_factor=0.01,
    scaler="Standard",
    impute=True,
    n_jobs=4,
    random_state=42,
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
selected_mask = clf.get_support()

# Option B: Pure unscaled feature selector composed with any downstream model
pipe = Pipeline([
    ("sel", EvoFeatureSelector(pop_size=30, generations=10, scaler="Standard", random_state=42)),
    ("clf", LogisticRegression(max_iter=1000)),
])
pipe.fit(X_train, y_train)
```

### 2. Command-Line Interface (CLI)
Try immediately with the built-in demo dataset:
```bash
evo-featuresel --demo --pop_size 20 --generations 5
```

Run on a single CSV (last column = target label) or separate feature/label CSVs:
```bash
evo-featuresel --train_feat train.csv --test_feat test.csv \
               --pop_size 50 --generations 20 --cv_folds 5 --workers 4 \
               --scaler Standard --impute --penalty 0.01
```

Validate a custom fitness formula before launching workers:
```bash
evo-featuresel --fitness "balanced_acc - penalty_factor * feature_ratio" --validate-fitness
```

Run from a saved `.evoconf` file (or stream JSONL telemetry):
```bash
evo-featuresel --config my_experiment.evoconf --jsonl
```

#### Key CLI Flags & Environment Variables
- **Datasets**: `--train_feat`, `--train_labels`, `--val_feat`, `--val_labels`, `--test_feat`, `--test_labels`, `--demo`
- **Evolution**: `--pop_size`, `--generations`, `--seed`, `--alpha`, `--penalty`, `--patience` (default `120`s), `--workers`, `--cv_folds`, `--robustness_runs`, `--early-stopping-folds` / `--no-early-stopping-folds`
- **Preprocessing**: `--impute` / `--no-impute`, `--scaler {None,Standard,MinMax}`, `--pca`, `--lda`
- **Search Space & Fitness**: `--individual_config`, `--fitness`, `--validate-fitness`, `--allow-unsafe-code`
- **Output & IPC**: `--exp_folder`, `--prefix`, `--no_timestamp`, `--jsonl`, `--watch-stdin`
- **Environment**: `EVO_MAX_WORKERS` (override default worker count), `EVO_USER_MODELS_PATH` (custom user models JSON path), `EVO_REQUIRE_CYTHON=1` (fail build if C compiler is missing).

### 3. Interactive GUI Dashboard
```bash
evo-featuresel-gui
# or in a local clone:
python main.py
```

---

## Output Artifacts

Each completed run writes a reproducible folder under `experiment/<prefix><timestamp>/`:
- `best_pipeline.joblib`: Complete fitted `sklearn.pipeline.Pipeline` (`preprocessor -> feature_selector -> classifier`), selected indices, feature names, `LabelEncoder`, and held-out test metrics.
- `manifest.json`: Python/NumPy/scikit-learn versions, Cython status, dataset SHA-256 hashes, seed, and full `selected_features` list.
- `detailed_metrics.csv`: Ranked population metrics (`fitness`, `mcc`, `acc`, `f1`, `precision`, `recall`, `n_features`, `model_type`, `params`).
- `config.evoconf` & `config_summary.txt`: Exact replayable experiment configuration.
- `cv_summary.json` (when `cv_folds > 1`): Per-fold and mean ± SD outer Nested-CV scores.

---

## Genome & Default Classifiers

Each bit-packed chromosome encodes three segments:
- **Features Segment** (`[0 .. N_features)`): Binary feature inclusion mask.
- **Model Segment** (`ceil(log2(N_enabled_models))` bits):
  - **Enabled by default**: `RandomForestClassifier`, `GradientBoostingClassifier`, `ExtraTreesClassifier`, `KNeighborsClassifier`.
  - **Built-in optional (disabled by default)**: `SVC`, `LogisticRegression`.
  - **Custom classifiers**: Register additional estimators via GUI or `~/.evo_featuresel_models.json`.
- **Hyperparameter Segment**: Discretized `int`, `categorical`, and log-uniform `float` parameters.

---

## Benchmarking & Testing

```bash
python tools/benchmark.py
python -m pytest tests/ -v
```

---

## Project Structure

```text
evo-featuresel/
├── evo/
│   ├── __init__.py          # Top-level exports (EvoClassifier, EvoFeatureSelector, Runner, Population, Setup)
│   ├── core.pyx             # Cython + OpenMP bit-packed operators, geometric-skip mutation & MCC
│   ├── _core_fallback.py    # Pure-NumPy fallback with SplitMix64 & bounds parity
│   ├── fitness.py           # Zero-exec AST fitness compiler & 6-scenario pre-flight validator
│   ├── sklearn.py           # Scikit-learn EvoClassifier & pure EvoFeatureSelector
│   ├── individual.py        # Phenotype decoding, inner-fold cutoff racing, and estimator instantiation
│   ├── population.py        # Persistent Fortran-order SharedMemory ProcessPool, LPT dispatch & caching
│   ├── runner.py            # Unified single-run, leak-free Nested CV, and pipeline artifact writer
│   ├── models_registry.py   # Built-in & user model registry with safe classifier validation
│   ├── utils.py             # Leak-free data loading, demo CSV generator, and Setup config
│   ├── cli.py               # First-class CLI & isolated FD-1 --jsonl telemetry streamer
│   └── gui/                 # Optional PySide6 dashboard with Okabe-Ito Pareto plots & Light/Dark themes
├── tests/                   # Unit, security, Cython/fallback parity, and integration tests
├── tools/                   # Benchmarks & GUI smoke test
├── .github/workflows/       # Cross-platform CI tests & cibuildwheel release builds
├── setup.py                 # Compiler-aware Cython/OpenMP build with automatic fallback
└── pyproject.toml           # Package metadata, optional [gui]/[dev] extras, and console scripts
```

## License

MIT License — see [LICENSE](LICENSE).
