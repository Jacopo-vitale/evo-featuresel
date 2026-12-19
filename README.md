# evo-featuresel

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![C/Cython Optimized](https://img.shields.io/badge/core-C/Cython-red.svg)](https://cython.org/)
[![OpenMP Parallel](https://img.shields.io/badge/parallel-OpenMP-orange.svg)](https://www.openmp.org/)

High-performance **Binary Evolutionary Algorithm** for joint feature selection, classifier selection, and hyperparameter optimization, accelerated with **C/Cython**, **OpenMP**, and **zero-copy shared-memory multiprocessing**.

---

## Key Features

- **C/Cython + OpenMP Kernel**: Bit-packed `uint8` chromosomes (8x smaller than byte arrays), in-register `SplitMix64` PRNG mutation, segment-aware uniform crossover, and single-pass binary/multiclass Matthews Correlation Coefficient (MCC) in C (`nogil`). Includes an automatic pure-NumPy fallback when no C compiler is present.
- **Persistent Zero-Copy Worker Pool**: Spawns one persistent `pebble.ProcessPool` per experiment attached to read-only `multiprocessing.shared_memory` dataset views, caches evaluated bitstrings across generations, exchanges `<128 bytes` of scalar telemetry per genome, and enforces per-individual `PATIENCE` timeouts.
- **Leak-Free Scientific Evaluation**: Fits imputation, scaling, and optional PCA/LDA strictly inside training splits; supports **Nested Stratified K-Fold Cross-Validation**, automatic inner Stratified CV when no explicit validation CSV is given, and single-pass held-out test evaluation.
- **Three Clean Interfaces**:
  1. **Scikit-Learn Estimator API** (`EvoClassifier`, `EvoFeatureSelector`) compatible with `sklearn.pipeline.Pipeline` and `cross_validate`.
  2. **First-Class Headless CLI** (`evo-featuresel`) with `.evoconf` config files, reproducibility `manifest.json`, and `--jsonl` live event streaming.
  3. **Optional PySide6 Dashboard** (`evo-featuresel-gui`, `pip install ".[gui]"`) running directly on top of the CLI subprocess for crash isolation and instant cancellation.

---

## Installation

### Headless Core & CLI (Linux / macOS / Windows / HPC Clusters)
```bash
pip install .
python setup.py build_ext --inplace
```

### With Interactive Desktop Dashboard (`PySide6` + `matplotlib`)
```bash
pip install ".[gui]"
python setup.py build_ext --inplace
```

---

## Usage

### 1. Scikit-Learn Python API
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from evo import EvoClassifier

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("evo", EvoClassifier(pop_size=50, generations=20, penalty_factor=0.01, random_state=42)),
])
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
selected_mask = pipe.named_steps["evo"].get_support()
```

### 2. Command-Line Interface (CLI)
```bash
evo-featuresel --train_feat mock_train_features.csv --train_labels mock_train_labels.csv \
               --val_feat mock_valid_features.csv --val_labels mock_valid_labels.csv \
               --pop_size 50 --generations 20 --penalty 0.01
```
Run from a saved `.evoconf` file (or stream JSONL telemetry):
```bash
evo-featuresel --config my_experiment.evoconf --cv_folds 5
```
*(In a local clone, `python cli_main.py` runs the same CLI.)*

### 3. Interactive GUI Dashboard
```bash
evo-featuresel-gui
# or in a local clone:
python main.py
```

---

## Genome & Evolutionary Operators

Each bit-packed chromosome encodes three segments:
- **Features Segment** (`[0 .. N_features)`): Binary feature inclusion mask.
- **Model Segment** (`ceil(log2(N_enabled_models))` bits): Classifier selection across `RandomForestClassifier`, `SVC`, `GradientBoostingClassifier`, `ExtraTreesClassifier`, `LogisticRegression`, `KNeighborsClassifier`, or user-registered estimators (`~/.evo_featuresel_models.json`).
- **Hyperparameter Segment**: Discretized `int`, `categorical`, and bounded `float` parameters.

Search uses $k=3$ **Tournament Selection**, **Segment-Aware Uniform Crossover** (crossing feature masks uniformly while preserving model-architecture parameter blocks across distinct model families), exponential per-bit mutation decay ($p_0 \to 1/L$), and $(\mu + \lambda)$ elitist survival with packed-genome deduplication.

---

## Benchmarking & Testing

```bash
python tools/benchmark.py
python tools/verify_parallelism.py
python -m pytest tests/
```

---

## Project Structure

```text
evo-featuresel/
├── evo/
│   ├── __init__.py          # Top-level exports (EvoClassifier, Runner, Population, Setup)
│   ├── core.pyx             # Cython + OpenMP bit-packed genetic operators & binary/multiclass MCC
│   ├── _core_fallback.py    # Pure-NumPy fallback when C compiler is unavailable
│   ├── sklearn.py           # Scikit-learn BaseEstimator + SelectorMixin + ClassifierMixin wrapper
│   ├── individual.py        # Phenotype decoding, safe AST fitness expressions, fold evaluation
│   ├── population.py        # Persistent SharedMemory ProcessPool, memoization cache, EA operators
│   ├── runner.py            # Unified single-run, Nested CV, robustness, and pipeline artifact writer
│   ├── models_registry.py   # Built-in & user model registry
│   ├── utils.py             # Leak-free data loading, fold preprocessing, and Setup config
│   ├── cli.py               # First-class CLI & --jsonl event streamer
│   └── gui/                 # Optional PySide6 dashboard driving `evo.cli --jsonl` via subprocess
├── tests/                   # Unit and integration test suite
├── tools/                   # Cython vs Python & parallelism benchmarks
├── cli_main.py              # Local CLI shim (`evo.cli:main`)
├── main.py                  # Local GUI shim (`evo.gui.app:main`)
├── setup.py                 # Cross-platform compiler-aware Cython/OpenMP build script
└── pyproject.toml           # Package metadata, optional [gui]/[dev] extras, and console scripts
```

## License

MIT License — see [LICENSE](LICENSE).
