# GEMINI.md - evo-featuresel

## Project Overview
**evo-featuresel** is a high-performance **Binary Evolutionary Algorithm (EA)** package for joint feature selection, model selection, and hyperparameter optimization. Core bit-packed operators and classification metrics run in **C/Cython** with **OpenMP** (`nogil`), paired with a persistent **zero-copy `SharedMemory` `pebble.ProcessPool`**.

### Architecture
- **`evo/core.pyx`** (with pure-NumPy parity in **`evo/_core_fallback.py`**): MSB-first bit-packed genome storage (`pack_bits`, `unpack_bits`, `count_set_bits_packed`), `SplitMix64` geometric-skip OpenMP mutation (`batch_mutation_prng_packed`), 64-bit segment-aware uniform crossover (`batch_segment_crossover_packed`), dynamic phenotype decoder (`decode_individual`), and single-pass binary & multiclass Gorodkin MCC (`fast_classification_metrics`).
- **`evo/fitness.py`**: Zero-`exec` AST fitness compiler (`compile_safe_fitness`) and 6-scenario pre-flight validator (`validate_fitness_code`).
- **`evo/individual.py`**: Candidate evaluation across single validation splits or inner Stratified K-Fold CV lists with exact inner-fold cutoff racing, `allow_unsafe_code=False` safe defaults, and `n_jobs=1` estimator instantiation.
- **`evo/population.py`**: Manages one persistent `pebble.ProcessPool` + Fortran-contiguous `multiprocessing.shared_memory` views across all generations, caches raw genomes and canonical phenotypes (`bytes`/`tuple -> scalar metrics`), dispatches tasks LPT-ordered, avoids pickling fitted models over IPC, and executes tournament selection, segment crossover, $p_0 \to 1/L$ mutation decay, and $(\mu + \lambda)$ deduplicated survival.
- **`evo/runner.py`**: Single unified experiment orchestrator (`Runner`, `execute_experiment`) handling single-split runs, leak-free Nested Stratified K-Fold CV (including leak-free PCA/LDA inner folds), multi-seed stability runs, held-out test evaluation, and full `sklearn.pipeline.Pipeline` (`best_pipeline.joblib`) + `manifest.json` serialization.
- **`evo/sklearn.py`**: `EvoClassifier` (`ClassifierMixin`, `@available_if` `predict_proba`/`decision_function`) and pure unscaled `EvoFeatureSelector` (`SelectorMixin`).
- **`evo/cli.py`** (`cli_main.py`): First-class CLI (`evo-featuresel`) supporting `--config .evoconf`, CLI overrides, `--jsonl` telemetry streaming, and cooperative `SIGINT` / stdin `STOP` cancellation.
- **`evo/gui/`** (`main.py`): Optional PySide6 + Matplotlib dashboard (`evo-featuresel-gui`, installed via `pip install ".[gui]"`) layered directly over `python -m evo.cli --jsonl` via an isolated child subprocess.

---

## Building, Running, and Testing

### Build C Extensions
```bash
python setup.py build_ext --inplace
```
`setup.py` detects MSVC (`/O2 /openmp`), Linux GCC/Clang (`-O3 -fopenmp`), and macOS AppleClang (probing `-Xpreprocessor -fopenmp -lomp` with automatic single-threaded `-O3` fallback).

### Running
- **CLI**: `evo-featuresel` or `python cli_main.py`
- **GUI**: `evo-featuresel-gui` or `python main.py`
- **Benchmarks**: `python tools/benchmark.py` and `python tools/verify_parallelism.py`
- **Tests**: `python -m pytest tests/`

---

## Development Conventions
- **Zero Data Leakage**: Always fit `SimpleImputer`, `StandardScaler`/`MinMaxScaler`, and `PCA`/`LDA` strictly inside training splits (`fit_transform_splits` / `_build_inner_folds`). Never evolve on held-out `X_test` or in-sample `(X_train, X_train)`.
- **Scalar-Only Worker IPC**: Never return fitted estimators or prediction arrays from `pebble` worker processes; refit `best_individual` once in the main process via `Runner.finalize_best()`.
- **CLI-First Parity**: Any new experiment option must be added to `execute_experiment` / `evo/cli.py` (`.evoconf` schema) first; the GUI communicates with the engine exclusively through `.evoconf` + `--jsonl`.
