"""Regression tests for v1.0 security, Cython/fallback bounds, speed kernels, and sklearn compliance."""
import math
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from evo import _core_fallback
from evo.fitness import UnsafeFitnessError, validate_fitness_code
from evo.individual import Individual
from evo.models_registry import resolve_estimator_class
from evo.runner import execute_experiment
from evo.sklearn import EvoClassifier, EvoFeatureSelector
from evo.utils import HAS_CYTHON_CORE, Setup, evo_core, load_raw_datasets


def _backends():
    backends = [_core_fallback]
    if HAS_CYTHON_CORE:
        backends.append(evo_core)
    return backends


@pytest.mark.parametrize("mod", _backends())
def test_core_bounds_validation(mod):
    p1 = np.array([0xAA, 0x55], dtype=np.uint8)
    p2 = np.array([0xFF, 0x00], dtype=np.uint8)

    with pytest.raises(ValueError):
        mod.fast_crossover_packed(p1, p2, -1, 16)
    with pytest.raises(ValueError):
        mod.fast_crossover_packed(p1, p2, 17, 16)
    with pytest.raises(ValueError):
        mod.fast_binary_to_decimal_packed(p1, 0, 63)
    with pytest.raises(ValueError):
        mod.fast_binary_to_decimal_packed(p1, -1, 4)
    with pytest.raises(ValueError):
        mod.fast_binary_metrics(np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int64))
    with pytest.raises(ValueError):
        mod.fast_classification_metrics(np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64), 0)

    # Out-of-range labels skipped cleanly without corrupting Gorodkin denominator
    yt = np.array([0, 1, 2, 99], dtype=np.int64)
    yp = np.array([0, 1, 2, 99], dtype=np.int64)
    mcc, acc, f1, prec, rec, cm = mod.fast_classification_metrics(yt, yp, 3)
    assert mcc == pytest.approx(1.0)
    assert acc == pytest.approx(1.0)


def test_cython_and_fallback_prng_and_popcount_parity():
    if not HAS_CYTHON_CORE:
        pytest.skip("Cython core not built")

    rng = np.random.default_rng(123)
    total_bits = 131
    n_bytes = (total_bits + 7) // 8
    pool = rng.integers(0, 256, size=(12, n_bytes), dtype=np.uint8)
    p1_idx = rng.integers(0, 12, size=10, dtype=np.int32)
    p2_idx = rng.integers(0, 12, size=10, dtype=np.int32)
    seeds = rng.integers(1, 2**63 - 1, size=10, dtype=np.uint64)

    # 1. Segment crossover parity (64-bit chunks + n_models modulo check)
    out_c = evo_core.batch_segment_crossover_packed(pool, p1_idx, p2_idx, seeds, 100, 3, total_bits, 5)
    out_py = _core_fallback.batch_segment_crossover_packed(pool, p1_idx, p2_idx, seeds, 100, 3, total_bits, 5)
    assert np.array_equal(out_c, out_py)

    # 2. Geometric-skip mutation parity (mut_rate < 0.05)
    m_c = out_c.copy()
    m_py = out_py.copy()
    evo_core.batch_mutation_prng_packed(m_c, 0.01, seeds, total_bits)
    _core_fallback.batch_mutation_prng_packed(m_py, 0.01, seeds, total_bits)
    assert np.array_equal(m_c, m_py)

    # 3. Popcount parity
    for row in m_c:
        assert evo_core.count_set_bits_packed(row, 100) == _core_fallback.count_set_bits_packed(row, 100)


def test_security_defaults_and_classifier_enforcement():
    # Regressor must be rejected in safe mode
    with pytest.raises(ValueError, match="not a scikit-learn classifier"):
        resolve_estimator_class("sklearn.linear_model.Ridge", allow_unsafe=False)

    # Arbitrary non-class callable must be rejected
    with pytest.raises(ValueError):
        resolve_estimator_class("sklearn.utils.check_array", allow_unsafe=False)

    # Negative MCC dry-run catches sqrt(mcc) pre-flight
    with pytest.raises(UnsafeFitnessError):
        validate_fitness_code("sqrt(mcc)")

    # Individual defaults allow_unsafe_code=False
    setup = Setup()
    setup.BITS = {"features": 4}
    setup.calculate_filament_len()
    ind = Individual(setup.FILAMENT_LEN, np.ones(setup.FILAMENT_LEN, dtype=np.int8), setup.BITS, ".", 42)
    assert ind.allow_unsafe_code is False


def test_missing_csv_paths_fail_fast(tmp_path):
    csv_path = tmp_path / "train.csv"
    pd.DataFrame({"f0": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 0, 1]}).to_csv(csv_path, index=False)

    # Missing label_path must raise FileNotFoundError instead of silently using last feature as target
    with pytest.raises(FileNotFoundError):
        load_raw_datasets(str(csv_path), train_labels_path=str(tmp_path / "typo_labels.csv"))

    # Missing test_path must raise FileNotFoundError instead of silently skipping held-out eval
    with pytest.raises(FileNotFoundError):
        load_raw_datasets(str(csv_path), test_path=str(tmp_path / "typo_test.csv"))


def test_sklearn_classifier_and_selector_contracts():
    rng = np.random.default_rng(99)
    X = rng.standard_normal((36, 8))
    y = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(int)

    # EvoClassifier handles random_state=None, n_jobs=1, and negative custom fitness <= -1.0
    clf = EvoClassifier(
        pop_size=6,
        generations=1,
        inner_cv=2,
        n_jobs=1,
        random_state=None,
        fitness_code="mcc - 5.0",
    )
    clf.fit(X, y)
    assert clf.best_estimator_ is not None
    assert clf.best_score_ <= -1.0
    preds = clf.predict(X)
    assert preds.shape == (36,)

    # EvoFeatureSelector returns unscaled selected columns cleanly inside a Pipeline
    pipe = Pipeline(
        [
            ("sel", EvoFeatureSelector(pop_size=6, generations=1, inner_cv=2, n_jobs=1, scaler="Standard", random_state=7)),
            ("clf", LogisticRegression()),
        ]
    )
    pipe.fit(X, y)
    X_sel = pipe.named_steps["sel"].transform(X)
    # Verify transform() returned raw unscaled columns from X
    support = pipe.named_steps["sel"].get_support()
    assert np.allclose(X_sel, X[:, support])
    assert pipe.predict(X).shape == (36,)


def test_leak_free_pca_and_lda_inner_cv(tmp_path):
    rng = np.random.default_rng(7)
    X = rng.standard_normal((48, 10))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
    df["target"] = y
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    for mode in ({"pca": True, "lda": False}, {"pca": False, "lda": True}):
        res = execute_experiment(
            {
                "train_path": str(csv_path),
                "pop_size": 6,
                "generations": 1,
                "cv_folds": 2,
                "workers": 1,
                "seed": 42,
                "fitness_code": "balanced_acc - 0.05 * feature_ratio",
                "experiment_folder": str(tmp_path / f"exp_{mode['pca']}"),
                "use_timestamp": False,
                **mode,
            },
            enable_console_log=False,
        )
        assert res is not None
        assert math.isfinite(res["fitness"])
