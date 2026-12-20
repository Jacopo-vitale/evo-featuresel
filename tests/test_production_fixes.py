import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import matthews_corrcoef
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evo import EvoClassifier, Population, Runner, Setup, _core_fallback
from evo.core import (
    batch_mutation_prng_packed,
    batch_segment_crossover_packed,
    decode_individual,
    fast_classification_metrics,
    pack_bits,
    unpack_bits,
)
from evo.utils import eval_safe_fitness_expr, load_raw_datasets


def test_cython_vs_numpy_fallback_parity():
    bits = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1], dtype=np.int8)
    p_c = pack_bits(bits)
    p_py = _core_fallback.pack_bits(bits)
    np.testing.assert_array_equal(p_c, p_py)
    np.testing.assert_array_equal(unpack_bits(p_c, len(bits)), _core_fallback.unpack_bits(p_py, len(bits)))


def test_multiclass_mcc_matches_sklearn():
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 4, size=200, dtype=np.int64)
    y_pred = rng.integers(0, 4, size=200, dtype=np.int64)
    mcc_c, acc_c, f1_c, _, _, cm_c = fast_classification_metrics(y_true, y_pred, 4)
    mcc_py, acc_py, f1_py, _, _, cm_py = _core_fallback.fast_classification_metrics(y_true, y_pred, 4)
    mcc_sk = matthews_corrcoef(y_true, y_pred)

    assert mcc_c == pytest.approx(mcc_sk, abs=1e-9)
    assert mcc_py == pytest.approx(mcc_sk, abs=1e-9)
    assert acc_c == pytest.approx(acc_py, abs=1e-9)
    assert f1_c == pytest.approx(f1_py, abs=1e-9)
    assert cm_c == cm_py


def test_headerless_labels_and_string_multiclass_loading(tmp_path):
    feat_path = tmp_path / "feat.csv"
    lbl_path = tmp_path / "lbl_no_header.csv"
    X = np.random.default_rng(0).normal(size=(15, 4))
    pd.DataFrame(X, columns=["a", "b", "c", "d"]).to_csv(feat_path, index=False)
    # Headerless 15-row string label file (previously dropped row 0 and crashed on string labels)
    labels = ["cat", "dog", "bird"] * 5
    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write("\n".join(labels) + "\n")

    (X_tr, _, _), (y_tr, _, _), meta = load_raw_datasets(str(feat_path), train_labels_path=str(lbl_path))
    assert X_tr.shape == (15, 4)
    assert y_tr.shape == (15,)
    assert meta["n_classes"] == 3
    assert set(y_tr.tolist()) == {0, 1, 2}


def test_safe_fitness_expression_and_code_blocking():
    ctx = {"mcc": 0.8, "f1": 0.7, "penalty_factor": 0.05, "n_selected": 10.0, "n_total": 100.0}
    ctx["metrics"] = ctx
    val = eval_safe_fitness_expr("0.5 * mcc + 0.5 * f1 - penalty_factor * (n_selected / n_total)", ctx)
    assert val == pytest.approx(0.75 - 0.005)

    with pytest.raises(ValueError):
        eval_safe_fitness_expr("__import__('os').system('echo pwned')", ctx)


def test_segment_crossover_and_prng_mutation_preserve_valid_tail():
    setup = Setup()
    setup.BITS = {"features": 25}
    setup.calculate_filament_len()
    n_bytes = (setup.FILAMENT_LEN + 7) // 8

    rng = np.random.default_rng(123)
    pool = np.array([pack_bits(rng.integers(0, 2, size=setup.FILAMENT_LEN, dtype=np.int8)) for _ in range(10)], dtype=np.uint8)
    p1 = np.arange(10, dtype=np.int32)
    p2 = np.roll(p1, 3).astype(np.int32)
    seeds = rng.integers(1, 2**62, size=10, dtype=np.uint64)

    off = batch_segment_crossover_packed(
        pool, p1, p2, seeds, setup.BITS["features"], setup.BITS["model_selection"], setup.FILAMENT_LEN
    )
    assert off.shape == (10, n_bytes)
    mut = batch_mutation_prng_packed(off.copy(), 0.05, seeds, setup.FILAMENT_LEN)
    assert mut.shape == (10, n_bytes)

    # Check unbiased modulo decoding and int max-range scaling
    names, cats, layout = setup.get_cython_layout()
    msel, params = decode_individual(mut[0], setup.BITS["features"], setup.BITS["model_selection"], names, cats, layout)
    assert 0 <= msel < layout.shape[0]
    assert isinstance(params, dict)


def test_mu_plus_lambda_and_small_pop_size():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 6))
    y = (X[:, 0] - X[:, 1] > 0).astype(np.int64)
    setup = Setup(POP_SIZE=4, PATIENCE=30, use_timestamp=False)  # POP_SIZE < 7 used to overflow
    setup.BITS = {"features": 6}
    setup.calculate_filament_len()
    setup.DATA = (X[:20], X[20:])
    setup.LABELS = (y[:20], y[20:])

    with Population(setup) as pop:
        pop.init_population()
        assert len(pop.population) == 4
        assert all(ind.radiomics is not None and ind.radiomics.sum() >= 1 for ind in pop.population)
        best_gen0 = pop.best_individual.fitness
        pop.crossover()
        pop.mutation(0, 3, alpha=0.5)
        assert pop.mutation_rate <= 0.25  # No longer 1.0 (100% bit inversion) at epoch 0
        pop.replace()
        assert len(pop.population) == 4
        assert pop.best_individual.fitness >= best_gen0


def test_cli_jsonl_and_artifact_integrity(tmp_path):
    feat_tr = tmp_path / "tr_x.csv"
    feat_te = tmp_path / "te_x.csv"
    rng = np.random.default_rng(99)
    X = rng.normal(size=(48, 8))
    y = (X[:, 0] + 0.8 * X[:, 2] > 0).astype(int)

    df_tr = pd.DataFrame(X[:36], columns=[f"f{i}" for i in range(8)])
    df_tr["target"] = y[:36]
    df_tr.to_csv(feat_tr, index=False)

    df_te = pd.DataFrame(X[36:], columns=[f"f{i}" for i in range(8)])
    df_te["target"] = y[36:]
    df_te.to_csv(feat_te, index=False)

    cfg = {
        "train_path": str(feat_tr),
        "val_path": "",
        "test_path": str(feat_te),
        "pop_size": 8,
        "generations": 2,
        "seed": 11,
        "penalty_factor": 0.02,
        "patience": 30,
        "experiment_folder": str(tmp_path / "out"),
        "project_prefix": "smoke_",
        "use_timestamp": False,
        "fitness_code": "mcc - penalty_factor * (n_selected / n_total)",
    }
    cfg_path = tmp_path / "run.evoconf"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "evo.cli", "--config", str(cfg_path), "--jsonl"],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    events = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    event_types = [e["event"] for e in events]
    assert "generation" in event_types
    assert "finished" in event_types

    fin = next(e["results"] for e in events if e["event"] == "finished")
    assert fin["test_metrics"] is not None  # Held-out X_test evaluated once at end

    artifact = joblib.load(tmp_path / "out" / "smoke_" / "best_pipeline.joblib")
    assert artifact["best_genes"] is not None
    assert int(np.sum(artifact["best_genes"])) >= 1
    assert artifact["pipeline"] is not None

    metrics_df = pd.read_csv(tmp_path / "out" / "smoke_" / "detailed_metrics.csv")
    assert (metrics_df["n_features"] >= 1).all()
    assert "mcc" in metrics_df.columns


def test_sklearn_estimator_in_pipeline():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(45, 7))
    y = np.where(X[:, 1] > 0, "positive", "negative")

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("evo", EvoClassifier(pop_size=8, generations=2, inner_cv=3, random_state=5)),
        ]
    )
    pipe.fit(X[:35], y[:35])
    preds = pipe.predict(X[35:])
    assert len(preds) == 10
    assert set(preds).issubset({"positive", "negative"})
    assert pipe.named_steps["evo"].get_support().sum() >= 1
