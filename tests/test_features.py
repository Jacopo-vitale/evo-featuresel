import numpy as np
import pandas as pd
import pytest

from evo.individual import Individual
from evo.runner import execute_experiment
from evo.utils import Setup, evo_core, get_default_individual_config, preprocessing_general


def test_preprocessing_separate_labels(tmp_path):
    feat_path = tmp_path / "feat.csv"
    label_path = tmp_path / "label.csv"

    rng = np.random.default_rng(0)
    df_feat = pd.DataFrame(rng.standard_normal((10, 5)), columns=[f"f{i}" for i in range(5)])
    df_label = pd.DataFrame(rng.integers(0, 2, 10), columns=["label"])

    df_feat.to_csv(feat_path, index=False)
    df_label.to_csv(label_path, index=False)

    data, labels = preprocessing_general(str(feat_path), None, None, train_labels_path=str(label_path))

    X_train, X_val, X_test = data
    y_train, y_val, y_test = labels

    assert X_train.shape == (10, 5)
    assert y_train.shape == (10,)
    assert X_val is None
    assert X_test is None


def test_fast_binary_metrics_accuracy():
    y_true = np.array([1, 0, 1, 0, 1], dtype=np.int64)
    y_pred = np.array([1, 0, 1, 0, 1], dtype=np.int64)

    mcc, acc, f1, prec, recall, cm = evo_core.fast_binary_metrics(y_true, y_pred)

    assert acc == 1.0
    assert mcc == 1.0
    assert f1 == 1.0
    assert prec == 1.0
    assert recall == 1.0
    assert cm == [[2, 0], [0, 3]]


def test_fast_binary_metrics_mismatch():
    y_true = np.array([1, 1, 1, 1, 0], dtype=np.int64)
    y_pred = np.array([0, 0, 0, 0, 1], dtype=np.int64)

    mcc, acc, f1, prec, recall, cm = evo_core.fast_binary_metrics(y_true, y_pred)

    assert acc == 0.0
    assert mcc == -1.0
    assert f1 == 0.0
    assert prec == 0.0
    assert recall == 0.0
    assert cm == [[0, 1], [4, 0]]


def test_individual_fitness_eval_uses_cython_metrics():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((20, 10))
    y = np.array([0, 1] * 10, dtype=np.int64)
    DATA = (X, X)
    LABELS = (y, y)

    setup = Setup()
    setup.BITS = {"features": 10}
    setup.calculate_filament_len()
    layout = setup.get_cython_layout()
    enabled_models = [m for m in setup.INDIVIDUAL_CONFIG["models"] if m["enabled"]]

    genes = np.ones(setup.FILAMENT_LEN, dtype=np.int8)

    ind = Individual(
        setup.FILAMENT_LEN,
        genes,
        setup.BITS,
        ".",
        42,
        cython_layout=layout,
        enabled_models=enabled_models,
    )
    ind.fitness_eval(DATA, LABELS)

    assert -2.0 <= ind.fitness <= 1.0
    assert hasattr(ind, "cm")
    assert isinstance(ind.cm, list)


def test_execute_experiment_nested_cv_smoke(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.standard_normal((40, 8))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    df["target"] = y
    csv_path = tmp_path / "train.csv"
    df.to_csv(csv_path, index=False)

    res = execute_experiment(
        {
            "train_path": str(csv_path),
            "pop_size": 8,
            "generations": 2,
            "cv_folds": 2,
            "workers": 2,
            "seed": 42,
            "experiment_folder": str(tmp_path / "exp"),
            "project_prefix": "cv_smoke_",
            "use_timestamp": False,
            "individual_config": get_default_individual_config(),
        },
        enable_console_log=False,
    )

    assert res is not None
    assert "fitness" in res
    assert "std_mcc" in res
    assert len(res["folds"]) == 2
    assert (tmp_path / "exp" / "cv_smoke_" / "cv_summary.json").exists()


if __name__ == "__main__":
    pytest.main([__file__])
