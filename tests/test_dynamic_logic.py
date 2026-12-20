import json
import math
import numpy as np
import pytest

import evo.models_registry as registry_mod
from evo.individual import Individual, _MODEL_CACHE, _get_compiled_fitness
from evo.utils import Setup, evo_core


def test_user_model_registry_merging(tmp_path, monkeypatch):
    tmp_user_models = tmp_path / "user_models.json"
    monkeypatch.setattr(registry_mod, "USER_MODELS_PATH", str(tmp_user_models))

    try:
        custom_model = {
            "name": "MockClassifier",
            "enabled": True,
            "import_path": "sklearn.naive_bayes.GaussianNB",
            "params": {},
        }
        tmp_user_models.write_text(json.dumps([custom_model]), encoding="utf-8")
        registry_mod.reload_registry()

        names = [m["name"] for m in registry_mod.MODELS_REGISTRY]
        assert "MockClassifier" in names
        mock_entry = next(m for m in registry_mod.MODELS_REGISTRY if m["name"] == "MockClassifier")
        assert mock_entry["id"] >= 6
    finally:
        if tmp_user_models.exists():
            tmp_user_models.unlink()
        registry_mod.reload_registry()


def test_custom_fitness_execution_and_caching():
    _get_compiled_fitness.cache_clear()

    custom_code = """
def custom_fitness(y_true, y_pred, n_total, n_selected, metrics):
    return 999.0
"""
    setup = Setup()
    setup.BITS = {"features": 10}
    setup.calculate_filament_len()
    layout = setup.get_cython_layout()
    enabled_models = [m for m in setup.INDIVIDUAL_CONFIG["models"] if m["enabled"]]

    unpacked = np.zeros(setup.FILAMENT_LEN, dtype=np.int8)
    unpacked[0] = 1
    genes = evo_core.pack_bits(unpacked)

    ind = Individual(
        setup.FILAMENT_LEN,
        genes,
        setup.BITS,
        ".",
        42,
        cython_layout=layout,
        enabled_models=enabled_models,
        fitness_code=custom_code,
    )

    rng = np.random.default_rng(42)
    DATA = (rng.standard_normal((12, 10)), rng.standard_normal((6, 10)))
    LABELS = (np.array([0, 1] * 6, dtype=np.int64), np.array([0, 1] * 3, dtype=np.int64))

    ind.fitness_eval(DATA, LABELS)
    assert ind.fitness == 999.0
    assert _get_compiled_fitness.cache_info().currsize >= 1

    # Second eval hits LRU cache
    ind.fitness_eval(DATA, LABELS)
    assert _get_compiled_fitness.cache_info().hits >= 1


def test_model_instantiation_caching():
    _MODEL_CACHE.clear()

    import_path = "sklearn.ensemble.RandomForestClassifier"
    setup = Setup()
    setup.BITS = {"features": 10}
    setup.calculate_filament_len()
    layout = setup.get_cython_layout()
    enabled_models = [m for m in setup.INDIVIDUAL_CONFIG["models"] if m["enabled"]]

    unpacked = np.zeros(setup.FILAMENT_LEN, dtype=np.int8)
    unpacked[0] = 1
    genes = evo_core.pack_bits(unpacked)

    ind1 = Individual(
        setup.FILAMENT_LEN,
        genes,
        setup.BITS,
        ".",
        42,
        cython_layout=layout,
        enabled_models=enabled_models,
    )

    rng = np.random.default_rng(7)
    DATA = (rng.standard_normal((12, 10)), rng.standard_normal((6, 10)))
    LABELS = (np.array([0, 1] * 6, dtype=np.int64), np.array([0, 1] * 3, dtype=np.int64))

    ind1.fitness_eval(DATA, LABELS)

    assert (import_path, False) in _MODEL_CACHE
    cached_class, supports_rs, _ = _MODEL_CACHE[(import_path, False)]
    assert cached_class.__name__ == "RandomForestClassifier"
    assert supports_rs is True


def test_float_decoding_precision():
    setup = Setup()
    for m in setup.INDIVIDUAL_CONFIG["models"]:
        m["enabled"] = m["name"] == "SVC"

    setup.BITS = {"features": 8}
    setup.calculate_filament_len()

    # Log-uniform float decoding: m=5 (3 bits -> 5/8 = 0.625), s=1 (-1.0), e=2 -> 10 ** (-2.625)
    start = setup.BITS["features"] + setup.BITS["model_selection"]
    unpacked = np.zeros(setup.FILAMENT_LEN, dtype=np.int8)
    unpacked[start : start + 3] = [1, 0, 1]  # m = 5
    unpacked[start + 3] = 1                  # s = -1
    unpacked[start + 4 : start + 7] = [0, 1, 0]  # e = 2

    packed = evo_core.pack_bits(unpacked)
    layout = setup.get_cython_layout()
    enabled_models = [m for m in setup.INDIVIDUAL_CONFIG["models"] if m["enabled"]]

    ind = Individual(
        setup.FILAMENT_LEN,
        packed,
        setup.BITS,
        ".",
        42,
        cython_layout=layout,
        enabled_models=enabled_models,
    )
    ind.ensure_phenotype()
    assert ind.model_param["C"] == pytest.approx(math.pow(10.0, -(2.0 + 5.0 / 8.0)))


if __name__ == "__main__":
    pytest.main([__file__])
