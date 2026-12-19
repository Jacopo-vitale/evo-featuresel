import copy
import json
import os

TRUSTED_MODEL_PREFIXES = ("sklearn.", "xgboost.", "lightgbm.", "catboost.")

USER_MODELS_PATH = os.environ.get(
    "EVO_USER_MODELS_PATH",
    os.path.join(os.path.expanduser("~"), ".evo_featuresel_models.json"),
)


def _default_models():
    return [
        {
            "id": 0,
            "name": "RandomForestClassifier",
            "enabled": True,
            "import_path": "sklearn.ensemble.RandomForestClassifier",
            "params": {
                "n_estimators": {"enabled": True, "bits": 9, "type": "int", "min": 2, "max": 513},
                "criterion": {"enabled": True, "bits": 2, "type": "categorical", "values": ["gini", "entropy", "log_loss"]},
            },
        },
        {
            "id": 1,
            "name": "SVC",
            "enabled": True,
            "import_path": "sklearn.svm.SVC",
            "params": {
                "C": {"enabled": True, "type": "float", "bits_mantissa": 3, "bits_exponent": 3, "bits_sign": 1},
                "kernel": {"enabled": True, "bits": 2, "type": "categorical", "values": ["linear", "poly", "rbf", "sigmoid"]},
                "degree": {"enabled": True, "bits": 3, "type": "int", "min": 1, "max": 8},
            },
        },
        {
            "id": 2,
            "name": "GradientBoostingClassifier",
            "enabled": True,
            "import_path": "sklearn.ensemble.GradientBoostingClassifier",
            "params": {
                "n_estimators": {"enabled": True, "bits": 8, "type": "int", "min": 10, "max": 265},
                "max_depth": {"enabled": True, "bits": 2, "type": "int", "min": 2, "max": 5},
                "loss": {"enabled": True, "bits": 1, "type": "categorical", "values": ["log_loss", "exponential"]},
            },
        },
        {
            "id": 3,
            "name": "ExtraTreesClassifier",
            "enabled": True,
            "import_path": "sklearn.ensemble.ExtraTreesClassifier",
            "params": {
                "n_estimators": {"enabled": True, "bits": 9, "type": "int", "min": 2, "max": 513},
                "criterion": {"enabled": True, "bits": 2, "type": "categorical", "values": ["gini", "entropy", "log_loss"]},
            },
        },
        {
            "id": 4,
            "name": "LogisticRegression",
            "enabled": False,
            "import_path": "sklearn.linear_model.LogisticRegression",
            "params": {
                "C": {"enabled": True, "type": "float", "bits_mantissa": 3, "bits_exponent": 3, "bits_sign": 1},
                "fit_intercept": {"enabled": True, "bits": 1, "type": "categorical", "values": [True, False]},
                "max_iter": {"enabled": True, "bits": 7, "type": "int", "min": 50, "max": 300},
            },
        },
        {
            "id": 5,
            "name": "KNeighborsClassifier",
            "enabled": False,
            "import_path": "sklearn.neighbors.KNeighborsClassifier",
            "params": {
                "n_neighbors": {"enabled": True, "bits": 5, "type": "int", "min": 1, "max": 32},
                "weights": {"enabled": True, "bits": 1, "type": "categorical", "values": ["uniform", "distance"]},
                "metric": {"enabled": True, "bits": 2, "type": "categorical", "values": ["euclidean", "manhattan", "minkowski", "chebyshev"]},
            },
        },
    ]


MODELS_REGISTRY = _default_models()


def is_trusted_import_path(import_path: str, allow_unsafe: bool = False) -> bool:
    if allow_unsafe:
        return bool(import_path and "." in import_path)
    return bool(import_path and import_path.startswith(TRUSTED_MODEL_PREFIXES))


def reload_registry():
    """Reloads MODELS_REGISTRY by merging built-in defaults with USER_MODELS_PATH."""
    defaults = copy.deepcopy(_default_models())
    if os.path.exists(USER_MODELS_PATH):
        try:
            with open(USER_MODELS_PATH, "r", encoding="utf-8") as f:
                user_models = json.load(f)
            next_id = len(defaults)
            for m in user_models:
                entry = copy.deepcopy(m)
                entry["id"] = next_id
                next_id += 1
                defaults.append(entry)
        except Exception as e:
            print(f"Error loading {USER_MODELS_PATH}: {e}")

    MODELS_REGISTRY[:] = defaults


reload_registry()
