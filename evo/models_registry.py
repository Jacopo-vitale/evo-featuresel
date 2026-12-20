import copy
import importlib
import importlib.util
import json
import os
from typing import Tuple

from sklearn.base import BaseEstimator, is_classifier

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
            "enabled": False,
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
                "loss": {"enabled": False, "bits": 1, "type": "categorical", "values": ["log_loss", "exponential"]},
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
            "enabled": True,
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
    if not import_path or "." not in import_path:
        return False
    if allow_unsafe:
        return True
    return import_path.startswith(TRUSTED_MODEL_PREFIXES)


def resolve_estimator_class(import_path: str, allow_unsafe: bool = False) -> Tuple[type, bool, bool]:
    """
    Safely imports and validates an estimator class from a dotted import path.
    Blocks untrusted modules, CWD shadow modules when allow_unsafe=False, and
    non-classifier callables.
    """
    if not is_trusted_import_path(import_path, allow_unsafe=allow_unsafe):
        raise ValueError(
            f"Untrusted model import_path '{import_path}'. Enable allow_unsafe_code to load custom modules."
        )

    module_name, class_name = import_path.rsplit(".", 1)
    if not allow_unsafe:
        root_pkg = module_name.split(".", 1)[0]
        spec = importlib.util.find_spec(root_pkg)
        if spec is None:
            raise ImportError(f"Package '{root_pkg}' for '{import_path}' is not installed.")
        origin = getattr(spec, "origin", None)
        if origin:
            abs_origin = os.path.abspath(origin)
            cwd = os.path.abspath(os.getcwd())
            in_site = ("site-packages" in abs_origin) or ("dist-packages" in abs_origin)
            if not in_site and (abs_origin == cwd or abs_origin.startswith(cwd + os.sep)):
                raise ValueError(
                    f"Blocked local CWD shadow module '{abs_origin}' for trusted prefix '{root_pkg}'. "
                    "Enable allow_unsafe_code to import local modules."
                )

    module = importlib.import_module(module_name)
    model_class = getattr(module, class_name)
    if not isinstance(model_class, type):
        raise ValueError(f"Import path '{import_path}' does not resolve to a class.")
    if not allow_unsafe and not issubclass(model_class, BaseEstimator):
        raise ValueError(
            f"Model '{import_path}' is not a scikit-learn BaseEstimator. "
            "Enable allow_unsafe_code to allow custom estimators."
        )

    instance = model_class()
    if not allow_unsafe and not is_classifier(instance):
        raise ValueError(
            f"Model '{import_path}' is not a scikit-learn classifier. "
            "Enable allow_unsafe_code to allow non-classifier estimators."
        )

    params = instance.get_params()
    supports_rs = "random_state" in params
    supports_n_jobs = "n_jobs" in params
    return model_class, supports_rs, supports_n_jobs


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
