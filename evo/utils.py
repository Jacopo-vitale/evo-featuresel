import copy
import datetime as dt
import hashlib
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, MinMaxScaler, StandardScaler

from evo.models_registry import MODELS_REGISTRY

try:
    from evo import core as evo_core
    HAS_CYTHON_CORE = True
except ImportError:
    from evo import _core_fallback as evo_core
    HAS_CYTHON_CORE = False
    warnings.warn(
        "Compiled Cython extension 'evo.core' not found; using pure-NumPy fallback. "
        "Run `python setup.py build_ext --inplace` for full C/OpenMP speed.",
        RuntimeWarning,
        stacklevel=2,
    )


def get_max_workers() -> int:
    """
    Returns optimal default worker count for ProcessPool.
    Caps default Windows `spawn` workers at 8 to prevent DLL/import thrashing
    (override anytime via EVO_MAX_WORKERS env var or --workers CLI flag).
    """
    env_w = os.environ.get("EVO_MAX_WORKERS")
    if env_w and env_w.isdigit() and int(env_w) >= 1:
        return min(int(env_w), 61) if sys.platform == "win32" else int(env_w)
    num_cpus = os.cpu_count() or 1
    if sys.platform == "win32":
        return min(num_cpus, 8)
    return num_cpus


from evo.fitness import UnsafeFitnessError, compile_safe_fitness, validate_fitness_code


def eval_safe_fitness_expr(expr: str, context: Dict[str, Any]) -> float:
    """Evaluates a fitness expression or formula via the zero-exec AST sandbox."""
    fn = compile_safe_fitness(expr)
    n_tot = int(context.get("n_total", 100))
    n_sel = int(context.get("n_selected", 10))
    dummy = np.zeros(1, dtype=np.int64)
    return fn(dummy, dummy, n_tot, n_sel, context)


# --- Dataset Loading & Leak-Free Fold Preprocessing ---

def file_sha256(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_single_split(feat_path: Optional[str], label_path: Optional[str] = None):
    if not feat_path:
        return None, None, None
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"Feature dataset file not found: '{feat_path}'.")
    if label_path and not os.path.exists(label_path):
        raise FileNotFoundError(f"Label file not found: '{label_path}'.")

    df_feat = pd.read_csv(feat_path)
    if label_path:
        X = df_feat.to_numpy(dtype=np.float64)
        feature_names = [str(c) for c in df_feat.columns]
        df_lbl = pd.read_csv(label_path)
        if len(df_lbl) != len(X):
            # Guard headerless single-column label CSVs where row 0 was eaten as header
            df_lbl_nohdr = pd.read_csv(label_path, header=None)
            if len(df_lbl_nohdr) == len(X):
                df_lbl = df_lbl_nohdr
        y = df_lbl.iloc[:, 0].to_numpy()
    else:
        if df_feat.shape[1] < 2:
            raise ValueError(
                f"Single-CSV dataset '{feat_path}' must have at least 2 columns (features + target in last column)."
            )
        X = df_feat.iloc[:, :-1].to_numpy(dtype=np.float64)
        feature_names = [str(c) for c in df_feat.columns[:-1]]
        y = df_feat.iloc[:, -1].to_numpy()

    if len(X) != len(y):
        raise ValueError(
            f"Sample count mismatch between features ({len(X)} rows in {feat_path}) "
            f"and labels ({len(y)} rows in {label_path or feat_path})."
        )
    return X, y, feature_names


def create_demo_csv(out_path: str, dataset: str = "synthetic", seed: int = 42) -> str:
    """Writes a small ready-to-run classification CSV (features + target column) for CLI/GUI demos."""
    from sklearn.datasets import make_classification

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    X, y = make_classification(
        n_samples=240,
        n_features=20,
        n_informative=6,
        n_redundant=4,
        n_classes=3 if dataset == "multiclass" else 2,
        n_clusters_per_class=1,
        random_state=seed,
    )
    cols = [f"feat_{i:02d}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df["target"] = y
    df.to_csv(out_path, index=False)
    return out_path


def load_raw_datasets(
    train_path: str,
    val_path: Optional[str] = None,
    test_path: Optional[str] = None,
    train_labels_path: Optional[str] = None,
    val_labels_path: Optional[str] = None,
    test_labels_path: Optional[str] = None,
):
    """Loads raw unscaled arrays and encodes target labels consistently without leakage."""
    X_train, y_train_raw, feature_names = _read_single_split(train_path, train_labels_path)
    if X_train is None:
        raise ValueError("Train dataset is required.")

    X_val, y_val_raw, _ = _read_single_split(val_path, val_labels_path)
    X_test, y_test_raw, _ = _read_single_split(test_path, test_labels_path)

    if X_val is not None and X_val.shape[1] != X_train.shape[1]:
        raise ValueError(f"Validation feature count ({X_val.shape[1]}) != Train ({X_train.shape[1]}).")
    if X_test is not None and X_test.shape[1] != X_train.shape[1]:
        raise ValueError(f"Test feature count ({X_test.shape[1]}) != Train ({X_train.shape[1]}).")

    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw).astype(np.int64)
    known_classes = set(le.classes_.tolist())
    if y_val_raw is not None:
        unseen_val = set(np.unique(y_val_raw).tolist()) - known_classes
        if unseen_val:
            raise ValueError(f"Validation labels contain classes unseen in training: {sorted(unseen_val)}")
    if y_test_raw is not None:
        unseen_test = set(np.unique(y_test_raw).tolist()) - known_classes
        if unseen_test:
            raise ValueError(f"Test labels contain classes unseen in training: {sorted(unseen_test)}")
    y_val = le.transform(y_val_raw).astype(np.int64) if y_val_raw is not None else None
    y_test = le.transform(y_test_raw).astype(np.int64) if y_test_raw is not None else None

    meta = {
        "feature_names": feature_names,
        "label_encoder": le,
        "classes": le.classes_.tolist(),
        "n_classes": len(le.classes_),
    }
    return (X_train, X_val, X_test), (y_train, y_val, y_test), meta


def build_preprocessor(
    scaler_type: str = "Standard",
    pca: bool = False,
    lda: bool = False,
    impute: bool = True,
    pca_components: Optional[Any] = None,
    lda_components: Optional[int] = None,
) -> Pipeline:
    """Builds a leak-free preprocessing Pipeline fitted strictly on training data and applied to val/test."""
    steps = []
    if impute:
        steps.append(("imputer", SimpleImputer()))

    st = (scaler_type or "None").strip()
    if st == "MinMax":
        steps.append(("scaler", MinMaxScaler()))
    elif st == "Standard":
        steps.append(("scaler", StandardScaler()))
    elif st.lower() in ("none", ""):
        pass
    else:
        raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Choose 'Standard', 'MinMax', or 'None'.")

    if pca:
        n_comp = 0.95 if pca_components is None else pca_components
        steps.append(("pca", PCA(n_components=n_comp)))
    elif lda:
        steps.append(("lda", LDA(n_components=lda_components)))

    if not steps:
        steps.append(("passthrough", FunctionTransformer(validate=False)))
    return Pipeline(steps)


def fit_transform_splits(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    X_test: Optional[np.ndarray] = None,
    pca: bool = False,
    lda: bool = False,
    scaler_type: str = "Standard",
    impute: bool = True,
    pca_components: Optional[Any] = None,
    lda_components: Optional[int] = None,
):
    """Fits preprocessing pipeline strictly on (X_train, y_train) and transforms val/test."""
    preproc = build_preprocessor(
        scaler_type=scaler_type,
        pca=pca,
        lda=lda,
        impute=impute,
        pca_components=pca_components,
        lda_components=lda_components,
    )
    X_tr = np.asarray(preproc.fit_transform(X_train, y_train), dtype=np.float64)
    X_v = np.asarray(preproc.transform(X_val), dtype=np.float64) if X_val is not None else None
    X_te = np.asarray(preproc.transform(X_test), dtype=np.float64) if X_test is not None else None
    return X_tr, X_v, X_te, preproc


def preprocessing_general(
    train_path,
    val_path,
    test_path,
    train_labels_path=None,
    val_labels_path=None,
    test_labels_path=None,
    pca=False,
    lda=False,
    scaler_type="Standard",
    impute=True,
):
    """Loads splits and fits preprocessing strictly on X_train (no leakage across val/test)."""
    (X_train, X_val, X_test), (y_train, y_val, y_test), _ = load_raw_datasets(
        train_path, val_path, test_path, train_labels_path, val_labels_path, test_labels_path
    )
    X_tr, X_v, X_te, _ = fit_transform_splits(
        X_train, y_train, X_val, X_test, pca=pca, lda=lda, scaler_type=scaler_type, impute=impute
    )
    return ((X_tr, X_v, X_te), (y_train, y_val, y_test))


def get_default_individual_config() -> Dict[str, Any]:
    return {"models": copy.deepcopy(MODELS_REGISTRY)}


@dataclass
class Setup:
    """Unified configuration and state container for evolutionary feature selection."""

    POP_SIZE: int = 50
    MUT_RATE: float = 0.05
    GENES: List[int] = field(default_factory=lambda: [0, 1])
    FILAMENT_LEN: int = 0
    DATA: Optional[Any] = None
    LABELS: Optional[Any] = None
    BITS: Dict[str, int] = field(default_factory=dict)
    DESCRIPTION: str = "Evolutionary Feature Selection Experiment"
    RANDOM_SEED: int = 42
    PENALTY_FACTOR: float = 0.01
    PATIENCE: int = 120
    MAX_WORKERS: Optional[int] = None
    EARLY_STOPPING_FOLDS: bool = True
    N_ROBUSTNESS_RUNS: int = 1
    N_CLASSES: int = 2
    ALLOW_UNSAFE_CODE: bool = False
    METADATA: Dict[str, Any] = field(default_factory=dict)

    INDIVIDUAL_CONFIG: Dict[str, Any] = field(default_factory=get_default_individual_config)
    FITNESS_CODE: Optional[str] = None

    experiment_folder: str = "experiment"
    project_prefix: str = ""
    use_timestamp: bool = True

    def __post_init__(self):
        if self.POP_SIZE < 1:
            raise ValueError(f"POP_SIZE must be >= 1, got {self.POP_SIZE}.")
        if self.PATIENCE <= 0:
            raise ValueError(f"PATIENCE must be > 0, got {self.PATIENCE}.")
        if not self.INDIVIDUAL_CONFIG or "models" not in self.INDIVIDUAL_CONFIG:
            self.INDIVIDUAL_CONFIG = get_default_individual_config()

        folder_name = self.project_prefix
        if self.use_timestamp:
            folder_name += dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        if not folder_name:
            folder_name = "latest_run"

        self.project_folder = os.path.join(self.experiment_folder, folder_name)
        self._cached_layout_key = None
        self._cached_layout = None
        self.seed_all(self.RANDOM_SEED)

    def ensure_project_folder(self) -> str:
        os.makedirs(self.project_folder, exist_ok=True)
        return self.project_folder

    def calculate_filament_len(self) -> int:
        enabled_models = [m for m in self.INDIVIDUAL_CONFIG["models"] if m.get("enabled", True)]
        if not enabled_models:
            raise ValueError("At least one model must be enabled in INDIVIDUAL_CONFIG.")

        n_features = self.BITS.get("features", 0)
        n_models = len(enabled_models)
        model_sel_bits = int(np.ceil(np.log2(n_models))) if n_models > 1 else 0

        max_param_bits = 0
        for model in enabled_models:
            model_bits = 0
            for p_data in model["params"].values():
                if p_data.get("enabled", True):
                    if p_data["type"] == "float":
                        model_bits += p_data["bits_mantissa"] + p_data["bits_exponent"] + p_data["bits_sign"]
                    else:
                        model_bits += p_data["bits"]
            if model_bits > max_param_bits:
                max_param_bits = model_bits

        self.BITS["model_selection"] = model_sel_bits
        self.BITS["model_params"] = max_param_bits
        self.FILAMENT_LEN = n_features + model_sel_bits + max_param_bits
        return self.FILAMENT_LEN

    def get_cython_layout(self):
        import json as _json

        cache_key = _json.dumps(self.INDIVIDUAL_CONFIG.get("models", []), sort_keys=True, default=str)
        if getattr(self, "_cached_layout_key", None) == cache_key and getattr(self, "_cached_layout", None) is not None:
            return self._cached_layout

        enabled_models = [m for m in self.INDIVIDUAL_CONFIG["models"] if m.get("enabled", True)]
        all_param_names: List[str] = []
        all_categories: List[List[Any]] = []

        for model in enabled_models:
            for p_name, p_data in model["params"].items():
                if p_data.get("enabled", True):
                    if p_name not in all_param_names:
                        all_param_names.append(p_name)
                    if p_data["type"] == "categorical":
                        vals = p_data.get("values") or [True, False]
                        p_data["values"] = vals
                        if vals not in all_categories:
                            all_categories.append(vals)

        max_params = max(
            (len([p for p in m["params"].values() if p.get("enabled", True)]) for m in enabled_models),
            default=0,
        )
        layout_width = 1 + max_params * 6
        layout_array = np.zeros((len(enabled_models), layout_width), dtype=np.int32)

        for i, model in enumerate(enabled_models):
            enabled_params = [(n, d) for n, d in model["params"].items() if d.get("enabled", True)]
            layout_array[i, 0] = len(enabled_params)
            for j, (p_name, p_data) in enumerate(enabled_params):
                col = 1 + j * 6
                layout_array[i, col] = all_param_names.index(p_name)
                if p_data["type"] == "int":
                    layout_array[i, col + 1] = min(62, max(1, int(p_data["bits"])))
                    layout_array[i, col + 2] = 0
                    layout_array[i, col + 3] = int(p_data.get("min", 0))
                    layout_array[i, col + 4] = int(p_data.get("max", 0))
                elif p_data["type"] == "categorical":
                    layout_array[i, col + 1] = min(62, max(1, int(p_data["bits"])))
                    layout_array[i, col + 2] = 1
                    layout_array[i, col + 3] = all_categories.index(p_data["values"])
                elif p_data["type"] == "float":
                    e_bits = min(8, max(0, int(p_data["bits_exponent"])))
                    m_bits = min(16, max(0, int(p_data["bits_mantissa"])))
                    s_bits = min(1, max(0, int(p_data["bits_sign"])))
                    layout_array[i, col + 1] = m_bits + e_bits + s_bits
                    layout_array[i, col + 2] = 2
                    layout_array[i, col + 3] = m_bits
                    layout_array[i, col + 4] = e_bits
                    layout_array[i, col + 5] = s_bits

        result = (all_param_names, all_categories, layout_array)
        self._cached_layout_key = cache_key
        self._cached_layout = result
        return result

    def seed_all(self, seed: int):
        self.RANDOM_SEED = int(seed)
        self.rng = np.random.default_rng(seed=self.RANDOM_SEED)

    def init_rng(self):
        self.seed_all(self.RANDOM_SEED)
