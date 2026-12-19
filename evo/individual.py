import importlib
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evo.fitness import UnsafeFitnessError, build_metrics_context, compile_safe_fitness
from evo.models_registry import is_trusted_import_path
from evo.utils import (
    evo_core,
    get_default_individual_config,
)

pack_bits = evo_core.pack_bits
unpack_bits = evo_core.unpack_bits
decode_individual = evo_core.decode_individual
fast_binary_to_decimal = evo_core.fast_binary_to_decimal
fast_binary_to_decimal_packed = evo_core.fast_binary_to_decimal_packed
fast_binary_metrics = evo_core.fast_binary_metrics
fast_classification_metrics = evo_core.fast_classification_metrics

logger = logging.getLogger("evo.individual")

_MODEL_CACHE: Dict[str, Tuple[Any, bool, bool]] = {}
_FITNESS_FUNC_CACHE: Dict[int, Any] = {}


class BaseIndividual(ABC):
    def __init__(self, filament_len: int, genes: np.ndarray, project_folder: str) -> None:
        super().__init__()
        self.filament_len: int = filament_len
        self.genes: np.ndarray = genes
        self.project_folder = project_folder
        self._fitness: float = -1.0

    @abstractmethod
    def fitness_eval(self, DATA: Any, LABELS: Any) -> float:
        pass

    @property
    def fitness(self) -> float:
        return self._fitness

    def __str__(self) -> str:
        return f"{id(self)}:{self.fitness}"

    def __repr__(self) -> str:
        return f"{id(self)!r}:{self.fitness!r}"


class Individual(BaseIndividual):
    def __init__(
        self,
        filament_len: int,
        genes: np.ndarray,
        bits: dict,
        project_folder: str,
        random_state: int,
        penalty_factor: float = 0.0,
        cython_layout: Optional[tuple] = None,
        enabled_models: Optional[list] = None,
        fitness_code: Optional[str] = None,
        n_classes: int = 2,
        allow_unsafe_code: bool = True,
    ) -> None:
        genes_arr = np.asarray(genes)
        expected_packed_len = (filament_len + 7) // 8
        if genes_arr.dtype != np.uint8 or len(genes_arr) == filament_len > expected_packed_len:
            genes_arr = pack_bits(genes_arr.astype(np.int8))

        super().__init__(filament_len, genes_arr, project_folder)

        self.bits = bits
        self.random_state = int(random_state)
        self.penalty_factor = float(penalty_factor)
        self.cython_layout = cython_layout
        self.enabled_models = enabled_models
        self.fitness_code = fitness_code if isinstance(fitness_code, str) and fitness_code.strip() else None
        self.n_classes = max(2, int(n_classes))
        self.allow_unsafe_code = bool(allow_unsafe_code)

        self.model = None
        self.radiomics = None
        self.radiomics_packed = None
        self.model_sel = None
        self.model_param = None

        self.preds = None
        self._fitness = -1.0
        self.mcc = None
        self.acc = None
        self.f1 = None
        self.prec = None
        self.recall = None
        self.cm = None

    @property
    def feature_mask(self) -> Optional[np.ndarray]:
        self.ensure_phenotype()
        return self.radiomics

    @property
    def model_name(self) -> str:
        if self.model is not None:
            return type(self.model).__name__
        self.ensure_phenotype()
        if self.enabled_models and self.model_sel is not None and 0 <= self.model_sel < len(self.enabled_models):
            return self.enabled_models[self.model_sel].get("name", "Unknown")
        return "RandomForestClassifier"

    def ensure_phenotype(self):
        """Decode feature mask, selected model index, and hyperparameters from packed genes."""
        if self.radiomics is not None:
            return
        self.radiomics_packed, self.model_sel, self.model_param = self.to_phenotype()
        self.radiomics = unpack_bits(self.radiomics_packed, self.bits["features"]).astype(bool)

    def _instantiate_estimator(self):
        self.ensure_phenotype()
        if self.enabled_models and self.model_sel < len(self.enabled_models):
            model_info = self.enabled_models[self.model_sel]
            import_path = model_info.get("import_path")
            if not import_path:
                raise ValueError(f"Model {model_info.get('name')} has no import_path defined.")
            if not is_trusted_import_path(import_path, allow_unsafe=self.allow_unsafe_code):
                raise ValueError(
                    f"Untrusted model import_path '{import_path}'. Enable allow_unsafe_code to load custom modules."
                )

            if import_path in _MODEL_CACHE:
                model_class, supports_rs, supports_n_jobs = _MODEL_CACHE[import_path]
            else:
                module_name, class_name = import_path.rsplit(".", 1)
                module = importlib.import_module(module_name)
                model_class = getattr(module, class_name)
                params = model_class().get_params()
                supports_rs = "random_state" in params
                supports_n_jobs = "n_jobs" in params
                _MODEL_CACHE[import_path] = (model_class, supports_rs, supports_n_jobs)

            kwargs = {}
            if supports_rs:
                kwargs["random_state"] = self.random_state
            if supports_n_jobs:
                kwargs["n_jobs"] = 1
            if model_class.__name__ == "SVC" and (not self.model_param or "max_iter" not in self.model_param):
                # ponytail: bound libsvm SMO iterations so extreme C=1e7 + high-degree poly on noisy subsets cannot stall workers
                kwargs["max_iter"] = 10000
            est = model_class(**kwargs)
        else:
            from sklearn.ensemble import RandomForestClassifier

            est = RandomForestClassifier(random_state=self.random_state, n_jobs=1)

        if self.model_param:
            est.set_params(**self.model_param)
        return est

    def _compute_fitness_score(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        n_features: int,
        n_selected: int,
        metrics_dict: Dict[str, Any],
    ) -> float:
        default_score = float(metrics_dict["mcc"] - self.penalty_factor * (n_selected / max(1, n_features)))
        if not self.fitness_code:
            return default_score

        code_hash = hash(self.fitness_code)
        if code_hash in _FITNESS_FUNC_CACHE:
            custom_func = _FITNESS_FUNC_CACHE[code_hash]
        else:
            custom_func = compile_safe_fitness(self.fitness_code)
            _FITNESS_FUNC_CACHE[code_hash] = custom_func

        try:
            score = float(custom_func(y_true, y_pred, n_features, n_selected, metrics_dict))
            return score if np.isfinite(score) else -1.0
        except ZeroDivisionError as e:
            logger.warning(f"Fitness division by zero on candidate ({e}); assigning -1.0.")
            return -1.0
        except UnsafeFitnessError:
            raise
        except Exception as e:
            logger.error(f"Custom fitness runtime error: {e}; assigning -1.0.")
            return -1.0

    def fitness_eval(self, DATA: Any, LABELS: Any, keep_model: bool = True) -> float:
        if not np.any(self.genes):
            self._set_failed()
            return self._fitness

        try:
            self.ensure_phenotype()
            n_selected = int(self.radiomics.sum())
            if n_selected < 1:
                self._set_failed()
                return self._fitness

            n_features = int(self.bits["features"])

            # Support either a list of leak-free inner-CV fold pairs [(X_tr, X_val), ...] or a single (X_tr, X_val) tuple
            if isinstance(DATA, list):
                mccs, accs, f1s, precs, recs = [], [], [], [], []
                cm_sum = None
                all_y, all_p = [], []
                inferred_k = self.n_classes
                for (X_tr, X_val), (y_tr, y_val) in zip(DATA, LABELS):
                    inferred_k = max(inferred_k, int(np.max(y_tr)) + 1, int(np.max(y_val)) + 1)
                    est = self._instantiate_estimator()
                    est.fit(X_tr[:, self.radiomics], y_tr)
                    p = est.predict(X_val[:, self.radiomics])
                    yt_f = np.asarray(y_val, dtype=np.int64)
                    yp_f = np.asarray(p, dtype=np.int64)
                    m, a, f, pr, rc, cm_k = fast_classification_metrics(yt_f, yp_f, inferred_k)
                    mccs.append(m)
                    accs.append(a)
                    f1s.append(f)
                    precs.append(pr)
                    recs.append(rc)
                    cm_arr = np.asarray(cm_k, dtype=np.int64)
                    cm_sum = cm_arr if cm_sum is None else (cm_sum + cm_arr)
                    all_y.append(yt_f)
                    all_p.append(yp_f)

                mcc = float(np.mean(mccs))
                acc = float(np.mean(accs))
                f1 = float(np.mean(f1s))
                prec = float(np.mean(precs))
                recall = float(np.mean(recs))
                cm = cm_sum.tolist() if cm_sum is not None else []
                y_concat = np.concatenate(all_y)
                p_concat = np.concatenate(all_p)
                self.model = None
                self.preds = p_concat if keep_model else None
                eval_y, eval_p = y_concat, p_concat
            else:
                X_train, X_test = DATA
                y_train, y_test = LABELS
                est = self._instantiate_estimator()
                X_train_sel = X_train[:, self.radiomics]
                X_test_sel = X_test[:, self.radiomics]
                est.fit(X_train_sel, y_train)
                preds = est.predict(X_test_sel)

                y_test_fast = np.asarray(y_test, dtype=np.int64)
                preds_fast = np.asarray(preds, dtype=np.int64)
                inferred_k = max(self.n_classes, int(np.max(y_train)) + 1, int(np.max(y_test_fast)) + 1)
                mcc, acc, f1, prec, recall, cm = fast_classification_metrics(y_test_fast, preds_fast, inferred_k)

                self.model = est if keep_model else None
                self.preds = preds if keep_model else None
                eval_y, eval_p = y_test, preds

            metrics_dict = build_metrics_context(
                mcc=mcc,
                acc=acc,
                f1=f1,
                prec=prec,
                recall=recall,
                cm=cm,
                n_features=n_features,
                n_selected=n_selected,
                penalty_factor=self.penalty_factor,
                n_classes=inferred_k,
            )
            self._fitness = self._compute_fitness_score(eval_y, eval_p, n_features, n_selected, metrics_dict)
            self.mcc = mcc
            self.acc = acc
            self.f1 = f1
            self.prec = prec
            self.recall = recall
            self.cm = cm
            return self._fitness

        except UnsafeFitnessError:
            raise
        except Exception as e:
            logger.error(f"Fitness evaluation failed: {e}")
            self._set_failed()
            return self._fitness

    def fit_final(self, X_train: np.ndarray, y_train: np.ndarray, X_eval: Optional[np.ndarray] = None):
        """Refits and attaches self.model (and optional self.preds) on the winning individual."""
        self.ensure_phenotype()
        if int(self.radiomics.sum()) < 1:
            return None
        est = self._instantiate_estimator()
        est.fit(X_train[:, self.radiomics], y_train)
        self.model = est
        if X_eval is not None:
            self.preds = est.predict(X_eval[:, self.radiomics])
        return est

    def _set_failed(self):
        self._fitness = -1.0
        self.mcc = 0.0
        self.acc = 0.0
        self.f1 = 0.0
        self.prec = 0.0
        self.recall = 0.0
        self.cm = None
        self.model = None
        self.preds = None

    def to_phenotype(self):
        if self.cython_layout is None:
            from evo.utils import Setup

            tmp_setup = Setup(INDIVIDUAL_CONFIG=get_default_individual_config())
            tmp_setup.BITS = dict(self.bits)
            if "model_selection" not in tmp_setup.BITS:
                tmp_setup.calculate_filament_len()
            self.cython_layout = tmp_setup.get_cython_layout()
            if self.enabled_models is None:
                self.enabled_models = [m for m in tmp_setup.INDIVIDUAL_CONFIG["models"] if m.get("enabled", True)]

        param_names, param_categories, layout_array = self.cython_layout
        model_sel, model_param = decode_individual(
            self.genes,
            self.bits["features"],
            self.bits.get("model_selection", 0),
            param_names,
            param_categories,
            layout_array,
        )

        n_feat = self.bits["features"]
        feat_bytes = (n_feat + 7) // 8
        radiomics_packed = np.array(self.genes[:feat_bytes], dtype=np.uint8, copy=True)
        rem = n_feat & 7
        if rem > 0 and feat_bytes > 0:
            radiomics_packed[-1] &= np.uint8((0xFF << (8 - rem)) & 0xFF)

        return radiomics_packed, model_sel, model_param
