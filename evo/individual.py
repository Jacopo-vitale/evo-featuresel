import functools
import logging
import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evo.fitness import UnsafeFitnessError, build_metrics_context, compile_safe_fitness
from evo.models_registry import resolve_estimator_class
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

_MODEL_CACHE: Dict[Tuple[str, bool], Tuple[Any, bool, bool]] = {}


@functools.lru_cache(maxsize=64)
def _get_compiled_fitness(code: str):
    return compile_safe_fitness(code)


class BaseIndividual(ABC):
    def __init__(self, filament_len: int, genes: np.ndarray, project_folder: str) -> None:
        super().__init__()
        self.filament_len: int = filament_len
        self.genes: np.ndarray = genes
        self.project_folder = project_folder
        self._fitness: float = float("-inf")
        self.evaluated: bool = False
        self.pruned: bool = False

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
        allow_unsafe_code: bool = False,
        packed: Optional[bool] = None,
    ) -> None:
        genes_arr = np.asarray(genes)
        expected_packed_len = (filament_len + 7) // 8
        if packed is False:
            genes_arr = pack_bits(genes_arr.astype(np.int8))
        elif packed is None:
            needs_pack = (
                genes_arr.dtype != np.uint8
                or len(genes_arr) != expected_packed_len
                or (filament_len == 1 and len(genes_arr) == 1 and int(genes_arr[0]) == 1)
            )
            if needs_pack:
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
        self._fitness = float("-inf")
        self.evaluated = False
        self.pruned = False
        self.mcc = None
        self.acc = None
        self.f1 = None
        self.prec = None
        self.recall = None
        self.cm = None

    @property
    def selected_features(self) -> Optional[np.ndarray]:
        """Boolean mask of selected features (preferred alias for legacy `radiomics`)."""
        self.ensure_phenotype()
        return self.radiomics

    @property
    def feature_mask(self) -> Optional[np.ndarray]:
        self.ensure_phenotype()
        return self.radiomics

    def canonical_phenotype_key(self) -> Tuple[bytes, int, Tuple[Tuple[str, Any], ...]]:
        """Returns a hashable canonical key deduplicating unused/aliased hyperparameter bits."""
        self.ensure_phenotype()
        params_key = tuple(sorted((str(k), v) for k, v in (self.model_param or {}).items()))
        return (self.radiomics_packed.tobytes(), int(self.model_sel or 0), params_key)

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

    def _instantiate_estimator(self, n_train_samples: Optional[int] = None):
        self.ensure_phenotype()
        if self.enabled_models and self.model_sel < len(self.enabled_models):
            model_info = self.enabled_models[self.model_sel]
            import_path = model_info.get("import_path")
            if not import_path:
                raise ValueError(f"Model {model_info.get('name')} has no import_path defined.")
            cache_key = (import_path, self.allow_unsafe_code)
            if cache_key in _MODEL_CACHE:
                model_class, supports_rs, supports_n_jobs = _MODEL_CACHE[cache_key]
            else:
                model_class, supports_rs, supports_n_jobs = resolve_estimator_class(
                    import_path, allow_unsafe=self.allow_unsafe_code
                )
                _MODEL_CACHE[cache_key] = (model_class, supports_rs, supports_n_jobs)

            kwargs = {}
            if supports_rs:
                kwargs["random_state"] = self.random_state
            if supports_n_jobs:
                kwargs["n_jobs"] = 1
            if model_class.__name__ == "SVC" and (not self.model_param or "max_iter" not in self.model_param):
                kwargs["max_iter"] = 10000
            est = model_class(**kwargs)
        else:
            from sklearn.ensemble import RandomForestClassifier

            est = RandomForestClassifier(random_state=self.random_state, n_jobs=1)

        if self.model_param:
            params = dict(self.model_param)
            if n_train_samples is not None and "n_neighbors" in params:
                params["n_neighbors"] = max(1, min(int(params["n_neighbors"]), int(n_train_samples)))
            est.set_params(**params)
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

        custom_func = _get_compiled_fitness(self.fitness_code)

        try:
            score = float(custom_func(y_true, y_pred, n_features, n_selected, metrics_dict))
            return score if math.isfinite(score) else float("-inf")
        except ZeroDivisionError as e:
            logger.warning(f"Fitness division by zero on candidate ({e}); marking failed.")
            return float("-inf")
        except UnsafeFitnessError:
            raise
        except Exception as e:
            logger.error(f"Custom fitness runtime error: {e}; marking failed.")
            return float("-inf")

    def fitness_eval(
        self,
        DATA: Any,
        LABELS: Any,
        keep_model: bool = True,
        cutoff: Optional[float] = None,
        early_stopping_folds: bool = True,
    ) -> float:
        self.pruned = False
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
            feat_penalty = self.penalty_factor * (n_selected / max(1, n_features))

            # Support either a list of leak-free inner-CV fold pairs [(X_tr, X_val), ...] or a single (X_tr, X_val) tuple
            if isinstance(DATA, list):
                mccs, accs, f1s, precs, recs = [], [], [], [], []
                cm_sum = None
                all_y, all_p = [], []
                inferred_k = self.n_classes
                n_folds = len(DATA)
                can_race = (
                    early_stopping_folds
                    and n_folds >= 2
                    and not self.fitness_code
                    and cutoff is not None
                    and math.isfinite(cutoff)
                )
                for fold_idx, ((X_tr, X_val), (y_tr, y_val)) in enumerate(zip(DATA, LABELS)):
                    inferred_k = max(inferred_k, int(np.max(y_tr)) + 1, int(np.max(y_val)) + 1)
                    est = self._instantiate_estimator(n_train_samples=len(y_tr))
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

                    # Exact mathematical upper bound: remaining folds can achieve at most MCC = 1.0
                    if can_race and fold_idx < n_folds - 1:
                        remaining = n_folds - (fold_idx + 1)
                        max_possible_mcc = (sum(mccs) + remaining * 1.0) / n_folds
                        max_possible_fit = max_possible_mcc - feat_penalty
                        if max_possible_fit < cutoff - 1e-6 or (fold_idx == 0 and m <= 0.0 and cutoff > 0.40):
                            self.pruned = True
                            self.evaluated = True
                            self.mcc = float(np.mean(mccs))
                            self.acc = float(np.mean(accs))
                            self.f1 = float(np.mean(f1s))
                            self.prec = float(np.mean(precs))
                            self.recall = float(np.mean(recs))
                            self.cm = cm_sum.tolist()
                            self.model = None
                            self.preds = None
                            self._fitness = float(self.mcc - feat_penalty)
                            return self._fitness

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
                est = self._instantiate_estimator(n_train_samples=len(y_train))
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
            self.evaluated = math.isfinite(self._fitness)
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
        est = self._instantiate_estimator(n_train_samples=len(y_train))
        est.fit(X_train[:, self.radiomics], y_train)
        self.model = est
        if X_eval is not None:
            self.preds = est.predict(X_eval[:, self.radiomics])
        return est

    def _set_failed(self):
        self._fitness = float("-inf")
        self.evaluated = False
        self.pruned = False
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
