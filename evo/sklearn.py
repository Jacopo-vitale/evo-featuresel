import math
from typing import Any, Dict, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_selection import SelectorMixin
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import check_random_state
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from evo.fitness import validate_fitness_code
from evo.population import Population
from evo.runner import Runner
from evo.utils import Setup, build_preprocessor, fit_transform_splits, get_default_individual_config


def _estimator_has(attr: str):
    def check(self):
        return hasattr(self, "best_estimator_") and self.best_estimator_ is not None and hasattr(self.best_estimator_, attr)

    return check


class _BaseEvoEstimator(BaseEstimator):
    """Shared evolutionary search engine for EvoClassifier and EvoFeatureSelector."""

    def __init__(
        self,
        pop_size: int = 30,
        generations: int = 10,
        alpha: float = 0.5,
        penalty_factor: float = 0.01,
        patience: int = 120,
        inner_cv: int = 3,
        impute: bool = False,
        scaler: str = "None",
        individual_config: Optional[Dict[str, Any]] = None,
        fitness_code: Optional[str] = None,
        n_jobs: Optional[int] = None,
        early_stopping_folds: bool = True,
        random_state: Optional[Any] = 42,
    ):
        self.pop_size = pop_size
        self.generations = generations
        self.alpha = alpha
        self.penalty_factor = penalty_factor
        self.patience = patience
        self.inner_cv = inner_cv
        self.impute = impute
        self.scaler = scaler
        self.individual_config = individual_config
        self.fitness_code = fitness_code
        self.n_jobs = n_jobs
        self.early_stopping_folds = early_stopping_folds
        self.random_state = random_state

    def _resolve_n_workers(self) -> Optional[int]:
        if self.n_jobs is None or int(self.n_jobs) <= 0:
            return None
        return int(self.n_jobs)

    def _fit_evolution(self, X, y):
        if self.fitness_code:
            validate_fitness_code(self.fitness_code, penalty_factor=float(self.penalty_factor))

        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")

        ensure_all_finite = "allow-nan" if self.impute else True
        try:
            X_arr, y_raw = check_X_y(
                X,
                y,
                accept_sparse=False,
                dtype=np.float64,
                ensure_all_finite=ensure_all_finite,
                ensure_min_features=1,
            )
        except TypeError:
            # Compatibility with scikit-learn versions using force_all_finite
            X_arr, y_raw = check_X_y(
                X,
                y,
                accept_sparse=False,
                dtype=np.float64,
                force_all_finite=ensure_all_finite,
                ensure_min_features=1,
            )
        check_classification_targets(y_raw)

        self.n_features_in_ = int(X_arr.shape[1])
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y_raw).astype(np.int64)
        self.classes_ = self.label_encoder_.classes_
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError(f"{type(self).__name__} requires at least 2 target classes.")

        rng = check_random_state(self.random_state)
        seed_int = int(rng.randint(0, 2**31 - 1))

        _, counts = np.unique(y_enc, return_counts=True)
        k = min(max(2, int(self.inner_cv)), int(counts.min()))
        if k >= 2:
            splits = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed_int).split(X_arr, y_enc))
        else:
            try:
                splits = list(
                    StratifiedShuffleSplit(n_splits=1, test_size=max(1, len(y_enc) // 4), random_state=seed_int).split(
                        X_arr, y_enc
                    )
                )
            except ValueError:
                mid = max(1, (len(y_enc) * 3) // 4)
                splits = [(np.arange(mid), np.arange(mid, max(mid + 1, len(y_enc))) % len(y_enc))]

        data_folds = []
        label_folds = []
        for tr, va in splits:
            xtr_t, xva_t, _, _ = fit_transform_splits(
                X_arr[tr], y_enc[tr], X_arr[va], None, scaler_type=self.scaler or "None", impute=bool(self.impute)
            )
            data_folds.append((xtr_t, xva_t))
            label_folds.append((y_enc[tr], y_enc[va]))

        self.preprocessor_ = build_preprocessor(scaler_type=self.scaler or "None", impute=bool(self.impute))
        X_full_t = np.asarray(self.preprocessor_.fit_transform(X_arr, y_enc), dtype=np.float64)

        setup = Setup(
            POP_SIZE=int(self.pop_size),
            PENALTY_FACTOR=float(self.penalty_factor),
            PATIENCE=int(self.patience),
            MAX_WORKERS=self._resolve_n_workers(),
            EARLY_STOPPING_FOLDS=bool(self.early_stopping_folds),
            RANDOM_SEED=seed_int,
            N_CLASSES=n_classes,
            ALLOW_UNSAFE_CODE=False,
            INDIVIDUAL_CONFIG=self.individual_config or get_default_individual_config(),
            FITNESS_CODE=self.fitness_code,
            use_timestamp=False,
        )
        setup.BITS = {"features": X_full_t.shape[1]}
        setup.calculate_filament_len()
        setup.DATA = data_folds
        setup.LABELS = label_folds

        pop = Population(setup=setup)
        runner = Runner(setup=setup, population=pop, enable_console_log=False, write_log_file=False)
        runner.run(
            generations=int(self.generations),
            alpha=float(self.alpha),
            save_artifacts=False,
            X_train_final=X_full_t,
            y_train_final=y_enc,
        )

        best = pop.best_individual
        best.ensure_phenotype()
        self.support_ = np.asarray(best.radiomics, dtype=bool)
        if not np.any(self.support_):
            self.support_[0] = True
            best.radiomics = self.support_
        if best.model is None:
            best.fit_final(X_full_t, y_enc)

        self.best_estimator_ = best.model
        self.best_score_ = float(best.fitness) if math.isfinite(best.fitness) else -1.0
        self.best_mcc_ = float(best.mcc if best.mcc is not None else 0.0)
        return self

    def _validate_X(self, X) -> np.ndarray:
        ensure_all_finite = "allow-nan" if self.impute else True
        try:
            X_arr = check_array(X, accept_sparse=False, dtype=np.float64, ensure_all_finite=ensure_all_finite)
        except TypeError:
            X_arr = check_array(X, accept_sparse=False, dtype=np.float64, force_all_finite=ensure_all_finite)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X_arr.shape[1]} features, but {type(self).__name__} expects {self.n_features_in_}.")
        return X_arr


class EvoClassifier(_BaseEvoEstimator, ClassifierMixin):
    """
    Scikit-learn compatible evolutionary joint feature selector and classifier.
    Can be dropped directly into `sklearn.pipeline.Pipeline` and `cross_validate`.
    """

    def fit(self, X, y):
        return self._fit_evolution(X, y)

    def _transform_for_estimator(self, X) -> np.ndarray:
        check_is_fitted(self, ["support_", "preprocessor_"])
        X_arr = self._validate_X(X)
        X_t = np.asarray(self.preprocessor_.transform(X_arr), dtype=np.float64)
        return X_t[:, self.support_]

    def transform(self, X):
        """Returns the preprocessed and feature-selected matrix used by `best_estimator_`."""
        return self._transform_for_estimator(X)

    def get_support(self, indices: bool = False):
        check_is_fitted(self, "support_")
        return np.where(self.support_)[0] if indices else self.support_.copy()

    def predict(self, X):
        check_is_fitted(self, ["best_estimator_", "support_"])
        X_sel = self._transform_for_estimator(X)
        preds_enc = self.best_estimator_.predict(X_sel)
        return self.label_encoder_.inverse_transform(np.asarray(preds_enc, dtype=np.int64))

    @available_if(_estimator_has("predict_proba"))
    def predict_proba(self, X):
        check_is_fitted(self, ["best_estimator_", "support_"])
        return self.best_estimator_.predict_proba(self._transform_for_estimator(X))

    @available_if(_estimator_has("decision_function"))
    def decision_function(self, X):
        check_is_fitted(self, ["best_estimator_", "support_"])
        return self.best_estimator_.decision_function(self._transform_for_estimator(X))


class EvoFeatureSelector(_BaseEvoEstimator, SelectorMixin):
    """
    Pure scikit-learn `SelectorMixin` feature selector backed by the evolutionary engine.
    `transform(X)` returns the raw unscaled selected feature columns `X[:, support_]`,
    making it safe to compose ahead of any downstream estimator in a `Pipeline`.
    """

    def fit(self, X, y):
        return self._fit_evolution(X, y)

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_

    def transform(self, X):
        check_is_fitted(self, "support_")
        X_arr = self._validate_X(X)
        return X_arr[:, self.support_]
