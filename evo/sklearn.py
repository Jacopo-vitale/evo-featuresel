from typing import Any, Dict, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_selection import SelectorMixin
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

from evo.fitness import validate_fitness_code
from evo.population import Population
from evo.runner import Runner
from evo.utils import Setup, build_preprocessor, fit_transform_splits, get_default_individual_config


class EvoClassifier(SelectorMixin, ClassifierMixin, BaseEstimator):
    """
    Scikit-learn compatible evolutionary joint feature selector and classifier.
    Can be dropped directly into `sklearn.pipeline.Pipeline` and `cross_validate`.
    """

    def __init__(
        self,
        pop_size: int = 30,
        generations: int = 10,
        alpha: float = 0.5,
        penalty_factor: float = 0.01,
        patience: int = 60,
        inner_cv: int = 3,
        impute: bool = False,
        scaler: str = "None",
        individual_config: Optional[Dict[str, Any]] = None,
        fitness_code: Optional[str] = None,
        random_state: int = 42,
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
        self.random_state = random_state

    def fit(self, X, y):
        if self.fitness_code:
            validate_fitness_code(self.fitness_code, penalty_factor=float(self.penalty_factor))

        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X_arr = np.asarray(X, dtype=np.float64)
        y_raw = np.asarray(y)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix X, got {X_arr.ndim}D.")
        if len(X_arr) != len(y_raw):
            raise ValueError(f"Inconsistent sample lengths: X has {len(X_arr)}, y has {len(y_raw)}.")

        self.n_features_in_ = X_arr.shape[1]
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y_raw).astype(np.int64)
        self.classes_ = self.label_encoder_.classes_
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("EvoClassifier requires at least 2 target classes.")

        _, counts = np.unique(y_enc, return_counts=True)
        k = min(max(2, int(self.inner_cv)), int(counts.min()))
        if k >= 2:
            splits = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=self.random_state).split(X_arr, y_enc))
        else:
            splits = list(
                StratifiedShuffleSplit(n_splits=1, test_size=max(1, len(y_enc) // 4), random_state=self.random_state).split(
                    X_arr, y_enc
                )
            )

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
            RANDOM_SEED=int(self.random_state),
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
            best.fit_final(X_full_t, y_enc)

        self.best_estimator_ = best.model
        self.best_score_ = float(best.fitness)
        self.best_mcc_ = float(best.mcc if best.mcc is not None else 0.0)
        return self

    def transform(self, X):
        check_is_fitted(self, ["support_", "preprocessor_"])
        X_t = np.asarray(self.preprocessor_.transform(np.asarray(X, dtype=np.float64)), dtype=np.float64)
        return X_t[:, self.support_]
    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_

    def predict(self, X):
        check_is_fitted(self, ["best_estimator_", "support_"])
        X_sel = self.transform(X)
        preds_enc = self.best_estimator_.predict(X_sel)
        return self.label_encoder_.inverse_transform(np.asarray(preds_enc, dtype=np.int64))

    def predict_proba(self, X):
        check_is_fitted(self, ["best_estimator_", "support_"])
        if not hasattr(self.best_estimator_, "predict_proba"):
            raise AttributeError(f"Selected estimator {type(self.best_estimator_).__name__} does not implement predict_proba.")
        return self.best_estimator_.predict_proba(self.transform(X))


EvoFeatureSelector = EvoClassifier
