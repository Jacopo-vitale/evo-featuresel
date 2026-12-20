import csv
import json
import logging
import math
import os
import platform
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import sklearn
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from evo.fitness import build_metrics_context, compile_safe_fitness, validate_fitness_code
from evo.population import Population
from evo.utils import (
    HAS_CYTHON_CORE,
    Setup,
    evo_core,
    file_sha256,
    fit_transform_splits,
    get_default_individual_config,
    load_raw_datasets,
)

logger = logging.getLogger("evo.runner")


def compute_population_stats(
    population: list,
    bits: dict,
    feature_names: Optional[List[str]] = None,
    mutation_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Computes population telemetry directly from stored metrics without reverse-engineering fitness."""
    if not population:
        return {}

    model_counts: Dict[str, int] = {}
    n_features = int(bits.get("features", 0))
    complexity_dist: List[int] = []
    pareto_points: List[List[Any]] = []
    feat_freq = np.zeros(n_features, dtype=np.int32) if n_features > 0 else None
    seen_genomes = set()

    for idx, ind in enumerate(population):
        ind.ensure_phenotype()
        seen_genomes.add(ind.genes.tobytes())
        valid = math.isfinite(ind.fitness)
        m_type = ind.model_name if valid else "Failed/Timeout"
        model_counts[m_type] = model_counts.get(m_type, 0) + 1
        n_sel = int(ind.radiomics.sum()) if ind.radiomics is not None else 0
        complexity_dist.append(n_sel)
        if valid and feat_freq is not None and ind.radiomics is not None and len(ind.radiomics) == n_features:
            feat_freq += ind.radiomics.astype(np.int32)
        if valid and idx < 250:
            pareto_points.append([
                n_sel,
                round(float(ind.mcc if ind.mcc is not None else 0.0), 5),
                round(float(ind.fitness), 5),
                ind.model_name,
            ])

    use_names = bool(feature_names and len(feature_names) == n_features)

    def _feat_label(f_idx: int) -> str:
        return str(feature_names[f_idx]) if use_names else f"F{f_idx}"

    top_features: List[List[Any]] = []
    if feat_freq is not None and n_features > 0:
        valid_pop = max(1, sum(1 for ind in population if math.isfinite(ind.fitness)))
        top_idx = np.argsort(feat_freq)[::-1][:12]
        for f_i in top_idx:
            if feat_freq[f_i] > 0:
                top_features.append([_feat_label(int(f_i)), round(100.0 * float(feat_freq[f_i]) / valid_pop, 1)])

    best = population[0]
    best_sel_idx = np.where(best.radiomics)[0].tolist() if best.radiomics is not None else []
    valid_fits = [ind.fitness for ind in population if math.isfinite(ind.fitness)]
    fit_arr = np.array(valid_fits if valid_fits else [-1.0], dtype=np.float64)
    best_fit_val = float(best.fitness) if math.isfinite(best.fitness) else -1.0
    mcc_arr = np.array([ind.mcc if ind.mcc is not None else 0.0 for ind in population], dtype=np.float64)
    acc_arr = np.array([ind.acc if ind.acc is not None else 0.0 for ind in population], dtype=np.float64)
    f1_arr = np.array([ind.f1 if ind.f1 is not None else 0.0 for ind in population], dtype=np.float64)
    prec_arr = np.array([ind.prec if ind.prec is not None else 0.0 for ind in population], dtype=np.float64)
    rec_arr = np.array([ind.recall if ind.recall is not None else 0.0 for ind in population], dtype=np.float64)

    return {
        "model_counts": model_counts,
        "complexity_dist": complexity_dist,
        "pareto_points": pareto_points,
        "top_features": top_features,
        "n_features": n_features,
        "avg_features": float(np.mean(complexity_dist)) if complexity_dist else 0.0,
        "unique_ratio": float(len(seen_genomes) / max(1, len(population))),
        "mutation_rate": float(mutation_rate) if mutation_rate is not None else None,
        "avg_fitness": float(np.mean(fit_arr)),
        "std_fitness": float(np.std(fit_arr)),
        "best_fitness": best_fit_val,
        "avg_mcc": float(np.mean(mcc_arr)),
        "std_mcc": float(np.std(mcc_arr)),
        "avg_acc": float(np.mean(acc_arr)),
        "std_acc": float(np.std(acc_arr)),
        "avg_f1": float(np.mean(f1_arr)),
        "std_f1": float(np.std(f1_arr)),
        "avg_prec": float(np.mean(prec_arr)),
        "std_prec": float(np.std(prec_arr)),
        "avg_recall": float(np.mean(rec_arr)),
        "std_recall": float(np.std(rec_arr)),
        "best_mcc": float(best.mcc if best.mcc is not None else 0.0),
        "best_acc": float(best.acc if best.acc is not None else 0.0),
        "best_f1": float(best.f1 if best.f1 is not None else 0.0),
        "best_prec": float(best.prec if best.prec is not None else 0.0),
        "best_recall": float(best.recall if best.recall is not None else 0.0),
        "champion": {
            "model": best.model_name,
            "params": best.model_param or {},
            "n_selected": len(best_sel_idx),
            "n_total": n_features,
            "selected_features": [_feat_label(i) for i in best_sel_idx[:5000]],
            "total_selected": len(best_sel_idx),
            "cm": best.cm,
            "fitness": best_fit_val,
            "mcc": float(best.mcc if best.mcc is not None else 0.0),
            "acc": float(best.acc if best.acc is not None else 0.0),
            "f1": float(best.f1 if best.f1 is not None else 0.0),
            "prec": float(best.prec if best.prec is not None else 0.0),
            "recall": float(best.recall if best.recall is not None else 0.0),
        },
    }


def _build_inner_folds(
    X_raw: np.ndarray,
    y: np.ndarray,
    seed: int,
    pca: bool = False,
    lda: bool = False,
    scaler_type: str = "Standard",
    impute: bool = True,
    n_inner: int = 3,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]], Optional[int], Optional[int]]:
    """
    Builds leak-free inner CV splits where preprocessing (including PCA/LDA) is fitted
    strictly inside each inner training split with a fixed component count across folds.
    """
    classes, counts = np.unique(y, return_counts=True)
    min_class = int(counts.min()) if len(counts) > 0 else 0
    k = min(n_inner, min_class)

    data_folds: List[Tuple[np.ndarray, np.ndarray]] = []
    label_folds: List[Tuple[np.ndarray, np.ndarray]] = []

    if k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        splits = list(skf.split(X_raw, y))
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=max(1, len(y) // 4), random_state=seed)
        try:
            splits = list(sss.split(X_raw, y))
        except ValueError:
            mid = max(1, (len(y) * 3) // 4)
            splits = [(np.arange(mid), np.arange(mid, max(mid + 1, len(y))) % len(y))]

    # Determine a fixed component count strictly from inner training dimensions/Fold-0 train so
    # every inner fold (and outer train) has identical chromosome feature width with zero leakage.
    pca_comp: Optional[int] = None
    lda_comp: Optional[int] = None
    min_inner_tr_n = min(len(tr_idx) for tr_idx, _ in splits)
    n_raw_feat = int(X_raw.shape[1])

    if pca:
        tr0_idx = splits[0][0]
        X_probe, _, _, _ = fit_transform_splits(
            X_raw[tr0_idx], y[tr0_idx], None, None, pca=True, lda=False, scaler_type=scaler_type, impute=impute
        )
        pca_comp = max(1, min(int(X_probe.shape[1]), n_raw_feat, max(1, min_inner_tr_n - 1)))
    elif lda:
        lda_comp = max(1, min(len(classes) - 1, n_raw_feat))

    for tr_idx, val_idx in splits:
        X_tr_t, X_v_t, _, _ = fit_transform_splits(
            X_raw[tr_idx],
            y[tr_idx],
            X_raw[val_idx],
            None,
            pca=pca,
            lda=lda,
            scaler_type=scaler_type,
            impute=impute,
            pca_components=pca_comp,
            lda_components=lda_comp,
        )
        data_folds.append((X_tr_t, X_v_t))
        label_folds.append((y[tr_idx], y[val_idx]))

    return data_folds, label_folds, pca_comp, lda_comp


class Runner:
    def __init__(
        self,
        setup: Optional[Setup] = None,
        population: Optional[Population] = None,
        enable_console_log: bool = True,
        write_log_file: bool = True,
    ) -> None:
        self.setup = setup
        self.population = population
        self.preprocessor: Optional[Pipeline] = None
        self.test_data: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.dataset_meta: Dict[str, Any] = {}
        self.test_metrics: Optional[Dict[str, Any]] = None
        self._setup_logging(enable_console=enable_console_log, write_file=write_log_file)

    def _setup_logging(self, enable_console: bool = True, write_file: bool = True):
        main_logger = logging.getLogger("evo")
        main_logger.propagate = False
        main_logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(message)s")

        if enable_console and not any(
            isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) is sys.stdout
            for h in main_logger.handlers
        ):
            stdout_handler = logging.StreamHandler(stream=sys.stdout)
            stdout_handler.setLevel(logging.INFO)
            stdout_handler.setFormatter(fmt)
            main_logger.addHandler(stdout_handler)

        if write_file and self.setup and hasattr(self.setup, "project_folder"):
            self.setup.ensure_project_folder()
            log_file = os.path.abspath(os.path.join(self.setup.project_folder, "experiment.log"))
            stale_handlers = [
                h
                for h in main_logger.handlers
                if isinstance(h, logging.FileHandler) and os.path.abspath(getattr(h, "baseFilename", "")) != log_file
            ]
            for h in stale_handlers:
                main_logger.removeHandler(h)
                h.close()

            if not any(
                isinstance(h, logging.FileHandler) and os.path.abspath(getattr(h, "baseFilename", "")) == log_file
                for h in main_logger.handlers
            ):
                fh = logging.FileHandler(log_file, encoding="utf-8")
                fh.setLevel(logging.INFO)
                fh.setFormatter(fmt)
                main_logger.addHandler(fh)

    def finalize_best(self, X_train_fit: Optional[np.ndarray] = None, y_train_fit: Optional[np.ndarray] = None):
        """Ensures phenotypes are decoded and refits the winning model once in the main process."""
        if not self.population or not self.population.population:
            return
        for ind in self.population.population:
            ind.ensure_phenotype()

        best = self.population.best_individual
        if best is None or not math.isfinite(best.fitness):
            return

        if X_train_fit is not None and y_train_fit is not None:
            best.fit_final(X_train_fit, y_train_fit)
        elif best.model is None and self.setup and self.setup.DATA is not None:
            if isinstance(self.setup.DATA, list):
                X_tr0, _ = self.setup.DATA[0]
                y_tr0, _ = self.setup.LABELS[0]
                best.fit_final(X_tr0, y_tr0)
            else:
                X_tr, X_ev = self.setup.DATA
                y_tr, _ = self.setup.LABELS
                best.fit_final(X_tr, y_tr, X_eval=X_ev)

        if self.test_data is not None and best.model is not None:
            X_te, y_te = self.test_data
            preds_te = best.model.predict(X_te[:, best.radiomics])
            best.preds = preds_te
            n_cls = max(self.setup.N_CLASSES, int(np.max(y_te)) + 1)
            mcc, acc, f1, prec, rec, cm = evo_core.fast_classification_metrics(
                np.asarray(y_te, dtype=np.int64), np.asarray(preds_te, dtype=np.int64), n_cls
            )
            self.test_metrics = {"mcc": mcc, "acc": acc, "f1": f1, "prec": prec, "recall": rec, "cm": cm}
            logger.info(f"Held-out Test Metrics -> MCC: {mcc:.4f} | Acc: {acc:.4f} | F1: {f1:.4f}")

    def build_full_pipeline(self) -> Optional[Pipeline]:
        best = self.population.best_individual if self.population else None
        if best is None or best.model is None or best.radiomics is None:
            return None
        steps = []
        if self.preprocessor is not None:
            steps.extend(self.preprocessor.steps)
        sel_idx = np.where(best.radiomics)[0].tolist()
        ct = ColumnTransformer([("select", "passthrough", sel_idx)], remainder="drop")
        ct.fit(np.zeros((1, len(best.radiomics)), dtype=np.float64))
        steps.append(("feature_selector", ct))
        steps.append(("classifier", best.model))
        return Pipeline(steps)

    def save_best_result(self) -> Optional[str]:
        if not (self.setup and hasattr(self.setup, "project_folder") and self.population and self.population.best_individual):
            return None

        self.finalize_best()
        best = self.population.best_individual
        best.ensure_phenotype()

        self.setup.ensure_project_folder()
        result_path = os.path.abspath(os.path.join(self.setup.project_folder, "best_pipeline.joblib"))
        payload = {
            "best_model": best.model,
            "pipeline": self.build_full_pipeline(),
            "best_genes": best.radiomics,
            "selected_feature_indices": np.where(best.radiomics)[0].tolist() if best.radiomics is not None else [],
            "feature_names": self.dataset_meta.get("feature_names"),
            "label_encoder": self.dataset_meta.get("label_encoder"),
            "best_fitness": best.fitness,
            "best_mcc": best.mcc,
            "best_acc": best.acc,
            "best_f1": best.f1,
            "best_recall": best.recall,
            "best_precision": best.prec,
            "best_cm": best.cm,
            "preds": best.preds,
            "test_metrics": self.test_metrics,
        }
        dump(payload, result_path)
        logger.info(f"Best model artifact saved to {result_path}")
        return result_path

    def step(self, epoch: int, generations: int, alpha: float = 0.5):
        self.population.crossover()
        self.population.mutation(epoch, generations, alpha=alpha)
        self.population.replace()

    def run(
        self,
        generations: int = 10,
        target: float = 1.0,
        alpha: float = 0.5,
        on_generation: Optional[Callable[[int, float, float, Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        save_artifacts: bool = True,
        X_train_final: Optional[np.ndarray] = None,
        y_train_final: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, Any]]:
        self.welcome()
        if self.setup and self.setup.DESCRIPTION:
            self.description(self.setup.DESCRIPTION)

        n_runs = max(1, int(getattr(self.setup, "N_ROBUSTNESS_RUNS", 1)))
        base_seed = int(self.setup.RANDOM_SEED)
        best_of_runs = []
        overall_best_pop = None
        overall_best_fitness = -np.inf

        self.population.cancel_event = cancel_event
        with self.population:
            for run_idx in range(n_runs):
                if cancel_event is not None and cancel_event.is_set():
                    break

                if n_runs > 1:
                    logger.info(f"\nSTARTING ROBUSTNESS RUN {run_idx + 1}/{n_runs}")
                self.setup.seed_all(base_seed + run_idx)
                self.population.init_population()

                if cancel_event is not None and cancel_event.is_set():
                    break

                feat_names = self.dataset_meta.get("feature_names")
                total_steps_all = n_runs * (generations + 1)
                if on_generation is not None:
                    stats0 = compute_population_stats(
                        self.population.population,
                        self.setup.BITS,
                        feature_names=feat_names,
                        mutation_rate=self.population.mutation_rate,
                    )
                    stats0["axis_mode"] = "generation"
                    stats0["robustness_run"] = run_idx + 1
                    stats0["robustness_total"] = n_runs
                    stats0["progress_current"] = run_idx * (generations + 1)
                    stats0["progress_total"] = total_steps_all if n_runs > 1 else generations
                    on_generation(0, stats0["best_fitness"], stats0["avg_fitness"], stats0)

                for epoch in range(generations):
                    if cancel_event is not None and cancel_event.is_set():
                        logger.info("Evolution cancelled.")
                        break

                    t0 = time.perf_counter()
                    logger.info(f"Generation {epoch + 1}/{generations}")
                    self.step(epoch, generations, alpha=alpha)
                    elapsed = time.perf_counter() - t0

                    if cancel_event is not None and cancel_event.is_set():
                        break

                    self.log_top_five()
                    if on_generation is not None:
                        stats = compute_population_stats(
                            self.population.population,
                            self.setup.BITS,
                            feature_names=feat_names,
                            mutation_rate=self.population.mutation_rate,
                        )
                        stats["axis_mode"] = "generation"
                        stats["robustness_run"] = run_idx + 1
                        stats["robustness_total"] = n_runs
                        done_s = run_idx * (generations + 1) + epoch + 1
                        stats["progress_current"] = done_s if n_runs > 1 else (epoch + 1)
                        stats["progress_total"] = total_steps_all if n_runs > 1 else generations
                        stats["gen_time"] = elapsed
                        rem_s = (total_steps_all - done_s) if n_runs > 1 else (generations - epoch - 1)
                        stats["eta"] = elapsed * max(0, rem_s)
                        on_generation(epoch + 1, stats["best_fitness"], stats["avg_fitness"], stats)

                    if self.population.best_individual and self.population.best_individual.fitness >= target:
                        logger.info(f"Target fitness reached: {self.population.best_individual.fitness:.4f}")
                        break

                if self.population.best_individual is not None:
                    best_of_runs.append(self.population.best_individual)
                    if self.population.best_individual.fitness > overall_best_fitness:
                        overall_best_fitness = self.population.best_individual.fitness
                        overall_best_pop = list(self.population.population)

        if cancel_event is not None and cancel_event.is_set():
            return None

        if overall_best_pop is not None and n_runs > 1:
            self.population._population = overall_best_pop
            self.population.best_individual = overall_best_pop[0]

        self.setup.RANDOM_SEED = base_seed
        self.finalize_best(X_train_fit=X_train_final, y_train_fit=y_train_final)

        if n_runs > 1 and best_of_runs:
            self.run_robustness_report(best_of_runs)

        self.log_tail()
        if save_artifacts:
            self.save_best_result()
            self.save_detailed_report()

        best = self.population.best_individual
        return {
            "fitness": best.fitness,
            "mcc": best.mcc,
            "acc": best.acc,
            "f1": best.f1,
            "prec": best.prec,
            "recall": best.recall,
            "model_type": best.model_name,
            "features_count": int(best.radiomics.sum()) if best.radiomics is not None else 0,
            "output_folder": self.setup.project_folder if save_artifacts else None,
            "test_metrics": self.test_metrics,
        }

    def save_detailed_report(self):
        if not (self.setup and hasattr(self.setup, "project_folder") and self.population):
            return

        self.setup.ensure_project_folder()
        for ind in self.population.population:
            ind.ensure_phenotype()

        desc_path = os.path.join(self.setup.project_folder, "description.txt")
        with open(desc_path, "w", encoding="utf-8") as f:
            f.write(self.setup.DESCRIPTION or "")

        config_dict = dict(self.setup.METADATA) if self.setup.METADATA else {
            "pop_size": self.setup.POP_SIZE,
            "seed": self.setup.RANDOM_SEED,
            "penalty_factor": self.setup.PENALTY_FACTOR,
            "patience": self.setup.PATIENCE,
            "description": self.setup.DESCRIPTION,
            "individual_config": self.setup.INDIVIDUAL_CONFIG,
            "fitness_code": self.setup.FITNESS_CODE or "",
        }

        meta_path = os.path.join(self.setup.project_folder, "config_summary.txt")
        with open(meta_path, "w", encoding="utf-8") as f:
            f.write("--- Experiment Configuration ---\n")
            for k, v in config_dict.items():
                if k != "individual_config":
                    f.write(f"{k}: {v}\n")
            f.write(f"Final Seed used: {self.setup.RANDOM_SEED}\n")
            f.write(f"Penalty Factor: {self.setup.PENALTY_FACTOR}\n")
            f.write("-" * 30 + "\n")
            f.write(json.dumps(self.setup.INDIVIDUAL_CONFIG, indent=4))
            f.write("\n")

        json_meta_path = os.path.join(self.setup.project_folder, "config.evoconf")
        with open(json_meta_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=4)

        manifest_path = os.path.join(self.setup.project_folder, "manifest.json")
        best_ind = self.population.best_individual
        sel_idx = np.where(best_ind.radiomics)[0].tolist() if (best_ind and best_ind.radiomics is not None) else []
        f_names = self.dataset_meta.get("feature_names") or []
        sel_names = [str(f_names[i]) if i < len(f_names) else f"F{i}" for i in sel_idx]
        manifest = {
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "sklearn_version": sklearn.__version__,
            "cython_core_active": HAS_CYTHON_CORE,
            "seed": self.setup.RANDOM_SEED,
            "selected_feature_indices": sel_idx,
            "selected_features": sel_names,
            "dataset_sha256": {
                "train": file_sha256(config_dict.get("train_path") or config_dict.get("train_feat")),
                "val": file_sha256(config_dict.get("val_path") or config_dict.get("val_feat")),
                "test": file_sha256(config_dict.get("test_path") or config_dict.get("test_feat")),
            },
            "test_metrics": self.test_metrics,
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=4)

        csv_path = os.path.join(self.setup.project_folder, "detailed_metrics.csv")
        fieldnames = ["rank", "fitness", "mcc", "acc", "f1", "precision", "recall", "n_features", "model_type", "params"]
        with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for i, ind in enumerate(self.population.population):
                params = ind.model_param if ind.model_param is not None else {}
                writer.writerow(
                    {
                        "rank": i + 1,
                        "fitness": f"{ind.fitness:.6f}",
                        "mcc": f"{ind.mcc:.6f}" if ind.mcc is not None else "0.0",
                        "acc": f"{ind.acc:.6f}" if ind.acc is not None else "0.0",
                        "f1": f"{ind.f1:.6f}" if ind.f1 is not None else "0.0",
                        "precision": f"{ind.prec:.6f}" if ind.prec is not None else "0.0",
                        "recall": f"{ind.recall:.6f}" if ind.recall is not None else "0.0",
                        "n_features": int(ind.radiomics.sum()) if ind.radiomics is not None else 0,
                        "model_type": ind.model_name,
                        "params": json.dumps(params),
                    }
                )
        logger.info(f"Detailed metrics saved to {csv_path}")

    def run_robustness_report(self, best_individuals: list):
        logger.info("\nFEATURE STABILITY REPORT")
        for ind in best_individuals:
            ind.ensure_phenotype()

        all_features = np.array([ind.radiomics.astype(int) for ind in best_individuals])
        selection_counts = np.sum(all_features, axis=0)
        stability_ratio = selection_counts / max(1, len(best_individuals))
        stable_features = np.where(stability_ratio >= 0.7)[0]

        logger.info(f"Total runs: {len(best_individuals)}")
        logger.info(f"Features selected in >= 70% of runs: {len(stable_features)}")
        if len(stable_features) > 0:
            logger.info(f"Stable Feature Indices: {stable_features.tolist()}")

        models = [ind.model_name for ind in best_individuals]
        unique_models, counts = np.unique(models, return_counts=True)
        for m, c in zip(unique_models, counts):
            logger.info(f"  - {m}: {c}/{len(best_individuals)} runs")

    def welcome(self):
        logger.info("=" * 72)
        logger.info("EVO-FEATURESEL | High-Performance Evolutionary Feature & Model Selection")
        logger.info("=" * 72)

    def description(self, descr: str):
        logger.info(descr)

    def log_top_five(self):
        logger.info("-------- Top 5 Individuals Fitness --------")
        for i in range(min(5, len(self.population.population))):
            ind = self.population.population[i]
            mcc_val = ind.mcc if ind.mcc is not None else 0.0
            logger.info(f"I{i + 1}: fitness={ind.fitness:.4f} (MCC={mcc_val:.4f})")

    def log_tail(self):
        logger.info("--- Experiment summary ranking ---")
        limit = min(10, len(self.population.population))
        for i in range(limit):
            ind = self.population.population[i]
            ind.ensure_phenotype()
            n_sel = int(ind.radiomics.sum()) if ind.radiomics is not None else 0
            mcc_val = ind.mcc if ind.mcc is not None else 0.0
            logger.info(f"Rank {i + 1}: fitness={ind.fitness:.4f} | MCC={mcc_val:.4f} | Selected={n_sel} | Model={ind.model_name}")


def execute_experiment(
    params: Dict[str, Any],
    on_generation: Optional[Callable[[int, float, float, Dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    enable_console_log: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Single unified experiment driver used identically by CLI, GUI, and Python callers.
    Enforces zero pre-split data leakage, Nested Stratified K-Fold CV when cv_folds > 1,
    inner Stratified CV when val_path is absent, and one-shot held-out test evaluation.
    """
    train_path = params.get("train_path") or params.get("train_feat")
    val_path = params.get("val_path") or params.get("val_feat") or None
    test_path = params.get("test_path") or params.get("test_feat") or None
    train_lbl = params.get("train_labels_path") or params.get("train_labels") or None
    val_lbl = params.get("val_labels_path") or params.get("val_labels") or None
    test_lbl = params.get("test_labels_path") or params.get("test_labels") or None

    impute = bool(params.get("impute", True))
    pca = bool(params.get("pca", False))
    lda = bool(params.get("lda", False))
    raw_scaler = params.get("scaler_type") if params.get("scaler_type") is not None else params.get("scaler")
    scaler_type = raw_scaler if raw_scaler is not None else "Standard"
    pop_size = int(params.get("pop_size", 50))
    generations = int(params.get("generations", 10))
    seed = int(params.get("seed", 42))
    alpha = float(params.get("alpha", 0.5))
    penalty = float(params.get("penalty_factor", params.get("penalty", 0.01)))
    patience = int(params.get("patience", 120))
    workers = params.get("workers")
    workers = int(workers) if workers not in (None, "", 0) else None
    early_stopping_folds = bool(params.get("early_stopping_folds", True))
    cv_folds = int(params.get("cv_folds", 1))
    robustness_runs = int(params.get("robustness_runs", 1))
    if pop_size < 1 or generations < 0 or patience <= 0 or cv_folds < 1 or robustness_runs < 1:
        raise ValueError(
            f"Invalid experiment bounds: pop_size={pop_size}, generations={generations}, "
            f"patience={patience}, cv_folds={cv_folds}, robustness_runs={robustness_runs}."
        )
    allow_unsafe = bool(params.get("allow_unsafe_code", False))
    exp_folder = params.get("experiment_folder") or params.get("exp_folder") or "experiment"
    proj_prefix = params.get("project_prefix") if params.get("project_prefix") is not None else params.get("prefix", "run_")
    use_timestamp = bool(params.get("use_timestamp", True))
    description = params.get("description", "Evolutionary Feature Selection Experiment")
    ind_config = params.get("individual_config") or get_default_individual_config()
    fitness_code = params.get("fitness_code") or None

    # Pre-flight AST & 5-scenario numeric safety check BEFORE loading datasets or spawning workers
    if fitness_code:
        report = validate_fitness_code(fitness_code, penalty_factor=penalty)
        logger.info(f"Custom fitness verified (AST sandbox OK): {report['preview_scores']}")

    logger.info("Loading datasets (leak-free raw splits)...")
    (X_train_raw, X_val_raw, X_test_raw), (y_train, y_val, y_test), meta = load_raw_datasets(
        train_path, val_path, test_path, train_lbl, val_lbl, test_lbl
    )
    n_classes = meta["n_classes"]

    # --- Mode A: Leak-Free Nested Stratified K-Fold Cross-Validation ---
    if cv_folds > 1:
        root_setup = Setup(
            project_prefix=proj_prefix,
            experiment_folder=exp_folder,
            use_timestamp=use_timestamp,
            DESCRIPTION=description,
            INDIVIDUAL_CONFIG=ind_config,
        )
        parent_folder = root_setup.ensure_project_folder()
        logger.info(f"Starting {cv_folds}-fold Nested Stratified Cross-Validation in {parent_folder}...")

        if X_val_raw is not None:
            X_pool = np.vstack((X_train_raw, X_val_raw))
            y_pool = np.concatenate((y_train, y_val))
        else:
            X_pool, y_pool = X_train_raw, y_train

        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        fold_results = []

        for fold_k, (tr_idx, outer_val_idx) in enumerate(skf.split(X_pool, y_pool)):
            if cancel_event is not None and cancel_event.is_set():
                return None

            t_fold = time.perf_counter()
            logger.info(f"--- Fold {fold_k + 1}/{cv_folds} ---")
            X_outer_tr, y_outer_tr = X_pool[tr_idx], y_pool[tr_idx]
            X_outer_val, y_outer_val = X_pool[outer_val_idx], y_pool[outer_val_idx]

            # Leak-free inner CV folds: preprocessing (including PCA/LDA) fitted strictly inside each inner train split
            inner_data, inner_labels, pca_comp, lda_comp = _build_inner_folds(
                X_outer_tr, y_outer_tr, seed=seed + fold_k, pca=pca, lda=lda, scaler_type=scaler_type, impute=impute, n_inner=3
            )
            # Fit outer-fold preprocessor strictly on X_outer_tr using matching component count for unbiased outer eval
            X_outer_tr_t, X_outer_val_t, _, fold_preproc = fit_transform_splits(
                X_outer_tr,
                y_outer_tr,
                X_outer_val,
                None,
                pca=pca,
                lda=lda,
                scaler_type=scaler_type,
                impute=impute,
                pca_components=pca_comp,
                lda_components=lda_comp,
            )

            fold_setup = Setup(
                POP_SIZE=pop_size,
                PENALTY_FACTOR=penalty,
                PATIENCE=patience,
                MAX_WORKERS=workers,
                EARLY_STOPPING_FOLDS=early_stopping_folds,
                RANDOM_SEED=seed + fold_k,
                N_CLASSES=n_classes,
                ALLOW_UNSAFE_CODE=allow_unsafe,
                DESCRIPTION=f"{description} (Fold {fold_k + 1}/{cv_folds})",
                INDIVIDUAL_CONFIG=ind_config,
                FITNESS_CODE=fitness_code,
                METADATA=dict(params),
                experiment_folder=parent_folder,
                project_prefix=f"fold_{fold_k + 1}",
                use_timestamp=False,
            )
            fold_setup.BITS = {"features": X_outer_tr_t.shape[1]}
            fold_setup.calculate_filament_len()
            fold_setup.DATA = inner_data
            fold_setup.LABELS = inner_labels

            pop = Population(setup=fold_setup)
            runner = Runner(setup=fold_setup, population=pop, enable_console_log=enable_console_log)
            runner.preprocessor = fold_preproc
            runner.dataset_meta = meta
            runner.test_data = (X_outer_val_t, y_outer_val)

            def _on_cv_inner(inner_gen: int, inner_best: float, inner_avg: float, inner_stats: Dict[str, Any]):
                if on_generation is None:
                    return
                total_steps = cv_folds * (generations + 1)
                done_steps = fold_k * (generations + 1) + inner_gen + 1
                inner_stats["axis_mode"] = "cv_inner"
                inner_stats["cv_fold"] = fold_k + 1
                inner_stats["cv_total"] = cv_folds
                inner_stats["inner_gen"] = inner_gen
                inner_stats["total_generations"] = generations
                inner_stats["progress_current"] = done_steps
                inner_stats["progress_total"] = total_steps
                if "gen_time" in inner_stats:
                    inner_stats["eta"] = inner_stats["gen_time"] * max(0, total_steps - done_steps)
                on_generation(inner_gen, inner_best, inner_avg, inner_stats)

            res = runner.run(
                generations=generations,
                alpha=alpha,
                on_generation=_on_cv_inner if on_generation is not None else None,
                cancel_event=cancel_event,
                X_train_final=X_outer_tr_t,
                y_train_final=y_outer_tr,
            )
            if res is None:
                return None

            outer_m = runner.test_metrics or {}
            stats = compute_population_stats(
                pop.population,
                fold_setup.BITS,
                feature_names=meta.get("feature_names"),
                mutation_rate=pop.mutation_rate,
            )
            elapsed_fold = time.perf_counter() - t_fold
            stats["axis_mode"] = "cv_outer"
            stats["cv_fold"] = fold_k + 1
            stats["cv_total"] = cv_folds
            stats["progress_current"] = (fold_k + 1) * (generations + 1)
            stats["progress_total"] = cv_folds * (generations + 1)
            stats["gen_time"] = elapsed_fold
            stats["eta"] = elapsed_fold * (cv_folds - fold_k - 1)
            # Report unbiased outer-fold test metrics (respecting custom fitness_code when supplied)
            outer_mcc = outer_m.get("mcc", res["mcc"])
            outer_acc = outer_m.get("acc", res["acc"])
            outer_f1 = outer_m.get("f1", res["f1"])
            outer_prec = outer_m.get("prec", res["prec"])
            outer_rec = outer_m.get("recall", res["recall"])
            if fitness_code:
                outer_ctx = build_metrics_context(
                    mcc=outer_mcc,
                    acc=outer_acc,
                    f1=outer_f1,
                    prec=outer_prec,
                    recall=outer_rec,
                    cm=outer_m.get("cm"),
                    n_features=fold_setup.BITS["features"],
                    n_selected=res["features_count"],
                    penalty_factor=penalty,
                    n_classes=n_classes,
                )
                outer_fn = compile_safe_fitness(fitness_code)
                dummy = np.zeros(1, dtype=np.int64)
                outer_fitness = float(outer_fn(dummy, dummy, fold_setup.BITS["features"], res["features_count"], outer_ctx))
            else:
                outer_fitness = float(outer_mcc - penalty * (res["features_count"] / max(1, fold_setup.BITS["features"])))
            stats["best_mcc"] = outer_mcc
            stats["best_acc"] = outer_acc
            stats["best_f1"] = outer_f1
            stats["best_prec"] = outer_prec
            stats["best_recall"] = outer_rec

            fold_record = {
                "fold": fold_k + 1,
                "inner_fitness": res["fitness"],
                "fitness": outer_fitness,
                "mcc": outer_mcc,
                "acc": outer_m.get("acc", res["acc"]),
                "f1": outer_m.get("f1", res["f1"]),
                "prec": outer_m.get("prec", res["prec"]),
                "recall": outer_m.get("recall", res["recall"]),
                "model_type": res["model_type"],
                "features_count": res["features_count"],
            }
            fold_results.append(fold_record)

            if on_generation is not None:
                on_generation(fold_k + 1, outer_fitness, stats["avg_fitness"], stats)

        if not fold_results:
            return None

        avg_mcc = float(np.mean([r["mcc"] for r in fold_results]))
        std_mcc = float(np.std([r["mcc"] for r in fold_results]))
        avg_fitness = float(np.mean([r["fitness"] for r in fold_results]))
        std_fitness = float(np.std([r["fitness"] for r in fold_results]))
        models = [r["model_type"] for r in fold_results]
        most_common_model = max(set(models), key=models.count)

        summary = {
            "fitness": avg_fitness,
            "std_fitness": std_fitness,
            "mcc": avg_mcc,
            "std_mcc": std_mcc,
            "acc": float(np.mean([r["acc"] for r in fold_results])),
            "f1": float(np.mean([r["f1"] for r in fold_results])),
            "prec": float(np.mean([r["prec"] for r in fold_results])),
            "recall": float(np.mean([r["recall"] for r in fold_results])),
            "model_type": f"{most_common_model} ({cv_folds}-Fold Nested CV)",
            "features_count": float(np.mean([r["features_count"] for r in fold_results])),
            "folds": fold_results,
            "output_folder": parent_folder,
        }
        with open(os.path.join(parent_folder, "cv_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4)
        logger.info(f"Nested CV Completed. Outer MCC: {avg_mcc:.4f} +/- {std_mcc:.4f}")
        return summary

    # --- Mode B: Single Run (with leak-free inner CV when val_path is omitted, and strict held-out test eval) ---
    if X_val_raw is not None:
        X_tr_t, X_val_t, X_te_t, preproc = fit_transform_splits(
            X_train_raw, y_train, X_val_raw, X_test_raw, pca=pca, lda=lda, scaler_type=scaler_type, impute=impute
        )
        data_evo: Any = (X_tr_t, X_val_t)
        labels_evo: Any = (y_train, y_val)
    else:
        logger.info("No explicit validation CSV provided; using leak-free 3-fold inner Stratified CV on Train split.")
        data_evo, labels_evo, pca_comp, lda_comp = _build_inner_folds(
            X_train_raw, y_train, seed=seed, pca=pca, lda=lda, scaler_type=scaler_type, impute=impute, n_inner=3
        )
        X_tr_t, _, X_te_t, preproc = fit_transform_splits(
            X_train_raw,
            y_train,
            None,
            X_test_raw,
            pca=pca,
            lda=lda,
            scaler_type=scaler_type,
            impute=impute,
            pca_components=pca_comp,
            lda_components=lda_comp,
        )

    setup = Setup(
        POP_SIZE=pop_size,
        PENALTY_FACTOR=penalty,
        PATIENCE=patience,
        MAX_WORKERS=workers,
        EARLY_STOPPING_FOLDS=early_stopping_folds,
        RANDOM_SEED=seed,
        N_ROBUSTNESS_RUNS=robustness_runs,
        N_CLASSES=n_classes,
        ALLOW_UNSAFE_CODE=allow_unsafe,
        DESCRIPTION=description,
        INDIVIDUAL_CONFIG=ind_config,
        FITNESS_CODE=fitness_code,
        METADATA=dict(params),
        experiment_folder=exp_folder,
        project_prefix=proj_prefix,
        use_timestamp=use_timestamp,
    )
    setup.BITS = {"features": X_tr_t.shape[1]}
    setup.calculate_filament_len()
    setup.DATA = data_evo
    setup.LABELS = labels_evo

    pop = Population(setup=setup)
    runner = Runner(setup=setup, population=pop, enable_console_log=enable_console_log)
    runner.preprocessor = preproc
    runner.dataset_meta = meta
    if X_te_t is not None and y_test is not None:
        runner.test_data = (X_te_t, y_test)

    return runner.run(
        generations=generations,
        alpha=alpha,
        on_generation=on_generation,
        cancel_event=cancel_event,
        X_train_final=X_tr_t,
        y_train_final=y_train,
    )
