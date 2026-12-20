import atexit
import logging
import math
import sys
import threading
import weakref
from concurrent.futures import TimeoutError
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pebble import ProcessPool

from evo.individual import Individual
from evo.utils import Setup, evo_core, get_max_workers

pack_bits = evo_core.pack_bits
count_set_bits_packed = evo_core.count_set_bits_packed
batch_crossover_packed = evo_core.batch_crossover_packed
batch_segment_crossover_packed = evo_core.batch_segment_crossover_packed
batch_mutation_packed = evo_core.batch_mutation_packed
batch_mutation_prng_packed = evo_core.batch_mutation_prng_packed

logger = logging.getLogger("evo.population")

# Relative runtime cost weights for Longest-Processing-Time-First (LPT) worker dispatch
_MODEL_COST_WEIGHTS = {
    "GradientBoostingClassifier": 5.0,
    "MLPClassifier": 4.5,
    "SVC": 4.0,
    "RandomForestClassifier": 2.5,
    "ExtraTreesClassifier": 2.0,
    "LogisticRegression": 1.2,
    "KNeighborsClassifier": 1.0,
    "GaussianNB": 0.5,
    "DecisionTreeClassifier": 0.6,
}

# Worker-process globals holding open SharedMemory handles, zero-copy NumPy views, and static run config
_WORKER_SHM_HANDLES: List[SharedMemory] = []
_WORKER_DATA: Any = None
_WORKER_LABELS: Any = None
_WORKER_CONFIG: Dict[str, Any] = {}


def _close_worker_shm() -> None:
    for shm in _WORKER_SHM_HANDLES:
        try:
            shm.close()
        except Exception:
            pass
    _WORKER_SHM_HANDLES.clear()


def _attach_shm_array(desc: Dict[str, Any]) -> np.ndarray:
    # Prevent worker resource_tracker from prematurely unlinking parent-owned /dev/shm segments on POSIX
    if sys.version_info >= (3, 13):
        shm = SharedMemory(name=desc["name"], track=False)
    else:
        shm = SharedMemory(name=desc["name"])
        if sys.platform != "win32":
            try:
                from multiprocessing import resource_tracker

                resource_tracker.unregister(shm._name, "shared_memory")
            except Exception:
                pass
    _WORKER_SHM_HANDLES.append(shm)
    order = desc.get("order", "C")
    view = np.ndarray(tuple(desc["shape"]), dtype=np.dtype(desc["dtype"]), buffer=shm.buf, order=order)
    view.flags.writeable = False
    return view


def _init_worker_shm(payload: Dict[str, Any]):
    """Attaches read-only SharedMemory NumPy views and static experiment metadata once per worker."""
    global _WORKER_DATA, _WORKER_LABELS, _WORKER_CONFIG
    _close_worker_shm()
    atexit.register(_close_worker_shm)

    mode = payload["mode"]
    if mode == "folds":
        _WORKER_DATA = [(_attach_shm_array(d[0]), _attach_shm_array(d[1])) for d in payload["data"]]
        _WORKER_LABELS = [(_attach_shm_array(l[0]), _attach_shm_array(l[1])) for l in payload["labels"]]
    else:
        _WORKER_DATA = (_attach_shm_array(payload["data"][0]), _attach_shm_array(payload["data"][1]))
        _WORKER_LABELS = (_attach_shm_array(payload["labels"][0]), _attach_shm_array(payload["labels"][1]))
    _WORKER_CONFIG = payload.get("config", {})


_ACTIVE_POPULATIONS: "weakref.WeakSet[Population]" = weakref.WeakSet()


def _cleanup_all_pools():
    for pop in list(_ACTIVE_POPULATIONS):
        try:
            pop.close_pool(kill=True)
        except Exception:
            pass


atexit.register(_cleanup_all_pools)


class Population:
    """Manages evolutionary population, persistent SharedMemory ProcessPool, and genetic operators."""

    def __init__(self, setup: Setup) -> None:
        self.setup = setup
        self._population: List[Individual] = []
        self._offspring: List[Individual] = []
        self._offspring_genes: Optional[np.ndarray] = None
        self.mutation_rate: float = 0.05
        self.best_individual: Optional[Individual] = None

        self._pool: Optional[ProcessPool] = None
        self._shm_blocks: List[SharedMemory] = []
        self._eval_cache: Dict[bytes, Dict[str, Any]] = {}
        self._phenotype_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self.cancel_event: Optional[threading.Event] = None
        _ACTIVE_POPULATIONS.add(self)

    def __enter__(self) -> "Population":
        self.open_pool()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close_pool(kill=(exc_type is not None))

    @property
    def population(self) -> List[Individual]:
        return self._population

    @property
    def offspring(self) -> List[Individual]:
        if not self._offspring and self._offspring_genes is not None:
            cython_layout = self.setup.get_cython_layout()
            enabled_models = self._enabled_models()
            self._offspring = [
                self._make_individual(
                    self._offspring_genes[i],
                    self.setup.RANDOM_SEED,
                    cython_layout=cython_layout,
                    enabled_models=enabled_models,
                )
                for i in range(self._offspring_genes.shape[0])
            ]
        return self._offspring

    @property
    def bestindividual(self) -> Optional[Individual]:
        return self.best_individual

    def _alloc_shm(self, arr: np.ndarray, fortran: bool = False) -> Dict[str, Any]:
        order = "F" if (fortran and arr.ndim == 2) else "C"
        aligned = np.asfortranarray(arr) if order == "F" else np.ascontiguousarray(arr)
        nbytes = max(1, int(aligned.nbytes))
        shm = SharedMemory(create=True, size=nbytes)
        self._shm_blocks.append(shm)
        buf_view = np.ndarray(aligned.shape, dtype=aligned.dtype, buffer=shm.buf, order=order)
        buf_view[:] = aligned
        return {"name": shm.name, "shape": list(aligned.shape), "dtype": str(aligned.dtype), "order": order}

    def open_pool(self) -> None:
        """Allocates Fortran-contiguous SharedMemory buffers and starts one persistent pebble ProcessPool."""
        if self._pool is not None:
            return
        if self.setup.DATA is None or self.setup.LABELS is None:
            raise ValueError("setup.DATA and setup.LABELS must be set before opening worker pool.")

        try:
            static_cfg = {
                "filament_len": int(self.setup.FILAMENT_LEN),
                "bits": dict(self.setup.BITS),
                "project_folder": self.setup.project_folder,
                "penalty_factor": float(self.setup.PENALTY_FACTOR),
                "cython_layout": self.setup.get_cython_layout(),
                "enabled_models": self._enabled_models(),
                "fitness_code": getattr(self.setup, "FITNESS_CODE", None),
                "n_classes": int(getattr(self.setup, "N_CLASSES", 2)),
                "allow_unsafe_code": bool(getattr(self.setup, "ALLOW_UNSAFE_CODE", False)),
                "early_stopping_folds": bool(getattr(self.setup, "EARLY_STOPPING_FOLDS", True)),
            }

            if isinstance(self.setup.DATA, list):
                payload = {
                    "mode": "folds",
                    "data": [(self._alloc_shm(xtr, fortran=True), self._alloc_shm(xv, fortran=True)) for xtr, xv in self.setup.DATA],
                    "labels": [(self._alloc_shm(ytr), self._alloc_shm(yv)) for ytr, yv in self.setup.LABELS],
                    "config": static_cfg,
                }
            else:
                payload = {
                    "mode": "single",
                    "data": (self._alloc_shm(self.setup.DATA[0], fortran=True), self._alloc_shm(self.setup.DATA[1], fortran=True)),
                    "labels": (self._alloc_shm(self.setup.LABELS[0]), self._alloc_shm(self.setup.LABELS[1])),
                    "config": static_cfg,
                }

            explicit_w = getattr(self.setup, "MAX_WORKERS", None)
            if explicit_w is not None and int(explicit_w) >= 1:
                n_workers = max(1, min(int(explicit_w), int(self.setup.POP_SIZE)))
            else:
                n_workers = max(1, min(get_max_workers(), int(self.setup.POP_SIZE)))
            self._pool = ProcessPool(
                max_workers=n_workers,
                initializer=_init_worker_shm,
                initargs=(payload,),
            )
        except Exception:
            self.close_pool(kill=True)
            raise

    def close_pool(self, kill: bool = False) -> None:
        """Stops or closes the persistent ProcessPool and unlinks SharedMemory segments."""
        if self._pool is not None:
            try:
                if kill:
                    self._pool.stop()
                else:
                    self._pool.close()
                self._pool.join(timeout=2)
            except Exception:
                try:
                    self._pool.stop()
                except Exception:
                    pass
            finally:
                self._pool = None

        for shm in self._shm_blocks:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        self._shm_blocks.clear()

    def clear_cache(self) -> None:
        self._eval_cache.clear()
        self._phenotype_cache.clear()

    def _enabled_models(self) -> list:
        return [m for m in self.setup.INDIVIDUAL_CONFIG["models"] if m.get("enabled", True)]

    def _make_individual(
        self,
        genes: np.ndarray,
        random_state: int,
        cython_layout=None,
        enabled_models=None,
        packed: bool = True,
    ) -> Individual:
        if cython_layout is None:
            cython_layout = self.setup.get_cython_layout()
        if enabled_models is None:
            enabled_models = self._enabled_models()
        ind = Individual(
            self.setup.FILAMENT_LEN,
            genes=genes,
            bits=self.setup.BITS,
            project_folder=self.setup.project_folder,
            random_state=random_state,
            penalty_factor=self.setup.PENALTY_FACTOR,
            cython_layout=cython_layout,
            enabled_models=enabled_models,
            fitness_code=getattr(self.setup, "FITNESS_CODE", None),
            n_classes=getattr(self.setup, "N_CLASSES", 2),
            allow_unsafe_code=getattr(self.setup, "ALLOW_UNSAFE_CODE", False),
            packed=packed,
        )
        ind.ensure_phenotype()
        return ind

    def init_individual(self, genes=None) -> Individual:
        if genes is None or isinstance(genes, (int, np.integer)):
            unpacked_genes = self.setup.rng.choice(self.setup.GENES, size=self.setup.FILAMENT_LEN).astype(np.int8)
            genes = pack_bits(unpacked_genes)
            packed = True
        else:
            packed = None
        ind = self._make_individual(genes, self.setup.RANDOM_SEED, packed=packed)
        ind.fitness_eval(self.setup.DATA, self.setup.LABELS, keep_model=True)
        return ind

    @staticmethod
    def _evaluate_individual_worker(args) -> Dict[str, Any]:
        """Worker entrypoint receiving minimal (genes, seed, cutoff) and returning compact scalar telemetry."""
        genes, random_state, cutoff = args
        cfg = _WORKER_CONFIG
        ind = Individual(
            cfg["filament_len"],
            genes,
            cfg["bits"],
            cfg["project_folder"],
            random_state,
            penalty_factor=cfg["penalty_factor"],
            cython_layout=cfg["cython_layout"],
            enabled_models=cfg["enabled_models"],
            fitness_code=cfg["fitness_code"],
            n_classes=cfg["n_classes"],
            allow_unsafe_code=cfg["allow_unsafe_code"],
            packed=True,
        )
        ind.fitness_eval(
            _WORKER_DATA,
            _WORKER_LABELS,
            keep_model=False,
            cutoff=cutoff,
            early_stopping_folds=cfg.get("early_stopping_folds", True),
        )
        return {
            "fitness": ind.fitness,
            "evaluated": ind.evaluated,
            "pruned": ind.pruned,
            "mcc": ind.mcc,
            "acc": ind.acc,
            "f1": ind.f1,
            "prec": ind.prec,
            "recall": ind.recall,
            "cm": ind.cm,
        }

    def _evaluate_batch(self, genes_list: List[np.ndarray], seed_offset: int) -> List[Individual]:
        """Evaluates a batch of packed genomes with canonical phenotype memoization, LPT dispatch, and cutoff racing."""
        n_total = len(genes_list)
        if n_total == 0:
            return []

        self.open_pool()
        cython_layout = self.setup.get_cython_layout()
        enabled_models = self._enabled_models()

        # Compute current survivor cutoff for inner-fold racing
        cutoff: Optional[float] = None
        if len(self._population) >= int(self.setup.POP_SIZE):
            tail_fit = self._population[int(self.setup.POP_SIZE) - 1].fitness
            if math.isfinite(tail_fit):
                cutoff = float(tail_fit)

        ss = np.random.SeedSequence([int(self.setup.RANDOM_SEED), int(seed_offset)])
        child_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(n_total)]

        # Instantiate lightweight Individual wrappers once and deduplicate by genotype + canonical phenotype
        individuals: List[Individual] = []
        novel_items: List[Tuple[float, bytes, Tuple[Any, ...], tuple]] = []
        seen_pheno = set()
        n_feat = int(self.setup.BITS["features"])

        for i, genes in enumerate(genes_list):
            g_arr = np.asarray(genes, dtype=np.uint8)
            g_key = g_arr.tobytes()
            ind = self._make_individual(
                g_arr,
                child_seeds[i],
                cython_layout=cython_layout,
                enabled_models=enabled_models,
                packed=True,
            )
            individuals.append(ind)

            if g_key in self._eval_cache:
                continue
            p_key = ind.canonical_phenotype_key()
            if p_key in self._phenotype_cache:
                self._eval_cache[g_key] = self._phenotype_cache[p_key]
                continue
            if p_key in seen_pheno:
                continue

            seen_pheno.add(p_key)
            n_sel = count_set_bits_packed(g_arr, n_feat) if n_feat > 0 else 1
            est_cost = _MODEL_COST_WEIGHTS.get(ind.model_name, 2.0) * max(1, n_sel)
            novel_items.append((est_cost, g_key, p_key, (g_arr, child_seeds[i], cutoff)))

        # Longest-Processing-Time-First (LPT) ordering minimizes generation-barrier straggler tail
        novel_items.sort(key=lambda item: item[0], reverse=True)
        batch_results: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

        if novel_items:
            cache_hits = n_total - len(novel_items)
            if cache_hits > 0:
                logger.debug(f"Evaluating {len(novel_items)} novel phenotypes ({cache_hits} cached/duplicate skipped)...")
            novel_args = [item[3] for item in novel_items]
            future = self._pool.map(Population._evaluate_individual_worker, novel_args, timeout=self.setup.PATIENCE)
            iterator = future.result()
            idx = 0
            timeout_count = 0

            while idx < len(novel_items):
                if self.cancel_event is not None and self.cancel_event.is_set():
                    future.cancel()
                    self.close_pool(kill=True)
                    break
                transient_error = False
                try:
                    res = next(iterator)
                except StopIteration:
                    break
                except TimeoutError:
                    timeout_count += 1
                    transient_error = True
                    res = {
                        "fitness": float("-inf"),
                        "evaluated": False,
                        "pruned": False,
                        "mcc": 0.0,
                        "acc": 0.0,
                        "f1": 0.0,
                        "prec": 0.0,
                        "recall": 0.0,
                        "cm": None,
                    }
                except Exception as error:
                    transient_error = True
                    logger.error(f"Individual evaluation failed: {error}")
                    res = {
                        "fitness": float("-inf"),
                        "evaluated": False,
                        "pruned": False,
                        "mcc": 0.0,
                        "acc": 0.0,
                        "f1": 0.0,
                        "prec": 0.0,
                        "recall": 0.0,
                        "cm": None,
                    }

                _, g_key, p_key, _ = novel_items[idx]
                batch_results[p_key] = res
                # Cache only exact completed evaluations (never poison cache on timeout, crash, or early-fold pruning)
                if not transient_error and not res.get("pruned", False):
                    self._eval_cache[g_key] = res
                    self._phenotype_cache[p_key] = res
                idx += 1

            if timeout_count > 0:
                logger.warning(f"{timeout_count} candidate evaluation(s) timed out (patience={self.setup.PATIENCE}s).")

        fallback_res = {
            "fitness": float("-inf"),
            "evaluated": False,
            "pruned": False,
            "mcc": 0.0,
            "acc": 0.0,
            "f1": 0.0,
            "prec": 0.0,
            "recall": 0.0,
            "cm": None,
        }
        for ind in individuals:
            g_key = ind.genes.tobytes()
            res = self._eval_cache.get(g_key)
            if res is None:
                p_key = ind.canonical_phenotype_key()
                res = self._phenotype_cache.get(p_key) or batch_results.get(p_key) or fallback_res
            ind._fitness = res["fitness"]
            ind.evaluated = bool(res.get("evaluated", math.isfinite(res["fitness"])))
            ind.pruned = bool(res.get("pruned", False))
            ind.mcc = res["mcc"]
            ind.acc = res["acc"]
            ind.f1 = res["f1"]
            ind.prec = res["prec"]
            ind.recall = res["recall"]
            ind.cm = res["cm"]

        return individuals

    def init_population(self) -> None:
        self.clear_cache()
        pop_size = int(self.setup.POP_SIZE)
        n_feat = int(self.setup.BITS["features"])
        fil_len = int(self.setup.FILAMENT_LEN)
        logger.info(f"Initializing population of size {pop_size}...")

        candidates_genes: List[np.ndarray] = []

        # 1. Dense all-ones baseline seed
        if pop_size >= 1:
            candidates_genes.append(pack_bits(np.ones(fil_len, dtype=np.int8)))

        # 2. Sparse single-feature seeds (strictly inside feature segment [0, n_feat), with valid random tail bits)
        if n_feat >= 1 and len(candidates_genes) < pop_size:
            fixed_feat_indices = sorted(set([0, n_feat // 2, n_feat - 1]))
            random_feat_indices = [int(self.setup.rng.integers(0, n_feat)) for _ in range(3)]
            for f_idx in (fixed_feat_indices + random_feat_indices):
                if len(candidates_genes) >= min(7, pop_size):
                    break
                genes_unpacked = np.zeros(fil_len, dtype=np.int8)
                genes_unpacked[f_idx] = 1
                if fil_len > n_feat:
                    genes_unpacked[n_feat:] = self.setup.rng.choice(self.setup.GENES, size=fil_len - n_feat).astype(np.int8)
                candidates_genes.append(pack_bits(genes_unpacked))

        n_seeds = len(candidates_genes)
        # 3. Log-uniform sparsity seeding across [1/n_feat, 0.5] for rapid sparse convergence & faster Gen-1 fits
        rem = pop_size - n_seeds
        if rem > 0:
            low_log = math.log(max(1.0 / max(2, n_feat), 1e-4))
            high_log = math.log(0.5)
            for _ in range(rem):
                unpacked = np.zeros(fil_len, dtype=np.int8)
                if n_feat > 0:
                    p_feat = math.exp(float(self.setup.rng.uniform(low_log, high_log)))
                    unpacked[:n_feat] = (self.setup.rng.random(n_feat) < p_feat).astype(np.int8)
                    if not np.any(unpacked[:n_feat]):
                        unpacked[int(self.setup.rng.integers(0, n_feat))] = 1
                if fil_len > n_feat:
                    unpacked[n_feat:] = self.setup.rng.choice(self.setup.GENES, size=fil_len - n_feat).astype(np.int8)
                candidates_genes.append(pack_bits(unpacked))

        logger.info(f"Evaluating initial population ({n_seeds} dense/sparse seeds + {rem} log-uniform random) in parallel...")
        self._population = self._evaluate_batch(candidates_genes, seed_offset=0)
        self._population.sort(key=lambda x: x.fitness, reverse=True)
        self.best_individual = self._population[0] if self._population else None

    def crossover(self) -> None:
        n_pop = len(self._population)
        if n_pop == 0:
            self._offspring = []
            self._offspring_genes = None
            return

        # Tournament selection (k=3): _population is sorted descending, so min index wins tournament
        k = min(3, n_pop)
        p1_indices = self.setup.rng.integers(0, n_pop, size=(n_pop, k)).min(axis=1).astype(np.int32)
        p2_indices = self.setup.rng.integers(0, n_pop, size=(n_pop, k)).min(axis=1).astype(np.int32)
        seeds = self.setup.rng.integers(1, 2**63 - 1, size=n_pop, dtype=np.uint64)

        parents_pool = np.array([ind.genes for ind in self._population], dtype=np.uint8)
        n_models = len(self._enabled_models())
        self._offspring_genes = batch_segment_crossover_packed(
            parents_pool,
            p1_indices,
            p2_indices,
            seeds,
            int(self.setup.BITS["features"]),
            int(self.setup.BITS.get("model_selection", 0)),
            int(self.setup.FILAMENT_LEN),
            n_models,
        )
        # Defer Individual instantiation until mutation/evaluation to avoid double allocation
        self._offspring = []

    def mutation(self, epoch: int, tot_epoch: int, alpha: float = 0.5) -> None:
        if self._offspring_genes is not None:
            offspring_pool = self._offspring_genes.copy()
            self._offspring_genes = None
        elif self._offspring:
            offspring_pool = np.array([ind.genes for ind in self._offspring], dtype=np.uint8)
        else:
            return

        n_off = offspring_pool.shape[0]
        if n_off == 0:
            return

        fil_len = max(1, int(self.setup.FILAMENT_LEN))
        p_end = min(0.5, 1.0 / fil_len)
        p_0 = min(0.25, max(p_end, 0.10 * max(0.05, float(alpha))))
        if tot_epoch > 1:
            self.mutation_rate = float(p_0 * ((p_end / p_0) ** (epoch / float(tot_epoch - 1))))
        else:
            self.mutation_rate = float(p_0)

        logger.info(f"OpenMP mutation (rate: {self.mutation_rate:.4f}) & parallel evaluation...")
        seeds = self.setup.rng.integers(1, 2**63 - 1, size=n_off, dtype=np.uint64)

        mutated_pool = batch_mutation_prng_packed(
            offspring_pool,
            self.mutation_rate,
            seeds,
            int(self.setup.FILAMENT_LEN),
        )

        self._offspring = self._evaluate_batch(
            [mutated_pool[i] for i in range(n_off)],
            seed_offset=(epoch + 1) * 100003,
        )
        self._offspring.sort(key=lambda x: x.fitness, reverse=True)

    def replace(self) -> None:
        """(mu + lambda) elitist survival with packed-genome deduplication to preserve diversity."""
        n_pop = int(self.setup.POP_SIZE)
        combined = sorted(self._population + self._offspring, key=lambda x: x.fitness, reverse=True)

        unique_survivors: List[Individual] = []
        overflow_duplicates: List[Individual] = []
        seen_genomes = set()

        for ind in combined:
            key = ind.genes.tobytes()
            if key not in seen_genomes:
                seen_genomes.add(key)
                unique_survivors.append(ind)
                if len(unique_survivors) == n_pop:
                    break
            else:
                overflow_duplicates.append(ind)

        if len(unique_survivors) < n_pop:
            needed = n_pop - len(unique_survivors)
            unique_survivors.extend(overflow_duplicates[:needed])

        self._population = unique_survivors[:n_pop]
        self._offspring.clear()
        self._offspring_genes = None
        self.best_individual = self._population[0] if self._population else None
