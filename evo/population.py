import atexit
import logging
import os
import threading
import weakref
from concurrent.futures import TimeoutError
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Dict, List, Optional

import numpy as np
from pebble import ProcessPool

from evo.individual import Individual
from evo.utils import Setup, evo_core, get_max_workers

pack_bits = evo_core.pack_bits
batch_crossover_packed = evo_core.batch_crossover_packed
batch_segment_crossover_packed = evo_core.batch_segment_crossover_packed
batch_mutation_packed = evo_core.batch_mutation_packed
batch_mutation_prng_packed = evo_core.batch_mutation_prng_packed

logger = logging.getLogger("evo.population")

# Worker-process globals holding open SharedMemory handles and zero-copy NumPy views
_WORKER_SHM_HANDLES: List[SharedMemory] = []
_WORKER_DATA: Any = None
_WORKER_LABELS: Any = None


def _attach_shm_array(desc: Dict[str, Any]) -> np.ndarray:
    shm = SharedMemory(name=desc["name"])
    _WORKER_SHM_HANDLES.append(shm)
    view = np.ndarray(tuple(desc["shape"]), dtype=np.dtype(desc["dtype"]), buffer=shm.buf)
    view.flags.writeable = False
    return view


def _init_worker_shm(payload: Dict[str, Any]):
    """Attaches read-only SharedMemory NumPy views once per worker process."""
    global _WORKER_DATA, _WORKER_LABELS, _WORKER_SHM_HANDLES
    _WORKER_SHM_HANDLES.clear()
    mode = payload["mode"]
    if mode == "folds":
        _WORKER_DATA = [(_attach_shm_array(d[0]), _attach_shm_array(d[1])) for d in payload["data"]]
        _WORKER_LABELS = [(_attach_shm_array(l[0]), _attach_shm_array(l[1])) for l in payload["labels"]]
    else:
        _WORKER_DATA = (_attach_shm_array(payload["data"][0]), _attach_shm_array(payload["data"][1]))
        _WORKER_LABELS = (_attach_shm_array(payload["labels"][0]), _attach_shm_array(payload["labels"][1]))


_ACTIVE_POPULATIONS: "weakref.WeakSet[Population]" = weakref.WeakSet()


def _cleanup_all_pools():
    for pop in list(_ACTIVE_POPULATIONS):
        try:
            pop.close_pool(kill=True)
        except Exception:
            pass


atexit.register(_cleanup_all_pools)


class Population:
    def __init__(self, setup: Setup) -> None:
        self.setup = setup
        self._population: List[Individual] = []
        self._offspring: List[Individual] = []
        self.mutation_rate: float = 0.05
        self.best_individual: Optional[Individual] = None

        self._pool: Optional[ProcessPool] = None
        self._shm_blocks: List[SharedMemory] = []
        self._eval_cache: Dict[bytes, Dict[str, Any]] = {}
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
        return self._offspring

    @property
    def bestindividual(self) -> Optional[Individual]:
        return self.best_individual

    def _alloc_shm(self, arr: np.ndarray) -> Dict[str, Any]:
        c_arr = np.ascontiguousarray(arr)
        nbytes = max(1, int(c_arr.nbytes))
        shm = SharedMemory(create=True, size=nbytes)
        self._shm_blocks.append(shm)
        buf_view = np.ndarray(c_arr.shape, dtype=c_arr.dtype, buffer=shm.buf)
        buf_view[:] = c_arr
        return {"name": shm.name, "shape": list(c_arr.shape), "dtype": str(c_arr.dtype)}

    def open_pool(self) -> None:
        """Allocates SharedMemory buffers and starts one persistent pebble ProcessPool."""
        if self._pool is not None:
            return
        if self.setup.DATA is None or self.setup.LABELS is None:
            raise ValueError("setup.DATA and setup.LABELS must be set before opening worker pool.")

        try:
            if isinstance(self.setup.DATA, list):
                payload = {
                    "mode": "folds",
                    "data": [(self._alloc_shm(xtr), self._alloc_shm(xv)) for xtr, xv in self.setup.DATA],
                    "labels": [(self._alloc_shm(ytr), self._alloc_shm(yv)) for ytr, yv in self.setup.LABELS],
                }
            else:
                payload = {
                    "mode": "single",
                    "data": (self._alloc_shm(self.setup.DATA[0]), self._alloc_shm(self.setup.DATA[1])),
                    "labels": (self._alloc_shm(self.setup.LABELS[0]), self._alloc_shm(self.setup.LABELS[1])),
                }

            explicit_w = getattr(self.setup, "MAX_WORKERS", None)
            if explicit_w:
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

    def _enabled_models(self) -> list:
        return [m for m in self.setup.INDIVIDUAL_CONFIG["models"] if m.get("enabled", True)]

    def _make_individual(self, genes: np.ndarray, random_state: int, cython_layout=None, enabled_models=None) -> Individual:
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
        )
        ind.ensure_phenotype()
        return ind

    def init_individual(self, genes=None) -> Individual:
        if genes is None or isinstance(genes, (int, np.integer)):
            unpacked_genes = self.setup.rng.choice(self.setup.GENES, size=self.setup.FILAMENT_LEN).astype(np.int8)
            genes = pack_bits(unpacked_genes)
        ind = self._make_individual(genes, self.setup.RANDOM_SEED)
        ind.fitness_eval(self.setup.DATA, self.setup.LABELS, keep_model=True)
        return ind

    @staticmethod
    def _evaluate_individual_worker(args) -> Dict[str, Any]:
        """Worker entrypoint returning compact scalar telemetry (<128 bytes, no pickled models)."""
        (
            genes,
            filament_len,
            bits,
            project_folder,
            random_state,
            penalty_factor,
            cython_layout,
            enabled_models,
            fitness_code,
            n_classes,
            allow_unsafe_code,
        ) = args
        ind = Individual(
            filament_len,
            genes,
            bits,
            project_folder,
            random_state,
            penalty_factor=penalty_factor,
            cython_layout=cython_layout,
            enabled_models=enabled_models,
            fitness_code=fitness_code,
            n_classes=n_classes,
            allow_unsafe_code=allow_unsafe_code,
        )
        ind.fitness_eval(_WORKER_DATA, _WORKER_LABELS, keep_model=False)
        return {
            "fitness": ind.fitness,
            "mcc": ind.mcc,
            "acc": ind.acc,
            "f1": ind.f1,
            "prec": ind.prec,
            "recall": ind.recall,
            "cm": ind.cm,
        }

    def _evaluate_batch(self, genes_list: List[np.ndarray], seed_offset: int) -> List[Individual]:
        """Evaluates a batch of packed genomes using memoization and the persistent ProcessPool."""
        n_total = len(genes_list)
        if n_total == 0:
            return []

        self.open_pool()
        cython_layout = self.setup.get_cython_layout()
        enabled_models = self._enabled_models()
        fitness_code = getattr(self.setup, "FITNESS_CODE", None)
        n_classes = getattr(self.setup, "N_CLASSES", 2)
        allow_unsafe = getattr(self.setup, "ALLOW_UNSAFE_CODE", False)

        ss = np.random.SeedSequence([int(self.setup.RANDOM_SEED), int(seed_offset)])
        child_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(n_total)]

        # Deduplicate against cross-generation cache and within current batch
        novel_keys: List[bytes] = []
        novel_args: List[tuple] = []
        seen_novel = set()

        for i, genes in enumerate(genes_list):
            key = np.asarray(genes, dtype=np.uint8).tobytes()
            if key not in self._eval_cache and key not in seen_novel:
                seen_novel.add(key)
                novel_keys.append(key)
                novel_args.append(
                    (
                        np.asarray(genes, dtype=np.uint8),
                        self.setup.FILAMENT_LEN,
                        self.setup.BITS,
                        self.setup.project_folder,
                        child_seeds[i],
                        self.setup.PENALTY_FACTOR,
                        cython_layout,
                        enabled_models,
                        fitness_code,
                        n_classes,
                        allow_unsafe,
                    )
                )

        if novel_args:
            cache_hits = n_total - len(novel_args)
            if cache_hits > 0:
                logger.debug(f"Evaluating {len(novel_args)} novel genomes ({cache_hits} cached/duplicate skipped)...")
            future = self._pool.map(Population._evaluate_individual_worker, novel_args, timeout=self.setup.PATIENCE)
            iterator = future.result()
            idx = 0
            while idx < len(novel_keys):
                if self.cancel_event is not None and self.cancel_event.is_set():
                    future.cancel()
                    self.close_pool(kill=True)
                    break
                try:
                    res = next(iterator)
                except StopIteration:
                    break
                except TimeoutError:
                    logger.warning("Individual evaluation timed out! Assigning penalty fitness (-1.0).")
                    res = {"fitness": -1.0, "mcc": 0.0, "acc": 0.0, "f1": 0.0, "prec": 0.0, "recall": 0.0, "cm": None}
                except Exception as error:
                    logger.error(f"Individual evaluation failed: {error}")
                    res = {"fitness": -1.0, "mcc": 0.0, "acc": 0.0, "f1": 0.0, "prec": 0.0, "recall": 0.0, "cm": None}

                # Cache valid evaluations; do not permanently poison cache on transient timeout if cancelled
                self._eval_cache[novel_keys[idx]] = res
                idx += 1

        fallback_res = {"fitness": -1.0, "mcc": 0.0, "acc": 0.0, "f1": 0.0, "prec": 0.0, "recall": 0.0, "cm": None}
        individuals: List[Individual] = []
        for i, genes in enumerate(genes_list):
            key = np.asarray(genes, dtype=np.uint8).tobytes()
            res = self._eval_cache.get(key, fallback_res)
            ind = self._make_individual(
                np.asarray(genes, dtype=np.uint8),
                child_seeds[i],
                cython_layout=cython_layout,
                enabled_models=enabled_models,
            )
            ind._fitness = res["fitness"]
            ind.mcc = res["mcc"]
            ind.acc = res["acc"]
            ind.f1 = res["f1"]
            ind.prec = res["prec"]
            ind.recall = res["recall"]
            ind.cm = res["cm"]
            individuals.append(ind)

        return individuals

    def init_population(self) -> None:
        self.clear_cache()
        pop_size = int(self.setup.POP_SIZE)
        n_feat = int(self.setup.BITS["features"])
        fil_len = int(self.setup.FILAMENT_LEN)
        logger.info(f"Initializing population of size {pop_size}...")

        candidates_genes: List[np.ndarray] = []

        # 1. Dense all-ones seed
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
        # 3. Random individuals for the remainder
        for _ in range(pop_size - n_seeds):
            unpacked = self.setup.rng.choice(self.setup.GENES, size=fil_len).astype(np.int8)
            if n_feat > 0 and not np.any(unpacked[:n_feat]):
                unpacked[int(self.setup.rng.integers(0, n_feat))] = 1
            candidates_genes.append(pack_bits(unpacked))

        logger.info(f"Evaluating initial population ({n_seeds} dense/sparse seeds + {pop_size - n_seeds} random) in parallel...")
        self._population = self._evaluate_batch(candidates_genes, seed_offset=0)
        self._population.sort(key=lambda x: x.fitness, reverse=True)
        self.best_individual = self._population[0] if self._population else None

    def crossover(self) -> None:
        n_pop = len(self._population)
        if n_pop == 0:
            return

        # Tournament selection (k=3): _population is sorted descending, so min index wins tournament
        k = min(3, n_pop)
        p1_indices = self.setup.rng.integers(0, n_pop, size=(n_pop, k)).min(axis=1).astype(np.int32)
        p2_indices = self.setup.rng.integers(0, n_pop, size=(n_pop, k)).min(axis=1).astype(np.int32)
        seeds = self.setup.rng.integers(1, 2**63 - 1, size=n_pop, dtype=np.uint64)

        parents_pool = np.array([ind.genes for ind in self._population], dtype=np.uint8)
        offspring_genes_pool = batch_segment_crossover_packed(
            parents_pool,
            p1_indices,
            p2_indices,
            seeds,
            int(self.setup.BITS["features"]),
            int(self.setup.BITS.get("model_selection", 0)),
            int(self.setup.FILAMENT_LEN),
        )

        cython_layout = self.setup.get_cython_layout()
        enabled_models = self._enabled_models()
        self._offspring = [
            self._make_individual(
                offspring_genes_pool[i],
                self.setup.RANDOM_SEED,
                cython_layout=cython_layout,
                enabled_models=enabled_models,
            )
            for i in range(n_pop)
        ]

    def mutation(self, epoch: int, tot_epoch: int, alpha: float = 0.5) -> None:
        n_off = len(self._offspring)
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
        offspring_pool = np.array([ind.genes for ind in self._offspring], dtype=np.uint8)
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
        self.best_individual = self._population[0] if self._population else None
