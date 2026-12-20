import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.datasets import make_classification
from evo.population import Population
from evo.utils import Setup, get_max_workers


def bench_workers(n_workers: int, X_tr, y_tr, X_va, y_va, pop_size: int = 24) -> float:
    setup = Setup(
        POP_SIZE=pop_size,
        MAX_WORKERS=n_workers,
        RANDOM_SEED=42,
        use_timestamp=False,
    )
    setup.BITS = {"features": X_tr.shape[1]}
    setup.calculate_filament_len()
    setup.DATA = (X_tr, X_va)
    setup.LABELS = (y_tr, y_va)

    t0 = time.perf_counter()
    with Population(setup=setup) as pop:
        pop.init_population()
        pop.crossover()
        pop.mutation(0, 5)
        pop.replace()
    return time.perf_counter() - t0


if __name__ == "__main__":
    X, y = make_classification(n_samples=300, n_features=30, n_informative=8, random_state=42)
    X_tr, y_tr = X[:220], y[:220]
    X_va, y_va = X[220:], y[220:]

    w_max = get_max_workers()
    print(f"Benchmarking real Population SharedMemory + pebble.ProcessPool (1 vs {w_max} workers)...")
    t_seq = bench_workers(1, X_tr, y_tr, X_va, y_va)
    print(f"  1 worker : {t_seq:.3f}s")
    t_par = bench_workers(w_max, X_tr, y_tr, X_va, y_va)
    print(f"  {w_max} workers: {t_par:.3f}s (Speedup: {t_seq / max(1e-9, t_par):.2f}x)")
