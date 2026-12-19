import json
import logging
import os
import subprocess
import sys
import tempfile
import traceback
from typing import Any, Dict

from PySide6.QtCore import QThread, Signal

from evo.population import Population
from evo.runner import Runner, compute_population_stats
from evo.utils import Setup, get_default_individual_config

logger = logging.getLogger("evo.gui.worker")


def get_population_stats(population, bits) -> Dict[str, Any]:
    return compute_population_stats(population, bits)


def run_single_fold(args) -> Dict[str, Any]:
    """Runs a single fold using the unified Runner engine."""
    fold_k, X_train, y_train, X_val, y_val, params = args
    save_artifacts = bool(params.get("save_artifacts", False))

    setup = Setup(
        POP_SIZE=int(params.get("pop_size", 50)),
        PENALTY_FACTOR=float(params.get("penalty_factor", 0.01)),
        PATIENCE=int(params.get("patience", 300)),
        RANDOM_SEED=int(params.get("seed", 42)) + int(fold_k),
        ALLOW_UNSAFE_CODE=bool(params.get("allow_unsafe_code", False)),
        DESCRIPTION=params.get("description", "Evolutionary Feature Selection Experiment"),
        INDIVIDUAL_CONFIG=params.get("individual_config") or get_default_individual_config(),
        FITNESS_CODE=params.get("fitness_code") or None,
        METADATA=dict(params),
        project_prefix=f"{params.get('project_prefix', 'gui_exp_')}fold_{fold_k + 1}_",
        experiment_folder=params.get("experiment_folder", "experiment"),
        use_timestamp=bool(params.get("use_timestamp", True)),
    )
    setup.BITS = {"features": X_train.shape[1]}
    setup.calculate_filament_len()
    setup.DATA = (X_train, X_val)
    setup.LABELS = (y_train, y_val)

    pop = Population(setup=setup)
    runner = Runner(setup=setup, population=pop, write_log_file=save_artifacts)
    runner.run(
        generations=int(params.get("generations", 10)),
        alpha=float(params.get("alpha", 0.5)),
        save_artifacts=save_artifacts,
    )
    best = pop.best_individual
    stats = compute_population_stats(pop.population, setup.BITS)
    return {
        "fold": fold_k,
        "fitness": best.fitness,
        "mcc": best.mcc,
        "acc": best.acc,
        "f1": best.f1,
        "prec": best.prec,
        "recall": best.recall,
        "model_type": best.model_name,
        "features_count": int(best.radiomics.sum()) if best.radiomics is not None else 0,
        "radiomics": best.radiomics,
        "stats": stats,
    }


def _kill_process_tree(proc: subprocess.Popen):
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class EvolutionWorker(QThread):
    """Thin supervisor driving `python -m evo.cli --config ... --jsonl` as an isolated subprocess."""

    generation_completed = Signal(int, float, float, dict)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, params: Dict[str, Any]):
        super().__init__()
        self.params = params
        self.is_running = True
        self._proc: subprocess.Popen | None = None

    def stop(self):
        self.is_running = False
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write("STOP\n")
                    proc.stdin.flush()
                proc.wait(timeout=0.8)
            except Exception:
                _kill_process_tree(proc)

    def run(self):
        cfg_file = None
        try:
            fd, cfg_file = tempfile.mkstemp(prefix="evo_gui_", suffix=".evoconf")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.params, f, indent=2)

            creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "evo.cli", "--config", cfg_file, "--jsonl", "--watch-stdin"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                creationflags=creationflags,
            )

            assert self._proc.stdout is not None
            for raw_line in self._proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    logger.info(line)
                    continue

                etype = evt.get("event")
                if etype == "log":
                    logger.info(evt.get("message", ""))
                elif etype == "generation":
                    self.generation_completed.emit(
                        int(evt["gen"]),
                        float(evt["best_f"]),
                        float(evt["avg_f"]),
                        dict(evt.get("stats", {})),
                    )
                elif etype == "finished":
                    self.finished.emit(dict(evt["results"]))
                elif etype == "cancelled":
                    logger.info("Evolution stopped by user.")
                elif etype == "error":
                    logger.error(evt.get("traceback") or evt.get("message", "CLI error"))
                    self.error.emit(evt.get("message", "Unknown CLI error"))

            rc = self._proc.wait(timeout=2)
            if rc not in (0, 130) and self.is_running:
                stderr_txt = self._proc.stderr.read().strip() if self._proc.stderr else ""
                if stderr_txt:
                    logger.error(stderr_txt)
                    self.error.emit(stderr_txt.splitlines()[-1])

        except Exception as e:
            logger.error(f"FATAL: {traceback.format_exc()}")
            if self.is_running:
                self.error.emit(str(e))
        finally:
            if self._proc is not None and self._proc.poll() is None:
                _kill_process_tree(self._proc)
            if cfg_file and os.path.exists(cfg_file):
                try:
                    os.remove(cfg_file)
                except OSError:
                    pass
