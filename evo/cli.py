import argparse
import json
import logging
import os
import signal
import sys
import tempfile
import threading
import traceback
from typing import Any, Dict

from evo.fitness import validate_fitness_code
from evo.population import _cleanup_all_pools
from evo.runner import execute_experiment
from evo.utils import create_demo_csv, get_default_individual_config


class _JsonlLogHandler(logging.Handler):
    def __init__(self, emit_fn):
        super().__init__(level=logging.INFO)
        self._emit = emit_fn
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record):
        try:
            self._emit({"event": "log", "message": self.format(record)})
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evo-featuresel",
        description="High-performance Evolutionary Algorithm for joint feature and model selection",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to .evoconf JSON configuration file")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a self-contained demo classification dataset without needing local CSV files",
    )

    # Dataset arguments
    parser.add_argument("--train_feat", type=str, default=None, help="Path to train features CSV")
    parser.add_argument("--train_labels", type=str, default=None, help="Path to train labels CSV")
    parser.add_argument("--val_feat", type=str, default=None, help="Path to validation features CSV")
    parser.add_argument("--val_labels", type=str, default=None, help="Path to validation labels CSV")
    parser.add_argument("--test_feat", type=str, default=None, help="Path to test features CSV")
    parser.add_argument("--test_labels", type=str, default=None, help="Path to test labels CSV")

    # Algorithm arguments
    parser.add_argument("--pop_size", type=int, default=None, help="Population size (default: 50)")
    parser.add_argument("--generations", type=int, default=None, help="Number of generations (default: 10)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: 42)")
    parser.add_argument("--alpha", type=float, default=None, help="Initial mutation scale alpha (default: 0.5)")
    parser.add_argument("--penalty", type=float, default=None, help="Feature selection penalty factor (default: 0.01)")
    parser.add_argument("--patience", type=int, default=None, help="Max seconds per individual evaluation (default: 120)")
    parser.add_argument("--workers", type=int, default=None, help="Max parallel worker processes (default: auto)")
    parser.add_argument(
        "--early-stopping-folds",
        dest="early_stopping_folds",
        action="store_true",
        default=None,
        help="Enable inner-fold cutoff racing to prune dominated candidates after Fold 0 (default: enabled)",
    )
    parser.add_argument(
        "--no-early-stopping-folds",
        dest="early_stopping_folds",
        action="store_false",
        help="Disable inner-fold cutoff racing and evaluate every inner fold exhaustively",
    )
    parser.add_argument("--cv_folds", type=int, default=None, help="Outer Nested Stratified K-Fold CV splits (default: 1)")
    parser.add_argument("--robustness_runs", type=int, default=None, help="Multi-seed stability runs (default: 1)")

    # Preprocessing arguments (fitted on train split, applied to val/test splits)
    parser.add_argument("--impute", dest="impute", action="store_true", default=None, help="Impute missing values (fit on Train)")
    parser.add_argument("--no-impute", dest="impute", action="store_false", help="Disable missing-value imputation")
    parser.add_argument("--pca", action="store_true", default=None, help="Apply PCA (95%% variance) inside folds")
    parser.add_argument("--lda", action="store_true", default=None, help="Apply LDA inside folds")
    parser.add_argument("--scaler", type=str, default=None, choices=["None", "Standard", "MinMax"], help="Scaler type (None, Standard, MinMax)")

    # Advanced model/fitness arguments
    parser.add_argument("--individual_config", type=str, default=None, help="Path to .evoind model config JSON")
    parser.add_argument("--fitness", type=str, default=None, help="Safe fitness formula or path to .evofitness file")
    parser.add_argument(
        "--validate-fitness",
        action="store_true",
        help="Audit and dry-run the fitness formula across 6 edge-case scenarios, then exit",
    )
    parser.add_argument(
        "--allow-unsafe-code",
        action="store_true",
        default=None,
        help="Allow non-default estimator module import paths outside sklearn/xgboost/lightgbm/catboost",
    )

    # Output & IPC telemetry arguments
    parser.add_argument("--exp_folder", type=str, default=None, help="Base experiment folder (default: experiment)")
    parser.add_argument("--prefix", type=str, default=None, help="Project folder prefix (default: cli_run_)")
    parser.add_argument("--no_timestamp", action="store_true", help="Disable timestamp suffix on output folder")
    parser.add_argument("--jsonl", action="store_true", help="Stream structured JSONL telemetry events on stdout")
    parser.add_argument("--watch-stdin", action="store_true", help="Cancel immediately on 'STOP' line or stdin EOF")
    return parser


def resolve_params(args: argparse.Namespace) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "train_path": "",
        "train_labels_path": "",
        "val_path": "",
        "val_labels_path": "",
        "test_path": "",
        "test_labels_path": "",
        "pop_size": 50,
        "generations": 10,
        "seed": 42,
        "alpha": 0.5,
        "penalty_factor": 0.01,
        "patience": 120,
        "workers": None,
        "early_stopping_folds": True,
        "cv_folds": 1,
        "robustness_runs": 1,
        "impute": True,
        "pca": False,
        "lda": False,
        "scaler_type": "Standard",
        "experiment_folder": "experiment",
        "project_prefix": "cli_run_",
        "use_timestamp": True,
        "description": "CLI Evolutionary Feature Selection",
        "individual_config": get_default_individual_config(),
        "fitness_code": "",
        "allow_unsafe_code": False,
    }

    if args.config:
        if not os.path.exists(args.config):
            raise FileNotFoundError(f"Config file not found: {args.config}")
        with open(args.config, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        params.update(loaded)

    overrides = {
        "train_path": args.train_feat,
        "train_labels_path": args.train_labels,
        "val_path": args.val_feat,
        "val_labels_path": args.val_labels,
        "test_path": args.test_feat,
        "test_labels_path": args.test_labels,
        "pop_size": args.pop_size,
        "generations": args.generations,
        "seed": args.seed,
        "alpha": args.alpha,
        "penalty_factor": args.penalty,
        "patience": args.patience,
        "workers": args.workers,
        "early_stopping_folds": args.early_stopping_folds,
        "cv_folds": args.cv_folds,
        "robustness_runs": args.robustness_runs,
        "impute": args.impute,
        "pca": args.pca,
        "lda": args.lda,
        "scaler_type": args.scaler,
        "experiment_folder": args.exp_folder,
        "project_prefix": args.prefix,
        "allow_unsafe_code": args.allow_unsafe_code,
    }
    for key, val in overrides.items():
        if val is not None:
            params[key] = val

    if args.no_timestamp:
        params["use_timestamp"] = False

    if args.individual_config:
        with open(args.individual_config, "r", encoding="utf-8") as f:
            params["individual_config"] = json.load(f)

    if args.fitness:
        if os.path.exists(args.fitness):
            with open(args.fitness, "r", encoding="utf-8") as f:
                params["fitness_code"] = f.read()
        else:
            params["fitness_code"] = args.fitness

    return params


def _open_jsonl_stream(isolate_fd1: bool = True):
    """Returns a dedicated text stream for JSONL telemetry and optionally routes C-level FD 1 to stderr."""
    base_stream = sys.__stdout__ or sys.stdout
    if not isolate_fd1 or base_stream is None:
        return base_stream
    try:
        fd1 = base_stream.fileno()
        fd2 = (sys.__stderr__ or sys.stderr).fileno()
        dup_fd = os.dup(fd1)
        os.dup2(fd2, fd1)
        return os.fdopen(dup_fd, "w", encoding="utf-8", buffering=1)
    except Exception:
        return base_stream


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cancel_event = threading.Event()
    write_lock = threading.Lock()
    jsonl_stream = _open_jsonl_stream(isolate_fd1=bool(args.jsonl)) if args.jsonl else (sys.__stdout__ or sys.stdout)

    def emit_jsonl(obj: Dict[str, Any]):
        if jsonl_stream is None:
            return
        with write_lock:
            jsonl_stream.write(json.dumps(obj) + "\n")
            jsonl_stream.flush()

    def _trigger_cancel():
        cancel_event.set()
        _cleanup_all_pools()

    def _handle_sig(signum, frame):
        _trigger_cancel()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    if args.watch_stdin:
        def _stdin_watcher():
            try:
                for line in sys.stdin:
                    if line.strip().upper() == "STOP":
                        _trigger_cancel()
                        return
                _trigger_cancel()
            except Exception:
                _trigger_cancel()

        threading.Thread(target=_stdin_watcher, daemon=True).start()

    evo_logger = logging.getLogger("evo")
    evo_logger.handlers.clear()
    evo_logger.propagate = False
    evo_logger.setLevel(logging.INFO)

    if args.jsonl:
        evo_logger.addHandler(_JsonlLogHandler(emit_jsonl))
    else:
        ch = logging.StreamHandler(stream=sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter("%(message)s"))
        evo_logger.addHandler(ch)

    demo_tmpdir = None
    try:
        params = resolve_params(args)
        if args.validate_fitness:
            report = validate_fitness_code(
                params.get("fitness_code"),
                penalty_factor=float(params.get("penalty_factor", 0.01)),
            )
            if args.jsonl:
                emit_jsonl({"event": "fitness_validated", "report": report})
            else:
                sys.stdout.write(json.dumps(report, indent=2) + "\n")
            return 0

        if args.demo and not (params.get("train_path") or params.get("train_feat")):
            demo_tmpdir = tempfile.TemporaryDirectory(prefix="evo_demo_")
            demo_csv = os.path.join(demo_tmpdir.name, "demo_dataset.csv")
            create_demo_csv(demo_csv, seed=int(params.get("seed", 42)))
            params["train_path"] = demo_csv
            params["description"] = "Demo Synthetic Classification Dataset (20 features, 6 informative)"
            evo_logger.info(f"Generated demo dataset at {demo_csv}")

        train_path = params.get("train_path") or params.get("train_feat")
        if not train_path:
            raise ValueError("No training dataset specified. Pass --train_feat <path.csv>, --config <file.evoconf>, or --demo.")
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Train features file not found: {train_path}")

        def _on_gen(gen: int, best_f: float, avg_f: float, stats: Dict[str, Any]):
            if args.jsonl:
                emit_jsonl({"event": "generation", "gen": gen, "best_f": best_f, "avg_f": avg_f, "stats": stats})

        results = execute_experiment(
            params,
            on_generation=_on_gen if args.jsonl else None,
            cancel_event=cancel_event,
            enable_console_log=not args.jsonl,
        )

        if cancel_event.is_set() or results is None:
            if args.jsonl:
                emit_jsonl({"event": "cancelled"})
            return 130

        if args.jsonl:
            emit_jsonl({"event": "finished", "results": results})
        return 0

    except Exception as e:
        tb = traceback.format_exc()
        if args.jsonl:
            emit_jsonl({"event": "error", "message": str(e), "traceback": tb})
        else:
            sys.stderr.write(f"ERROR: {e}\n{tb}")
        return 1
    finally:
        if demo_tmpdir is not None:
            demo_tmpdir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
