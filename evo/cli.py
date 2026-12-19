import argparse
import json
import logging
import os
import signal
import sys
import threading
import traceback
from typing import Any, Dict

from evo.fitness import validate_fitness_code
from evo.runner import execute_experiment
from evo.utils import get_default_individual_config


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
    parser.add_argument("--patience", type=int, default=None, help="Max seconds per individual evaluation (default: 300)")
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
        help="Audit and dry-run the fitness formula across 5 edge-case scenarios, then exit",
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
    use_mock_defaults = (args.config is None and args.train_feat is None)
    params: Dict[str, Any] = {
        "train_path": "mock_train_features.csv" if use_mock_defaults else "",
        "train_labels_path": "mock_train_labels.csv" if use_mock_defaults else "",
        "val_path": "mock_valid_features.csv" if use_mock_defaults else "",
        "val_labels_path": "mock_valid_labels.csv" if use_mock_defaults else "",
        "test_path": "",
        "test_labels_path": "",
        "pop_size": 50,
        "generations": 10,
        "seed": 42,
        "alpha": 0.5,
        "penalty_factor": 0.01,
        "patience": 300,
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

    # Apply explicit CLI flag overrides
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


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cancel_event = threading.Event()
    write_lock = threading.Lock()
    raw_stdout = sys.__stdout__

    def emit_jsonl(obj: Dict[str, Any]):
        with write_lock:
            raw_stdout.write(json.dumps(obj) + "\n")
            raw_stdout.flush()

    def _handle_sig(signum, frame):
        cancel_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    if args.watch_stdin:
        def _stdin_watcher():
            try:
                for line in sys.stdin:
                    if line.strip().upper() == "STOP":
                        cancel_event.set()
                        return
                cancel_event.set()
            except Exception:
                cancel_event.set()

        threading.Thread(target=_stdin_watcher, daemon=True).start()

    evo_logger = logging.getLogger("evo")
    evo_logger.handlers.clear()
    evo_logger.propagate = False
    evo_logger.setLevel(logging.INFO)

    if args.jsonl:
        evo_logger.addHandler(_JsonlLogHandler(emit_jsonl))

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

        train_path = params.get("train_path") or params.get("train_feat")
        if not train_path or not os.path.exists(train_path):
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


if __name__ == "__main__":
    raise SystemExit(main())
