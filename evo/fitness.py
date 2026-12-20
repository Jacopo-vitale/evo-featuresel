"""
Production-safe personalized fitness compiler and pre-flight validator.

Evaluates single-line expressions, multi-line formulas, or `def custom_fitness(...)`
blocks via a strict stdlib AST whitelist with zero `exec()` / `eval()`, O(1) bounded
execution (no loops/recursion), exponent/overflow guards, and 5-scenario dry-run checks.
"""

import ast
import math
import operator
import textwrap
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

MAX_CODE_CHARS = 4000
MAX_AST_NODES = 180
MAX_STATEMENTS = 25
MAX_EXPONENT = 100.0


class UnsafeFitnessError(ValueError):
    """Raised when a user fitness specification violates AST security or numeric safety."""


def _safe_pow(base: float, exp: float) -> float:
    b = float(base)
    e = float(exp)
    if abs(e) > MAX_EXPONENT:
        raise UnsafeFitnessError(f"Exponent {e} exceeds safety limit (+/-{MAX_EXPONENT}).")
    if b < 0.0 and not e.is_integer():
        raise UnsafeFitnessError("Negative base raised to fractional power produces complex number.")
    return float(math.pow(b, e))


def _safe_div(a: float, b: float) -> float:
    denom = float(b)
    if denom == 0.0:
        raise ZeroDivisionError("Division by zero in fitness formula (guard denominator with `max(1e-9, ...)`).")
    return float(a) / denom


def _safe_floordiv(a: float, b: float) -> float:
    denom = float(b)
    if denom == 0.0:
        raise ZeroDivisionError("Floor division by zero in fitness formula.")
    return float(float(a) // denom)


def _safe_mod(a: float, b: float) -> float:
    denom = float(b)
    if denom == 0.0:
        raise ZeroDivisionError("Modulo by zero in fitness formula.")
    return float(float(a) % denom)


def _clip(x: float, lo: float, hi: float) -> float:
    return float(min(max(float(x), float(lo)), float(hi)))


_SAFE_BINOPS = {
    ast.Add: lambda a, b: float(a) + float(b),
    ast.Sub: lambda a, b: float(a) - float(b),
    ast.Mult: lambda a, b: float(a) * float(b),
    ast.Div: _safe_div,
    ast.FloorDiv: _safe_floordiv,
    ast.Mod: _safe_mod,
    ast.Pow: _safe_pow,
}
_SAFE_UNARYOPS = {
    ast.UAdd: lambda a: +float(a),
    ast.USub: lambda a: -float(a),
    ast.Not: lambda a: not bool(a),
}
_SAFE_CMPOPS = {
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
def _safe_round(x: float, n: int = 0) -> float:
    xf = float(x)
    if not math.isfinite(xf):
        raise UnsafeFitnessError(f"Cannot round non-finite value ({xf}).")
    return float(round(xf, int(n)))


def _safe_int(x: float) -> float:
    xf = float(x)
    if not math.isfinite(xf):
        raise UnsafeFitnessError(f"Cannot convert non-finite value ({xf}) to int.")
    return float(int(xf))


_SAFE_FUNCS: Dict[str, Callable[..., float]] = {
    "min": lambda *args: float(min(float(a) for a in args)),
    "max": lambda *args: float(max(float(a) for a in args)),
    "abs": lambda x: float(abs(float(x))),
    "round": _safe_round,
    "float": lambda x: float(x),
    "int": _safe_int,
    "sqrt": lambda x: float(math.sqrt(float(x))),
    "log": lambda x: float(math.log(float(x))),
    "log10": lambda x: float(math.log10(float(x))),
    "exp": lambda x: float(math.exp(_clip(float(x), -100.0, 100.0))),
    "clip": _clip,
}

FITNESS_VARIABLES_DOC = (
    "mcc, acc, f1, prec, recall, sensitivity, specificity, balanced_acc, "
    "fpr, fnr, tp, tn, fp, fn, n_selected, n_total, feature_ratio, sparsity, penalty_factor"
)

FITNESS_PRESETS: Dict[str, str] = {
    "Built-in Default (MCC - Linear Sparsity Penalty)": "",
    "Balanced Accuracy - Linear Sparsity": "balanced_acc - penalty_factor * feature_ratio",
    "Medical Sensitivity/Specificity G-Mean": "sqrt(max(0.0, recall * specificity)) - penalty_factor * feature_ratio",
    "F2-Score (Recall-Weighted) - Sparsity": (
        "beta2 = 4.0\n"
        "f2 = (1.0 + beta2) * prec * recall / max(1e-9, beta2 * prec + recall)\n"
        "f2 - penalty_factor * feature_ratio"
    ),
    "Quadratic Aggressive Feature Penalty": "mcc - penalty_factor * (feature_ratio ** 2) - 0.005 * feature_ratio",
}

_ALLOWED_EXPR_NODES = (
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Subscript,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.IfExp,
    ast.Compare,
    ast.Call,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.Eq,
    ast.NotEq,
)


def build_metrics_context(
    mcc: float,
    acc: float,
    f1: float,
    prec: float,
    recall: float,
    cm: Optional[list],
    n_features: int,
    n_selected: int,
    penalty_factor: float,
    n_classes: int = 2,
) -> Dict[str, Any]:
    """Builds standardized numeric context dictionary for fitness evaluation."""
    n_tot = float(max(1, int(n_features)))
    n_sel = float(max(0, int(n_selected)))
    feat_ratio = n_sel / n_tot

    tp = tn = fp = fn = 0.0
    specificity = 0.0
    fpr = 0.0
    fnr = max(0.0, 1.0 - float(recall))

    if cm and n_classes <= 2 and len(cm) == 2 and len(cm[0]) == 2:
        tn = float(cm[0][0])
        fp = float(cm[0][1])
        fn = float(cm[1][0])
        tp = float(cm[1][1])
        specificity = tn / (tn + fp) if (tn + fp) > 0.0 else 0.0
        fpr = fp / (tn + fp) if (tn + fp) > 0.0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0.0 else 0.0
        balanced_acc = 0.5 * (float(recall) + specificity)
    elif cm and n_classes > 2:
        cm_arr = np.asarray(cm, dtype=np.float64)
        total = float(cm_arr.sum())
        specs = []
        for k in range(cm_arr.shape[0]):
            tp_k = cm_arr[k, k]
            fn_k = cm_arr[k, :].sum() - tp_k
            fp_k = cm_arr[:, k].sum() - tp_k
            tn_k = total - tp_k - fn_k - fp_k
            specs.append(tn_k / (tn_k + fp_k) if (tn_k + fp_k) > 0.0 else 0.0)
        specificity = float(np.mean(specs)) if specs else 0.0
        fpr = max(0.0, 1.0 - specificity)
        # In multiclass classification, macro-averaged recall equals balanced accuracy
        balanced_acc = float(recall)
    else:
        balanced_acc = float(acc)

    metrics = {
        "mcc": float(mcc),
        "acc": float(acc),
        "f1": float(f1),
        "prec": float(prec),
        "recall": float(recall),
        "sensitivity": float(recall),
        "specificity": float(specificity),
        "balanced_acc": float(balanced_acc),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "cm": cm,
        "n_total": n_tot,
        "n_selected": n_sel,
        "feature_ratio": feat_ratio,
        "sparsity": 1.0 - feat_ratio,
        "penalty_factor": float(penalty_factor),
    }
    return metrics


def _validate_expr_ast(node: ast.AST) -> None:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute):
            raise UnsafeFitnessError(f"Attribute access ('.{sub.attr}') is forbidden in fitness formulas.")
        if not isinstance(sub, _ALLOWED_EXPR_NODES):
            raise UnsafeFitnessError(f"Forbidden Python construct '{type(sub).__name__}' in fitness formula.")
        if isinstance(sub, ast.Name) and sub.id.startswith("_"):
            raise UnsafeFitnessError(f"Private/dunder identifier '{sub.id}' is forbidden.")
        if isinstance(sub, ast.Call):
            if not isinstance(sub.func, ast.Name) or sub.func.id not in _SAFE_FUNCS:
                fname = sub.func.id if isinstance(sub.func, ast.Name) else type(sub.func).__name__
                raise UnsafeFitnessError(
                    f"Function '{fname}()' is not allowed. Allowed functions: {', '.join(sorted(_SAFE_FUNCS))}."
                )
            if sub.keywords:
                raise UnsafeFitnessError("Keyword arguments are not allowed in fitness function calls.")
        if isinstance(sub, ast.Compare) and len(sub.ops) != 1:
            raise UnsafeFitnessError("Chained comparisons are not supported; combine with 'and' / 'or'.")


def _validate_stmt_block(stmts: List[ast.stmt], allow_return: bool) -> None:
    if not stmts:
        raise UnsafeFitnessError("Fitness formula cannot be empty.")
    if len(stmts) > MAX_STATEMENTS:
        raise UnsafeFitnessError(f"Fitness formula exceeds {MAX_STATEMENTS} statements.")

    for idx, stmt in enumerate(stmts):
        # Allow leading string literal docstring
        if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                raise UnsafeFitnessError("Only single variable assignments (`x = ...`) are allowed.")
            target_name = stmt.targets[0].id
            if target_name.startswith("_") or target_name in _SAFE_FUNCS or target_name == "metrics":
                raise UnsafeFitnessError(f"Cannot assign to reserved identifier '{target_name}'.")
            _validate_expr_ast(stmt.value)
        elif isinstance(stmt, ast.Return):
            if not allow_return and idx != len(stmts) - 1:
                raise UnsafeFitnessError("`return` may only appear at the end of a formula or inside `def custom_fitness`.")
            if stmt.value is None:
                raise UnsafeFitnessError("`return` must return a numeric expression.")
            _validate_expr_ast(stmt.value)
        elif isinstance(stmt, ast.Expr):
            if idx != len(stmts) - 1:
                raise UnsafeFitnessError("Standalone expression is only valid on the final line as the fitness output.")
            _validate_expr_ast(stmt.value)
        elif isinstance(stmt, ast.If):
            _validate_expr_ast(stmt.test)
            _validate_stmt_block(stmt.body, allow_return=True)
            if stmt.orelse:
                _validate_stmt_block(stmt.orelse, allow_return=True)
        else:
            raise UnsafeFitnessError(f"Forbidden statement '{type(stmt).__name__}' (no imports, loops, or classes allowed).")


def _eval_expr(node: ast.AST, env: Dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return bool(node.value)
        if isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node.value, str):
            return node.value
        raise UnsafeFitnessError(f"Unsupported constant type '{type(node.value).__name__}'.")
    if isinstance(node, ast.Name):
        if node.id in env:
            val = env[node.id]
            if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
                return float(val)
            if isinstance(val, (bool, dict)):
                return val
            raise UnsafeFitnessError(f"Variable '{node.id}' cannot be used directly in arithmetic.")
        raise UnsafeFitnessError(f"Unknown variable '{node.id}'. Available: {FITNESS_VARIABLES_DOC}.")
    if isinstance(node, ast.Subscript):
        target = _eval_expr(node.value, env)
        key = _eval_expr(node.slice, env)
        if isinstance(target, dict) and key in target and isinstance(target[key], (int, float, np.number)):
            return float(target[key])
        raise UnsafeFitnessError(f"Invalid metrics key '{key}'.")
    if isinstance(node, ast.BinOp):
        return _SAFE_BINOPS[type(node.op)](_eval_expr(node.left, env), _eval_expr(node.right, env))
    if isinstance(node, ast.UnaryOp):
        return _SAFE_UNARYOPS[type(node.op)](_eval_expr(node.operand, env))
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(bool(_eval_expr(v, env)) for v in node.values)
        return any(bool(_eval_expr(v, env)) for v in node.values)
    if isinstance(node, ast.Compare):
        left = _eval_expr(node.left, env)
        right = _eval_expr(node.comparators[0], env)
        return _SAFE_CMPOPS[type(node.ops[0])](left, right)
    if isinstance(node, ast.IfExp):
        return _eval_expr(node.body, env) if bool(_eval_expr(node.test, env)) else _eval_expr(node.orelse, env)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS[node.func.id]
        args = [_eval_expr(a, env) for a in node.args]
        return fn(*args)
    raise UnsafeFitnessError(f"Unsupported AST expression '{type(node).__name__}'.")


def _exec_stmts(stmts: List[ast.stmt], env: Dict[str, Any]) -> Tuple[bool, Optional[float]]:
    last_val: Optional[float] = None
    for idx, stmt in enumerate(stmts):
        if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            env[stmt.targets[0].id] = _eval_expr(stmt.value, env)
        elif isinstance(stmt, ast.Return):
            return True, float(_eval_expr(stmt.value, env))
        elif isinstance(stmt, ast.Expr):
            last_val = float(_eval_expr(stmt.value, env))
        elif isinstance(stmt, ast.If):
            branch = stmt.body if bool(_eval_expr(stmt.test, env)) else stmt.orelse
            if branch:
                returned, val = _exec_stmts(branch, env)
                if returned:
                    return True, val
                if val is not None:
                    last_val = val
    return False, last_val


def compile_safe_fitness(code: str) -> Callable[..., float]:
    """
    Parses, AST-audits, and compiles a personalized fitness formula into a pure-Python
    callable `custom_fitness(y_true, y_pred, n_total, n_selected, metrics) -> float`
    with ZERO `exec()` or `eval()`.
    """
    if not isinstance(code, str) or not code.strip():
        raise UnsafeFitnessError("Fitness code string is empty.")
    if len(code) > MAX_CODE_CHARS:
        raise UnsafeFitnessError(f"Fitness code exceeds {MAX_CODE_CHARS} characters.")

    try:
        tree = ast.parse(textwrap.dedent(code).strip(), mode="exec")
    except SyntaxError as e:
        raise UnsafeFitnessError(f"Syntax error in fitness formula (line {e.lineno}): {e.msg}") from e

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise UnsafeFitnessError(f"Fitness formula too complex ({node_count} AST nodes > {MAX_AST_NODES} limit).")

    param_aliases: List[str] = []
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef):
        fdef = tree.body[0]
        if fdef.name != "custom_fitness":
            raise UnsafeFitnessError("Function definition must be named `custom_fitness`.")
        if fdef.decorator_list:
            raise UnsafeFitnessError("Decorators are not allowed on `custom_fitness`.")
        if fdef.args.vararg or fdef.args.kwarg or fdef.args.kwonlyargs:
            raise UnsafeFitnessError("`*args`, `**kwargs`, and keyword-only parameters are not allowed in `custom_fitness`.")
        param_aliases = [arg.arg for arg in fdef.args.args]
        for pname in param_aliases:
            if pname.startswith("_") or pname in _SAFE_FUNCS:
                raise UnsafeFitnessError(f"Invalid parameter name '{pname}' in `custom_fitness`.")
        body_stmts = fdef.body
        _validate_stmt_block(body_stmts, allow_return=True)
    else:
        body_stmts = tree.body
        _validate_stmt_block(body_stmts, allow_return=False)

    def custom_fitness(y_true, y_pred, n_total, n_selected, metrics: Dict[str, Any]) -> float:
        env: Dict[str, Any] = dict(metrics)
        env["metrics"] = metrics
        env["n_total"] = float(n_total)
        env["n_selected"] = float(n_selected)
        env.setdefault("feature_ratio", float(n_selected) / max(1.0, float(n_total)))
        env.setdefault("sparsity", 1.0 - env["feature_ratio"])
        env.setdefault("sensitivity", float(metrics.get("recall", 0.0)))
        env.setdefault("penalty_factor", float(metrics.get("penalty_factor", 0.01)))

        # Bind positional parameter names if user wrote `def custom_fitness(yt, yp, n_tot, n_sel, m):`
        pos_values = (y_true, y_pred, float(n_total), float(n_selected), metrics)
        for idx, pname in enumerate(param_aliases[: len(pos_values)]):
            env[pname] = pos_values[idx]

        _, result = _exec_stmts(body_stmts, env)
        if result is None:
            raise UnsafeFitnessError("Fitness formula did not produce or return a numeric score.")
        val = float(result)
        if not math.isfinite(val):
            raise UnsafeFitnessError(f"Fitness formula produced non-finite value ({val}).")
        return val

    custom_fitness.__name__ = "custom_fitness"
    return custom_fitness


def validate_fitness_code(code: Optional[str], penalty_factor: float = 0.01) -> Dict[str, Any]:
    """
    Compiles and stress-tests a personalized fitness formula against 5 synthetic
    edge-case scenarios (normal, perfect, all-zero predictions, all-positive predictions,
    and 1-feature / full-feature extremes) BEFORE launching workers.
    """
    if not code or not code.strip():
        return {"valid": True, "mode": "builtin", "preview_scores": {}}

    fn = compile_safe_fitness(code)
    scenarios = {
        "balanced_normal": build_metrics_context(0.72, 0.86, 0.85, 0.84, 0.87, [[42, 8], [7, 43]], 100, 12, penalty_factor, 2),
        "perfect_score": build_metrics_context(1.0, 1.0, 1.0, 1.0, 1.0, [[50, 0], [0, 50]], 100, 5, penalty_factor, 2),
        "zero_positive_preds": build_metrics_context(0.0, 0.50, 0.0, 0.0, 0.0, [[50, 0], [50, 0]], 100, 1, penalty_factor, 2),
        "all_positive_preds": build_metrics_context(0.0, 0.50, 0.6667, 0.50, 1.0, [[0, 50], [0, 50]], 100, 100, penalty_factor, 2),
        "negative_mcc": build_metrics_context(-0.35, 0.32, 0.30, 0.31, 0.29, [[18, 32], [36, 14]], 100, 25, penalty_factor, 2),
        "multiclass_3way": build_metrics_context(0.65, 0.78, 0.77, 0.78, 0.77, [[25, 3, 2], [4, 22, 4], [2, 3, 25]], 50, 10, penalty_factor, 3),
    }

    preview_scores: Dict[str, float] = {}
    dummy_arr = np.zeros(10, dtype=np.int64)
    for name, m_ctx in scenarios.items():
        try:
            score = fn(dummy_arr, dummy_arr, int(m_ctx["n_total"]), int(m_ctx["n_selected"]), m_ctx)
        except ZeroDivisionError as e:
            raise UnsafeFitnessError(f"Edge-case '{name}' triggered division by zero: {e}") from e
        except Exception as e:
            raise UnsafeFitnessError(f"Edge-case '{name}' failed: {e}") from e
        preview_scores[name] = round(float(score), 6)

    return {"valid": True, "mode": "ast_sandbox", "preview_scores": preview_scores}
