import json
import subprocess
import sys

import numpy as np
import pytest

from evo.fitness import (
    FITNESS_PRESETS,
    UnsafeFitnessError,
    build_metrics_context,
    compile_safe_fitness,
    validate_fitness_code,
)


def test_all_builtin_presets_pass_5_scenario_audit():
    for name, code in FITNESS_PRESETS.items():
        report = validate_fitness_code(code, penalty_factor=0.02)
        assert report["valid"] is True, f"Preset '{name}' failed safety validation"
        if code:
            assert len(report["preview_scores"]) == 6


def test_multiline_formula_and_if_branching():
    code = """
    "Medical imbalanced formula with hard recall floor"
    gmean = sqrt(max(0.0, sensitivity * specificity))
    if sensitivity < 0.5:
        return -0.5 + sensitivity
    gmean - penalty_factor * feature_ratio
    """
    report = validate_fitness_code(code, penalty_factor=0.05)
    assert report["valid"] is True
    assert report["preview_scores"]["zero_positive_preds"] == pytest.approx(-0.5)
    assert report["preview_scores"]["perfect_score"] == pytest.approx(1.0 - 0.05 * 0.05)


def test_def_custom_fitness_runs_without_exec():
    code = """
def custom_fitness(yt, yp, n_tot, n_sel, m):
    ratio = n_sel / max(1.0, n_tot)
    return 0.6 * m['mcc'] + 0.4 * m['balanced_acc'] - 0.02 * ratio
"""
    fn = compile_safe_fitness(code)
    ctx = build_metrics_context(0.8, 0.9, 0.88, 0.87, 0.90, [[40, 10], [5, 45]], 50, 5, 0.02, 2)
    dummy = np.zeros(4, dtype=np.int64)
    val = fn(dummy, dummy, 50, 5, ctx)
    expected_spec = 40.0 / 50.0
    expected_bacc = 0.5 * (0.90 + expected_spec)
    assert val == pytest.approx(0.6 * 0.8 + 0.4 * expected_bacc - 0.02 * 0.1)


@pytest.mark.parametrize(
    "payload",
    [
        "import os\nos.system('echo pwned')",
        "__import__('os').system('echo pwned')",
        "metrics.__class__.__bases__[0].__subclasses__()",
        "open('/etc/passwd').read()",
        "eval('1+1')",
        "exec('x=1')",
        "while True:\n    x = 1\nx",
        "for i in range(10):\n    x = i\nx",
        "sum([x for x in range(100000)])",
        "9 ** 9 ** 9",
        "2 ** 500",
        "_secret = 1\n_secret",
        "metrics = 1\nmetrics",
    ],
)
def test_hostile_payloads_blocked_by_ast_sandbox(payload):
    with pytest.raises(UnsafeFitnessError):
        validate_fitness_code(payload)


def test_preflight_catches_unguarded_zero_division_and_domain_errors():
    # tp / (tp + fp) divides by zero in 'zero_positive_preds' scenario
    with pytest.raises(UnsafeFitnessError, match="zero_positive_preds"):
        validate_fitness_code("tp / (tp + fp)")

    # log(-1) fails domain check
    with pytest.raises(UnsafeFitnessError):
        validate_fitness_code("log(mcc - 5.0)")


def test_cli_validate_fitness_flag():
    ok_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evo.cli",
            "--fitness",
            "balanced_acc - penalty_factor * feature_ratio",
            "--validate-fitness",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert ok_proc.returncode == 0
    parsed = json.loads(ok_proc.stdout)
    assert parsed["valid"] is True
    assert parsed["mode"] == "ast_sandbox"

    bad_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evo.cli",
            "--fitness",
            "__import__('os').system('whoami')",
            "--validate-fitness",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert bad_proc.returncode == 1
