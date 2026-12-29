"""Registration gate: unit tests + an end-to-end LOCAL FAILURE TEST.

The end-to-end test runs the real pipeline scripts (preprocess -> train ->
evaluate) on the synthetic dataset with a deliberately weak configuration and
asserts that the gate rejects the model and nothing is registered.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from gate import evaluate_gate, load_criteria

ROOT = Path(__file__).resolve().parents[1]
STEPS = ROOT / "ml" / "pipeline"

GOOD = {"test_samples": 450, "accuracy": 0.96, "macro_f1": 0.95, "min_per_class_recall": 0.92,
        "fraud_security_recall": 0.94, "p95_latency_ms": 0.5}


def test_good_metrics_pass():
    result = evaluate_gate(GOOD, load_criteria())
    assert result.passed and result.to_dict()["passed"] == 1


@pytest.mark.parametrize("metric,value", [
    ("macro_f1", 0.70), ("fraud_security_recall", 0.85), ("min_per_class_recall", 0.5),
    ("p95_latency_ms", 120.0), ("test_samples", 50),
])
def test_each_threshold_blocks(metric, value):
    result = evaluate_gate({**GOOD, metric: value}, load_criteria())
    assert not result.passed
    assert metric in result.to_dict()["failed"] or (metric == "test_samples" and "min_test_samples" in result.to_dict()["failed"])


def test_missing_metric_fails_closed():
    metrics = dict(GOOD)
    del metrics["fraud_security_recall"]
    assert not evaluate_gate(metrics, load_criteria()).passed


def test_regression_against_approved_baseline_blocks():
    result = evaluate_gate({**GOOD, "macro_f1": 0.91}, load_criteria(), baseline=0.95)
    assert not result.passed
    assert "no_regression_vs_approved_macro_f1" in result.to_dict()["failed"]


def _run(step, *args):
    subprocess.run([sys.executable, str(STEPS / f"{step}.py"), *args], check=True, capture_output=True)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    work = tmp_path_factory.mktemp("pipeline")
    _run("preprocess", "--input-dir", str(ROOT / "data" / "raw"), "--output-dir", str(work))
    return work


def _train_and_evaluate(work: Path, name: str, *hyper) -> dict:
    _run("train", "--train-dir", str(work / "train"), "--validation-dir", str(work / "validation"),
         "--model-dir", str(work / name), *hyper)
    _run("evaluate", "--model-dir", str(work / name), "--test-dir", str(work / "test"),
         "--output-dir", str(work / f"{name}-eval"))
    return json.loads((work / f"{name}-eval" / "evaluation.json").read_text())


def test_local_pipeline_rejects_weak_model(prepared):
    report = _train_and_evaluate(prepared, "weak", "--max-features", "8", "--c", "0.01")
    assert report["gate"]["passed"] == 0
    assert "macro_f1" in report["gate"]["failed"]


def test_local_pipeline_accepts_good_model(prepared):
    report = _train_and_evaluate(prepared, "good")
    assert report["gate"]["passed"] == 1, report["gate"]


def test_local_pipeline_cli_exit_code_on_gate_failure():
    proc = subprocess.run([sys.executable, str(ROOT / "ml" / "local_pipeline.py"), "--max-features", "8",
                           "--c", "0.01"], capture_output=True, text=True)
    assert proc.returncode == 2
    assert "Model REJECTED" in proc.stdout and "Registered model version" not in proc.stdout
