"""Pipeline step 3 - evaluation (SageMaker Processing job or local).

Loads the trained model and the held-out test split, computes the release
metrics, applies the registration gate and writes evaluation.json. The
SageMaker ConditionStep reads `gate.passed` from this file (via JsonGet) to
decide between RegisterModel and FailStep.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate import evaluate_gate, format_report, load_criteria  # noqa: E402


def load_model(model_dir: Path):
    tar = model_dir / "model.tar.gz"
    if tar.exists():  # SageMaker hands the training output over as a tarball
        with tarfile.open(tar) as t:
            t.extractall(model_dir, filter="data") if sys.version_info >= (3, 12) else t.extractall(model_dir)
    return joblib.load(model_dir / "model.joblib")


def measure_latency_ms(model, texts: list[str], n: int = 200) -> float:
    sample = (texts * (n // max(len(texts), 1) + 1))[:n]
    timings = []
    for t in sample:
        start = time.perf_counter()
        model.predict_proba([t])
        timings.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(timings, 95))


def compute_metrics(model, test: pd.DataFrame) -> tuple[dict, dict]:
    y_true, y_pred = test["label"], model.predict(test["text"])
    labels = sorted(model.classes_.tolist())
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_recall = {lbl: float(r) for lbl, r in zip(labels, recalls)}
    metrics = {
        "test_samples": int(len(test)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "min_per_class_recall": float(min(recalls)),
        "fraud_security_recall": per_class_recall.get("fraud_security"),
        "p95_latency_ms": measure_latency_ms(model, test["text"].tolist()),
    }
    details = {
        "labels": labels,
        "per_class_recall": per_class_recall,
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    return metrics, details


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="/opt/ml/processing/model")
    p.add_argument("--test-dir", default="/opt/ml/processing/test")
    p.add_argument("--output-dir", default="/opt/ml/processing/evaluation")
    p.add_argument("--criteria", default=None)
    p.add_argument("--baseline-macro-f1", type=float, default=0.0,
                   help="macro-F1 of the currently approved model (0 = no baseline)")
    args = p.parse_args()

    model = load_model(Path(args.model_dir))
    test = pd.read_csv(Path(args.test_dir) / "test.csv")
    metrics, details = compute_metrics(model, test)
    criteria = load_criteria(args.criteria)
    gate = evaluate_gate(metrics, criteria, baseline=args.baseline_macro_f1 or None)

    report = {
        "metrics": metrics,
        "gate": gate.to_dict(),
        "details": details,
        # Shape understood by the SageMaker Model Registry "model quality" view.
        "multiclass_classification_metrics": {
            "accuracy": {"value": metrics["accuracy"], "standard_deviation": "NaN"},
            "weighted_f1": {"value": metrics["weighted_f1"], "standard_deviation": "NaN"},
            "macro_f1": {"value": metrics["macro_f1"], "standard_deviation": "NaN"},
        },
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(format_report(gate))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
