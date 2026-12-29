"""Evaluation-based registration gate.

Single source of truth for the release criteria. It is used by:
  * evaluate.py inside the SageMaker pipeline (writes gate.passed into evaluation.json,
    which the pipeline's ConditionStep reads before RegisterModel),
  * ml/local_pipeline.py and the unit tests (local failure test).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_CRITERIA_PATH = Path(os.path.dirname(os.path.abspath(__file__))) / "evaluation_criteria.json"


@dataclass
class Check:
    name: str
    actual: float | None
    threshold: float
    comparator: str  # ">=" or "<="
    passed: bool


@dataclass
class GateResult:
    passed: bool
    criteria_version: str
    checks: list[Check] = field(default_factory=list)

    @property
    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {
            "passed": 1 if self.passed else 0,  # int so SageMaker ConditionEquals can compare it
            "criteria_version": self.criteria_version,
            "checks": [asdict(c) for c in self.checks],
            "failed": [c.name for c in self.failed_checks],
        }


def load_criteria(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or DEFAULT_CRITERIA_PATH).read_text())


def _check(name: str, actual: float | None, threshold: float, comparator: str) -> Check:
    if actual is None:
        return Check(name, None, threshold, comparator, False)
    ok = actual >= threshold if comparator == ">=" else actual <= threshold
    return Check(name, round(float(actual), 4), threshold, comparator, bool(ok))


def evaluate_gate(metrics: dict, criteria: dict, baseline: float | None = None) -> GateResult:
    """Return a GateResult. Missing metrics fail closed."""
    checks: list[Check] = []
    checks.append(_check("min_test_samples", metrics.get("test_samples"), criteria["min_test_samples"], ">="))
    for name, rule in criteria["thresholds"].items():
        if "min" in rule:
            checks.append(_check(name, metrics.get(name), rule["min"], ">="))
        if "max" in rule:
            checks.append(_check(name, metrics.get(name), rule["max"], "<="))
    if baseline is not None and baseline > 0:
        metric = criteria.get("regression_metric", "macro_f1")
        floor = round(baseline - criteria.get("max_regression_vs_baseline", 0.0), 4)
        checks.append(_check(f"no_regression_vs_approved_{metric}", metrics.get(metric), floor, ">="))
    return GateResult(all(c.passed for c in checks), criteria.get("version", "unknown"), checks)


def format_report(result: GateResult) -> str:
    lines = [f"Evaluation gate (criteria v{result.criteria_version}): {'PASSED' if result.passed else 'FAILED'}"]
    for c in result.checks:
        mark = "PASS" if c.passed else "FAIL"
        lines.append(f"  [{mark}] {c.name:<38} actual={c.actual!s:<8} required {c.comparator} {c.threshold}")
    return "\n".join(lines)
