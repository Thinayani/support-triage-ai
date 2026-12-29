"""Run the SAME pipeline steps locally, with a file-based stand-in for the model registry.

This mirrors the SageMaker pipeline topology exactly:

    Preprocess -> Train -> Evaluate -> [Gate] --pass--> Register (PendingManualApproval)
                                              \\--fail--> Fail (nothing registered, exit code 2)

It exists so the evaluation gate can be exercised - including a model that
deliberately FAILS the criteria - without cloud cost. The scripts invoked are
the very files that run inside SageMaker containers (ml/pipeline/*.py).

Examples:
    python ml/local_pipeline.py                           # good model -> registered
    python ml/local_pipeline.py --max-features 8 --c 0.01 # weak model -> rejected by gate
    python ml/local_pipeline.py --approve 1               # manual approval of version 1
    python ml/local_pipeline.py --list
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ROOT / "ml" / "pipeline"
REGISTRY = ROOT / "artifacts" / "registry"
INDEX = REGISTRY / "index.json"

sys.path.insert(0, str(STEPS))
from gate import evaluate_gate, format_report, load_criteria  # noqa: E402


def run(step: str, args: list[str]) -> None:
    print(f"\n=== Step: {step} ===", flush=True)
    subprocess.run([sys.executable, str(STEPS / f"{step}.py"), *args], check=True)


def load_index() -> dict:
    return json.loads(INDEX.read_text()) if INDEX.exists() else {"model_package_group": "local", "versions": []}


def save_index(index: dict) -> None:
    REGISTRY.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(index, indent=2))


def latest_approved_metric(index: dict) -> float:
    approved = [v for v in index["versions"] if v["status"] == "Approved"]
    return approved[-1]["metrics"]["macro_f1"] if approved else 0.0


def register(model_dir: Path, evaluation: dict, run_id: str) -> dict:
    index = load_index()
    version = len(index["versions"]) + 1
    dest = REGISTRY / f"v{version}"
    shutil.copytree(model_dir, dest)
    (dest / "evaluation.json").write_text(json.dumps(evaluation, indent=2))
    entry = {
        "version": version, "status": "PendingManualApproval", "run_id": run_id,
        "artifact_dir": str(dest.relative_to(ROOT)), "metrics": evaluation["metrics"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    index["versions"].append(entry)
    save_index(index)
    return entry


def set_status(version: int, status: str) -> None:
    index = load_index()
    for v in index["versions"]:
        if v["version"] == version:
            v["status"] = status
            v["status_changed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            save_index(index)
            print(f"Model version {version} -> {status}")
            return
    raise SystemExit(f"Version {version} not found in local registry")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=str(ROOT / "data" / "raw"))
    p.add_argument("--max-features", type=int, default=20000)
    p.add_argument("--c", type=float, default=4.0)
    p.add_argument("--ngram-max", type=int, default=2)
    p.add_argument("--approve", type=int, help="Approve a registered version (manual approval step)")
    p.add_argument("--reject", type=int, help="Reject a registered version")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    if args.approve:
        set_status(args.approve, "Approved")
        return 0
    if args.reject:
        set_status(args.reject, "Rejected")
        return 0
    if args.list:
        print(json.dumps(load_index(), indent=2))
        return 0

    run_id = time.strftime("run-%Y%m%d-%H%M%S")
    work = ROOT / "artifacts" / "local_runs" / run_id
    run("preprocess", ["--input-dir", args.input, "--output-dir", str(work)])
    run("train", ["--train-dir", str(work / "train"), "--validation-dir", str(work / "validation"),
                  "--model-dir", str(work / "model"), "--max-features", str(args.max_features),
                  "--c", str(args.c), "--ngram-max", str(args.ngram_max)])
    baseline = latest_approved_metric(load_index())
    run("evaluate", ["--model-dir", str(work / "model"), "--test-dir", str(work / "test"),
                     "--output-dir", str(work / "evaluation"), "--baseline-macro-f1", str(baseline)])

    evaluation = json.loads((work / "evaluation" / "evaluation.json").read_text())
    # Re-evaluate from metrics to show the gate decision explicitly (same function as in-pipeline).
    gate = evaluate_gate(evaluation["metrics"], load_criteria(), baseline=baseline or None)
    print("\n=== Step: EvaluationGate (ConditionStep) ===")
    print(format_report(gate))
    if not gate.passed:
        print("\n=== Step: EvaluationGateFailed (FailStep) ===")
        print(f"Model REJECTED - failed checks: {[c.name for c in gate.failed_checks]}. "
              "Nothing was registered; deployment is impossible for this model.")
        return 2
    entry = register(work / "model", evaluation, run_id)
    print("\n=== Step: RegisterModel ===")
    print(f"Registered model version {entry['version']} with status {entry['status']}. "
          f"Approve with: python ml/local_pipeline.py --approve {entry['version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
