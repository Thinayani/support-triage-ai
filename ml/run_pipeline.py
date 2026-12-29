"""Upsert and execute the SageMaker pipeline (used by .github/workflows/ml-pipeline.yml).

Before starting, it looks up the macro-F1 of the latest *Approved* model package
and passes it as BaselineMacroF1, so the gate also blocks regressions against
what is currently approved.

    python ml/run_pipeline.py --wait
    python ml/run_pipeline.py --wait --max-features 8 --c 0.01   # cloud demo of a gate failure
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sagemaker_pipeline import get_pipeline  # noqa: E402


def env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if not value:
        raise SystemExit(f"Missing required environment variable {name} (see .env.example)")
    return value


def approved_baseline(sm, group: str) -> float:
    pkgs = sm.list_model_packages(ModelPackageGroupName=group, ModelApprovalStatus="Approved",
                                  SortBy="CreationTime", SortOrder="Descending", MaxResults=1)
    if not pkgs["ModelPackageSummaryList"]:
        return 0.0
    arn = pkgs["ModelPackageSummaryList"][0]["ModelPackageArn"]
    desc = sm.describe_model_package(ModelPackageName=arn)
    uri = desc.get("ModelMetrics", {}).get("ModelQuality", {}).get("Statistics", {}).get("S3Uri")
    if not uri:
        return 0.0
    parsed = urlparse(uri)
    body = boto3.client("s3").get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))["Body"].read()
    return float(json.loads(body)["metrics"]["macro_f1"])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true")
    p.add_argument("--max-features", type=int)
    p.add_argument("--c", type=float)
    p.add_argument("--input-data-uri")
    args = p.parse_args()

    region = env("AWS_REGION", "us-east-1")
    group = env("MODEL_PACKAGE_GROUP")
    pipeline = get_pipeline(
        region=region, role=env("SAGEMAKER_EXECUTION_ROLE_ARN"), bucket=env("ARTIFACT_BUCKET"),
        pipeline_name=env("PIPELINE_NAME", "support-triage-pipeline"), model_package_group=group,
        git_sha=os.environ.get("GITHUB_SHA", "local")[:12],
    )
    pipeline.upsert(role_arn=env("SAGEMAKER_EXECUTION_ROLE_ARN"),
                    description="Ticket routing: preprocess, train, evaluate, gate, register")

    sm = boto3.client("sagemaker", region_name=region)
    params = {"BaselineMacroF1": approved_baseline(sm, group)}
    if args.max_features:
        params["MaxFeatures"] = args.max_features
    if args.c:
        params["C"] = args.c
    if args.input_data_uri:
        params["InputDataUri"] = args.input_data_uri
    print(f"Starting pipeline with parameters: {params}")
    execution = pipeline.start(parameters=params)
    print(f"Execution ARN: {execution.arn}")
    if not args.wait:
        return 0

    try:
        execution.wait(delay=30, max_attempts=120)
    except Exception as exc:  # WaiterError when the execution ends as Failed
        print(f"Pipeline did not succeed: {exc}")
    for step in execution.list_steps():
        print(f"  {step['StepName']:<28} {step['StepStatus']:<10} {step.get('FailureReason', '')}")
    status = execution.describe()["PipelineExecutionStatus"]
    print(f"Pipeline execution status: {status}")
    return 0 if status == "Succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
