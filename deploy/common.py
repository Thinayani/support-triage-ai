"""Shared helpers for the model deployment workflow (boto3 only, no SageMaker SDK needed)."""

from __future__ import annotations

import os
import re

import boto3


def env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if not value:
        raise SystemExit(f"Missing required environment variable {name} (see .env.example)")
    return value


def sm_client():
    return boto3.client("sagemaker", region_name=env("AWS_REGION", "us-east-1"))


def package_version(arn: str) -> str:
    match = re.search(r"/(\d+)$", arn)
    return match.group(1) if match else "unknown"


def resolve_approved_package(sm, group: str, arn: str | None = None) -> dict:
    """Return the describe_model_package result for `arn`, or for the latest Approved version.

    Deployment is refused for anything that is not Approved - this is what makes
    the registry approval a real control rather than a label.
    """
    if not arn:
        pkgs = sm.list_model_packages(ModelPackageGroupName=group, ModelApprovalStatus="Approved",
                                      SortBy="CreationTime", SortOrder="Descending", MaxResults=1)
        if not pkgs["ModelPackageSummaryList"]:
            raise SystemExit(f"No Approved model package in group {group}; approve one first.")
        arn = pkgs["ModelPackageSummaryList"][0]["ModelPackageArn"]
    desc = sm.describe_model_package(ModelPackageName=arn)
    if desc["ModelApprovalStatus"] != "Approved":
        raise SystemExit(f"Refusing to deploy {arn}: status is {desc['ModelApprovalStatus']}, not Approved.")
    return desc


def deployed_package_arn(sm, endpoint_name: str) -> str | None:
    """Trace endpoint -> endpoint config -> model -> model package ARN (ground truth of what is live)."""
    try:
        ep = sm.describe_endpoint(EndpointName=endpoint_name)
    except sm.exceptions.ClientError:
        return None
    cfg = sm.describe_endpoint_config(EndpointConfigName=ep["EndpointConfigName"])
    model_name = cfg["ProductionVariants"][0]["ModelName"]
    model = sm.describe_model(ModelName=model_name)
    container = model.get("PrimaryContainer") or model["Containers"][0]
    return container.get("ModelPackageName")
