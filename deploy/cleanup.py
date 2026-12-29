"""Delete billable resources created by this project once evidence is captured.

Deletes: endpoints, endpoint configs and models tagged project=support-triage,
and (optionally) the pipeline. The CloudFormation stack (bucket, roles, guardrail,
model package group) is removed separately with `aws cloudformation delete-stack`
after emptying the bucket - see README "Clean-up".

    python deploy/cleanup.py                                          # dry run
    python deploy/cleanup.py --yes                                    # endpoints, configs, models
    python deploy/cleanup.py --yes --include-pipeline --include-registry --empty-bucket   # everything
"""

from __future__ import annotations

import argparse

from common import env, sm_client


def tagged(sm, arn: str) -> bool:
    tags = sm.list_tags(ResourceArn=arn).get("Tags", [])
    return any(t["Key"] == "project" and t["Value"] == "support-triage" for t in tags)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--yes", action="store_true")
    p.add_argument("--include-pipeline", action="store_true")
    p.add_argument("--include-registry", action="store_true", help="delete all model package versions")
    p.add_argument("--empty-bucket", action="store_true", help="delete all objects AND versions in ARTIFACT_BUCKET")
    args = p.parse_args()
    sm = sm_client()
    actions = []
    for ep in sm.list_endpoints(MaxResults=100)["Endpoints"]:
        if tagged(sm, ep["EndpointArn"]):
            actions.append(("endpoint", ep["EndpointName"], lambda n=ep["EndpointName"]: sm.delete_endpoint(EndpointName=n)))
    for cfg in sm.list_endpoint_configs(MaxResults=100)["EndpointConfigs"]:
        if tagged(sm, cfg["EndpointConfigArn"]):
            actions.append(("endpoint-config", cfg["EndpointConfigName"],
                            lambda n=cfg["EndpointConfigName"]: sm.delete_endpoint_config(EndpointConfigName=n)))
    for m in sm.list_models(MaxResults=100)["Models"]:
        if tagged(sm, m["ModelArn"]):
            actions.append(("model", m["ModelName"], lambda n=m["ModelName"]: sm.delete_model(ModelName=n)))
    if args.include_pipeline:
        name = env("PIPELINE_NAME", "support-triage-pipeline")
        actions.append(("pipeline", name, lambda: sm.delete_pipeline(PipelineName=name)))

    if args.include_registry:
        group = env("MODEL_PACKAGE_GROUP")
        for pkg in sm.list_model_packages(ModelPackageGroupName=group, MaxResults=100)["ModelPackageSummaryList"]:
            actions.append(("model-package", pkg["ModelPackageArn"],
                            lambda a=pkg["ModelPackageArn"]: sm.delete_model_package(ModelPackageName=a)))
    if args.empty_bucket:
        import boto3

        bucket = boto3.resource("s3").Bucket(env("ARTIFACT_BUCKET"))
        actions.append(("bucket-contents", bucket.name, lambda: bucket.object_versions.delete()))

    for kind, name, fn in actions:
        print(f"{'DELETE' if args.yes else 'would delete'} {kind}: {name}")
        if args.yes:
            fn()
    if not actions:
        print("Nothing to clean up.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
