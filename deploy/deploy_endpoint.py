"""Deploy an APPROVED model package to a SageMaker endpoint.

Used by .github/workflows/deploy-model.yml (and by rollback.py). Steps:
  1. Resolve the model package (explicit ARN, or the latest Approved one) and
     refuse anything not Approved.
  2. Create an immutable SageMaker Model + EndpointConfig named after the version.
  3. Create the endpoint, or update it in place. SageMaker keeps the old config
     serving until the new one is healthy; a failed update leaves the previous
     version live.
  4. Write deployment outputs for the next CI job (smoke test).

Serverless inference is the default (no idle cost); set DEPLOY_MODE=instance
for a real-time instance-backed endpoint with blue/green + auto-rollback alarms.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from common import deployed_package_arn, env, package_version, resolve_approved_package, sm_client


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint-name", default=os.environ.get("ENDPOINT_NAME"))
    p.add_argument("--model-package-arn", default=os.environ.get("MODEL_PACKAGE_ARN") or None)
    p.add_argument("--mode", default=os.environ.get("DEPLOY_MODE", "serverless"), choices=["serverless", "instance"])
    args = p.parse_args()
    if not args.endpoint_name:
        raise SystemExit("--endpoint-name or ENDPOINT_NAME is required")

    sm = sm_client()
    group = env("MODEL_PACKAGE_GROUP")
    pkg = resolve_approved_package(sm, group, args.model_package_arn)
    arn, version = pkg["ModelPackageArn"], package_version(pkg["ModelPackageArn"])
    previous = deployed_package_arn(sm, args.endpoint_name)
    print(f"Deploying model package v{version}: {arn}")
    print(f"Currently live on {args.endpoint_name}: {previous or 'nothing (new endpoint)'}")

    stamp = time.strftime("%Y%m%d%H%M%S")
    model_name = f"{args.endpoint_name}-v{version}-{stamp}"[:63]
    tags = [{"Key": "project", "Value": "support-triage"}, {"Key": "model_package_version", "Value": version}]
    sm.create_model(
        ModelName=model_name,
        ExecutionRoleArn=env("SAGEMAKER_EXECUTION_ROLE_ARN"),
        PrimaryContainer={
            "ModelPackageName": arn,
            "Environment": {"MODEL_PACKAGE_ARN": arn, "MODEL_VERSION": version, "CONFIDENCE_THRESHOLD": "0.55"},
        },
        Tags=tags,
    )

    variant = {"VariantName": "AllTraffic", "ModelName": model_name}
    if args.mode == "serverless":
        variant["ServerlessConfig"] = {"MemorySizeInMB": 2048, "MaxConcurrency": 5}
    else:
        variant.update({"InitialInstanceCount": 1, "InstanceType": os.environ.get("INSTANCE_TYPE", "ml.t2.medium"),
                        "InitialVariantWeight": 1.0})
    config_name = model_name
    sm.create_endpoint_config(EndpointConfigName=config_name, ProductionVariants=[variant], Tags=tags)

    exists = previous is not None or _endpoint_exists(sm, args.endpoint_name)
    if exists:
        kwargs = {"EndpointName": args.endpoint_name, "EndpointConfigName": config_name}
        alarm = os.environ.get("ROLLBACK_ALARM_NAME")
        if args.mode == "instance" and alarm:
            kwargs["DeploymentConfig"] = {
                "BlueGreenUpdatePolicy": {"TrafficRoutingConfiguration": {"Type": "ALL_AT_ONCE", "WaitIntervalInSeconds": 300},
                                          "TerminationWaitInSeconds": 300},
                "AutoRollbackConfiguration": {"Alarms": [{"AlarmName": alarm}]},
            }
        sm.update_endpoint(**kwargs)
        print("Updating endpoint (previous version keeps serving until the new one is healthy)...")
    else:
        sm.create_endpoint(EndpointName=args.endpoint_name, EndpointConfigName=config_name, Tags=tags)
        print("Creating endpoint...")

    sm.get_waiter("endpoint_in_service").wait(EndpointName=args.endpoint_name,
                                              WaiterConfig={"Delay": 30, "MaxAttempts": 60})
    live = deployed_package_arn(sm, args.endpoint_name)
    if live != arn:
        print(f"Deployment did not take effect: live package is {live}, expected {arn}")
        return 1
    print(f"Endpoint {args.endpoint_name} InService with model package v{version}")

    result = {"endpoint_name": args.endpoint_name, "model_package_arn": arn, "model_version": version,
              "previous_model_package_arn": previous, "endpoint_config": config_name}
    print(json.dumps(result, indent=2))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            for k, v in result.items():
                fh.write(f"{k}={v or ''}\n")
    return 0


def _endpoint_exists(sm, name: str) -> bool:
    try:
        sm.describe_endpoint(EndpointName=name)
        return True
    except sm.exceptions.ClientError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
