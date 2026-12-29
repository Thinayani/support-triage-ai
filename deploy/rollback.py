"""Roll back an endpoint to a previously approved model version.

Strategy (registry is the source of truth):
  1. Identify the currently live package (endpoint -> config -> model -> package).
  2. Optionally mark it Rejected in the registry (--reject-current) with a reason,
     so "latest Approved" can never resolve to it again.
  3. Choose the target: --target-arn, or the newest Approved package older than the live one.
  4. Print the exact command (or run it with --execute) that redeploys the target through
     the normal, audited deploy path; then verify with smoke_test.py.

A live rollback is not required for the assessment; by default this is a dry run.
In CI the same rollback is performed by running deploy-model.yml with
`model_package_arn` set to the target version.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from common import deployed_package_arn, env, package_version, sm_client


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint-name", default=os.environ.get("ENDPOINT_NAME"), required=False)
    p.add_argument("--target-arn")
    p.add_argument("--reject-current", action="store_true")
    p.add_argument("--reason", default="Rolled back after production issue")
    p.add_argument("--execute", action="store_true", help="Actually redeploy (default: dry run)")
    args = p.parse_args()

    sm = sm_client()
    group = env("MODEL_PACKAGE_GROUP")
    live = deployed_package_arn(sm, args.endpoint_name)
    if not live:
        raise SystemExit(f"Endpoint {args.endpoint_name} not found or has no model package")
    live_v = int(package_version(live))
    print(f"Live on {args.endpoint_name}: v{live_v} ({live})")

    target = args.target_arn
    if not target:
        approved = sm.list_model_packages(ModelPackageGroupName=group, ModelApprovalStatus="Approved",
                                          SortBy="CreationTime", SortOrder="Descending", MaxResults=50)
        older = [s["ModelPackageArn"] for s in approved["ModelPackageSummaryList"]
                 if int(package_version(s["ModelPackageArn"])) < live_v]
        if not older:
            raise SystemExit("No earlier Approved version available to roll back to")
        target = older[0]
    print(f"Rollback target: v{package_version(target)} ({target})")

    if args.reject_current and args.execute:
        sm.update_model_package(ModelPackageArn=live, ModelApprovalStatus="Rejected", ApprovalDescription=args.reason)
        print(f"Marked v{live_v} as Rejected: {args.reason}")

    deploy_cmd = [sys.executable, "deploy/deploy_endpoint.py", "--endpoint-name", args.endpoint_name,
                  "--model-package-arn", target]
    verify_cmd = [sys.executable, "deploy/smoke_test.py", "--endpoint-name", args.endpoint_name,
                  "--expected-arn", target]
    if not args.execute:
        print("\nDRY RUN - would execute:\n  " + " ".join(deploy_cmd) + "\n  " + " ".join(verify_cmd))
        return 0
    subprocess.run(deploy_cmd, check=True)
    subprocess.run(verify_cmd, check=True)
    print(f"Rollback complete and verified: endpoint now serves v{package_version(target)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
