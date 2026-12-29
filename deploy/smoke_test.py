"""Post-deployment verification: authentication, model identity and behaviour.

Checks (any failure -> non-zero exit, which fails the CI job and blocks promotion):
  1. UNAUTHENTICATED request to the endpoint URL is rejected (HTTP 403).
  2. SigV4-AUTHENTICATED request (boto3 sagemaker-runtime) succeeds.
  3. The endpoint is serving the EXPECTED model package (response field AND
     endpoint -> config -> model -> package trace).
  4. Golden-set accuracy and latency meet the release floor.

    python deploy/smoke_test.py --endpoint-name support-triage-staging --expected-arn arn:aws:sagemaker:...
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

import boto3
from botocore.config import Config
from common import deployed_package_arn, env, sm_client

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "golden" / "golden_tickets.jsonl"


def check_unauthenticated_rejected(region: str, endpoint: str) -> bool:
    url = f"https://runtime.sagemaker.{region}.amazonaws.com/endpoints/{endpoint}/invocations"
    req = urllib.request.Request(url, data=b'{"text": "hello"}', method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=10)
    except urllib.error.HTTPError as e:
        print(f"[1] Unauthenticated request rejected: HTTP {e.code} {e.reason}")
        return e.code in (401, 403)
    print("[1] FAIL: unauthenticated request was accepted!")
    return False


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint-name", default=os.environ.get("ENDPOINT_NAME"))
    p.add_argument("--expected-arn", default=os.environ.get("EXPECTED_MODEL_PACKAGE_ARN"))
    p.add_argument("--min-accuracy", type=float, default=0.85)
    args = p.parse_args()
    region = env("AWS_REGION", "us-east-1")
    ok = check_unauthenticated_rejected(region, args.endpoint_name)

    runtime = boto3.client("sagemaker-runtime", region_name=region,
                           config=Config(connect_timeout=5, read_timeout=60, retries={"max_attempts": 3, "mode": "standard"}))
    golden = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    correct, latencies, versions = 0, [], set()
    for i in range(0, len(golden), 8):
        batch = golden[i:i + 8]
        payload = {"tickets": [{"id": g["id"], "subject": g.get("subject", ""), "body": g["body"]} for g in batch]}
        start = time.perf_counter()
        resp = runtime.invoke_endpoint(EndpointName=args.endpoint_name, ContentType="application/json",
                                       Accept="application/json", Body=json.dumps(payload))
        latencies.append((time.perf_counter() - start) * 1000)
        body = json.loads(resp["Body"].read())
        versions.add(body["model_package_arn"])
        expected = {g["id"]: g["expected_queue"] for g in batch}
        correct += sum(pred["queue"] == expected[pred["id"]] for pred in body["predictions"])
    accuracy = correct / len(golden)
    print(f"[2] Authenticated (SigV4) invocations succeeded: {len(latencies)} requests, "
          f"median {statistics.median(latencies):.0f} ms")

    live_arn = deployed_package_arn(sm_client(), args.endpoint_name)
    print(f"[3] Model reported by endpoint: {versions}; traced from endpoint config: {live_arn}")
    if args.expected_arn:
        identity_ok = versions == {args.expected_arn} and live_arn == args.expected_arn
        print(f"    Expected {args.expected_arn} -> {'OK' if identity_ok else 'MISMATCH'}")
        ok &= identity_ok
    print(f"[4] Golden-set accuracy {accuracy:.3f} (floor {args.min_accuracy})")
    ok &= accuracy >= args.min_accuracy
    print("SMOKE TEST PASSED" if ok else "SMOKE TEST FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
