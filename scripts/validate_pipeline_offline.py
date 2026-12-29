"""Compile the SageMaker pipeline definition OFFLINE (no AWS account needed).

Stubs S3 uploads so the SageMaker SDK can build the pipeline JSON locally, then prints
the step graph. Used to produce docs/evidence/pipeline_definition_offline.txt.

    pip install -r requirements-ml.txt
    AWS_ACCESS_KEY_ID=x AWS_SECRET_ACCESS_KEY=x AWS_REGION=us-east-1 \
        python scripts/validate_pipeline_offline.py "$(pwd)"
"""
import json
import sys
from unittest import mock

sys.path.insert(0, sys.argv[1] + "/ml")
import boto3.s3.transfer
import botocore.client
import sagemaker.s3
import sagemaker.session

boto3.s3.transfer.S3Transfer.upload_file = lambda *a, **k: None
_orig = botocore.client.BaseClient._make_api_call
def _fake_api(self, op, params):
    if self.meta.service_model.service_name == "s3":
        return {}
    return _orig(self, op, params)
botocore.client.BaseClient._make_api_call = _fake_api
# Offline: stub every S3 upload the SDK performs while compiling the definition.
def fake(*a, **k):
    return "s3://example-bucket/code/stub.tar.gz"


with mock.patch.object(sagemaker.session.Session, "upload_data", fake), \
     mock.patch.object(sagemaker.s3.S3Uploader, "upload", staticmethod(fake)), \
     mock.patch.object(sagemaker.s3.S3Uploader, "upload_string_as_file_body", staticmethod(fake)), \
     mock.patch.object(sagemaker.session.Session, "default_bucket", lambda self: "example-bucket"):
    from sagemaker_pipeline import get_pipeline
    p = get_pipeline(region="us-east-1", role="arn:aws:iam::111122223333:role/sm", bucket="example-bucket",
                     pipeline_name="support-triage-pipeline", model_package_group="support-triage-ticket-router")
    d = json.loads(p.definition())
def walk(steps, depth=0):
    for s in steps:
        extra = ""
        if s["Type"] == "Condition":
            conds = [(c["Type"], c["LeftValue"].get("Std:JsonGet", {}).get("Path"), c["RightValue"]) for c in s["Arguments"]["Conditions"]]
            extra = f" conditions={conds}"
        if s["Type"] == "RegisterModel":
            extra = f" approval={s['Arguments'].get('ModelApprovalStatus')}"
        print("  " * depth + f"- {s['Name']} [{s['Type']}]{extra}")
        if s["Type"] == "Condition":
            print("  " * (depth + 1) + "IF:")
            walk(s["Arguments"]["IfSteps"], depth + 2)
            print("  " * (depth + 1) + "ELSE:")
            walk(s["Arguments"]["ElseSteps"], depth + 2)
print("Parameters:", [x["Name"] for x in d["Parameters"]])
walk(d["Steps"])
