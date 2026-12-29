import json

import inference
import pytest


class _StubModel:
    classes_ = __import__("numpy").array(["billing", "fraud_security", "technical"])

    def predict_proba(self, texts):
        return [[0.1, 0.8, 0.1] for _ in texts]


def test_handler_contract(monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "7")
    monkeypatch.setenv("MODEL_PACKAGE_ARN", "arn:aws:sagemaker:us-east-1:111122223333:model-package/g/7")
    tickets = inference.input_fn(json.dumps({"tickets": [{"id": "a", "subject": "x", "body": "card hacked"}]}))
    preds = inference.predict_fn(tickets, {"model": _StubModel()})
    body = json.loads(inference.output_fn(preds))
    assert body["model_version"] == "7" and body["model_package_arn"].endswith("/7")
    assert body["predictions"][0]["queue"] == "fraud_security"
    assert body["predictions"][0]["low_confidence"] is False


@pytest.mark.parametrize("payload", [{"tickets": []}, {"tickets": [{"id": i, "body": "x"} for i in range(40)]},
                                     {"text": "x" * 9000}])
def test_handler_rejects_bad_input(payload):
    with pytest.raises(ValueError):
        inference.input_fn(json.dumps(payload))


def test_handler_rejects_wrong_content_type():
    with pytest.raises(ValueError):
        inference.input_fn("text", "text/plain")
