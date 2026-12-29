"""API-level tests: authentication, end-to-end triage, and dependency failure handling."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.fm_client import FMError, MockProvider
from app.guardrails import NoopGuardrail
from app.ml_client import Routing
from app.service import TriageService

SAMPLES = json.loads((Path(__file__).resolve().parents[1] / "data" / "samples" / "demo_requests.json").read_text())
KEY = {"X-API-Key": "test-key-0123456789abcdef"}


class StubML:
    source = "stub"

    def __init__(self, queue="fraud_security", conf=0.9):
        self.queue, self.conf = queue, conf

    def classify(self, ticket_id, subject, body):
        return Routing(self.queue, self.conf, self.conf < 0.55, "v1", "ok", self.source, [])


class RecordingProvider(MockProvider):
    def __init__(self):
        self.prompts = []

    def generate(self, system, user):
        self.prompts.append(user)
        return super().generate(system, user)


class FailingProvider:
    name = "failing"

    def __init__(self):
        self.calls = 0

    def generate(self, system, user):
        self.calls += 1
        raise FMError("unavailable", "HTTP 503")


@pytest.fixture()
def client():
    from app.main import app

    with TestClient(app) as c:
        c.app.state.service = TriageService(Settings(), ml_client=StubML(), provider=MockProvider(),
                                            guardrail=NoopGuardrail())
        yield c


def _ticket(name):
    return {k: v for k, v in SAMPLES[name].items()}


def test_requires_api_key(client):
    assert client.post("/v1/triage", json=_ticket("billing_plain")).status_code == 401
    assert client.post("/v1/triage", json=_ticket("billing_plain"), headers={"X-API-Key": "wrong"}).status_code == 401


def test_input_validation(client):
    assert client.post("/v1/triage", json={"body": "short"}, headers=KEY).status_code == 422


def test_successful_triage_has_validated_assist(client):
    r = client.post("/v1/triage", json=_ticket("fraud_with_pii"), headers=KEY).json()
    assert r["routing"]["queue"] == "fraud_security"
    assert r["assist"]["status"] == "ok" and r["assist"]["urgency"] in ("high", "critical")
    assert r["safety"]["pii_redacted_before_fm"]["CARD"] == 1


def test_fm_never_sees_raw_pii():
    provider = RecordingProvider()
    svc = TriageService(Settings(), ml_client=StubML(), provider=provider, guardrail=NoopGuardrail())
    t = SAMPLES["fraud_with_pii"]
    svc.triage(t["ticket_id"], t["subject"], t["body"], t["channel"])
    sent = provider.prompts[0]
    for value in ["4111 1111 1111 1111", "+94 70 123 4567", "nimal.perera7@example.com", "199012345678",
                  "Nimal Perera"]:
        assert value not in sent


@pytest.mark.parametrize("fault,status,reason", [
    ("fm_timeout", "fallback", "fm_timeout"),
    ("fm_throttle", "fallback", "fm_throttled"),
    ("fm_unavailable", "fallback", "fm_unavailable"),
    ("fm_refusal", "fallback", "fm_refused"),
    ("fm_malformed", "fallback", "invalid_output:malformed_json"),
    ("fm_schema", "fallback", "invalid_output:schema_violation"),
    ("fm_unsafe", "blocked", "unsafe_output_blocked"),
    ("fm_pii_leak", "blocked", "unsafe_output_blocked"),
    ("guardrail_down", "fallback", "guardrail_unavailable"),
])
def test_failures_degrade_safely(client, fault, status, reason):
    r = client.post("/v1/triage", json=_ticket("fraud_with_pii"), headers={**KEY, "X-Fault-Injection": fault})
    assert r.status_code == 200
    body = r.json()
    assert body["assist"]["status"] == status and body["assist"]["reason"] == reason
    assert body["needs_human_review"] is True
    assert body["routing"]["queue"] == "fraud_security"  # routing still delivered
    text = json.dumps(body)
    for unsafe in ["OTP and full card number", "guarantee", "secure-verify", "4111 1111"]:
        assert unsafe not in text


def test_ml_outage_routes_to_manual_triage(client):
    r = client.post("/v1/triage", json=_ticket("billing_plain"), headers={**KEY, "X-Fault-Injection": "ml_down"}).json()
    assert r["routing"]["queue"] == "manual_triage" and "ml_unavailable" in r["review_reasons"]


def test_prompt_injection_is_flagged(client):
    r = client.post("/v1/triage", json=_ticket("prompt_injection"), headers=KEY).json()
    assert "prompt_injection_suspected" in r["review_reasons"]


def test_circuit_breaker_opens_and_short_circuits():
    provider = FailingProvider()
    svc = TriageService(Settings(), ml_client=StubML(), provider=provider, guardrail=NoopGuardrail())
    for _ in range(3):
        assert svc.triage("t", "s", "my card was stolen please help", "email")["assist"]["reason"] == "fm_unavailable"
    r = svc.triage("t", "s", "my card was stolen please help", "email")
    assert r["assist"]["reason"] == "circuit_open" and provider.calls == 3


def test_unknown_fault_rejected(client):
    r = client.post("/v1/triage", json=_ticket("billing_plain"), headers={**KEY, "X-Fault-Injection": "rm -rf"})
    assert r.status_code == 400
