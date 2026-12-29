"""Clients for the custom ticket-routing model.

SageMakerMLClient - authenticated (IAM SigV4) calls to the deployed SageMaker endpoint.
LocalMLClient     - loads the latest *Approved* model from the local registry and runs
                    the very same inference handler code the endpoint runs.

Both degrade safely: if the model cannot be reached the ticket is routed to the
`manual_triage` queue and flagged for human review instead of failing the request.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings

log = logging.getLogger("triage.ml")
ROOT = Path(__file__).resolve().parents[1]
FALLBACK_QUEUE = "manual_triage"


@dataclass
class Routing:
    queue: str
    confidence: float
    low_confidence: bool
    model_version: str
    status: str  # ok | unavailable
    source: str
    top_3: list = field(default_factory=list)
    error: str | None = None


def _fallback(source: str, error: str) -> Routing:
    return Routing(FALLBACK_QUEUE, 0.0, True, "n/a", "unavailable", source, [], error)


class SageMakerMLClient:
    source = "sagemaker"

    def __init__(self, settings: Settings):
        import boto3
        from botocore.config import Config

        self.endpoint = settings.endpoint_name
        self.client = boto3.client(
            "sagemaker-runtime", region_name=settings.aws_region,
            config=Config(connect_timeout=3, read_timeout=settings.ml_timeout_s,
                          retries={"max_attempts": 3, "mode": "standard"}),
        )

    def classify(self, ticket_id: str, subject: str, body: str) -> Routing:
        payload = {"tickets": [{"id": ticket_id, "subject": subject, "body": body}]}
        try:
            # boto3 signs this request with SigV4 using the caller's IAM identity;
            # SageMaker rejects unsigned/unauthorised calls with 403.
            resp = self.client.invoke_endpoint(EndpointName=self.endpoint, ContentType="application/json",
                                               Accept="application/json", Body=json.dumps(payload))
            data = json.loads(resp["Body"].read())
            p = data["predictions"][0]
            return Routing(p["queue"], p["confidence"], p["low_confidence"],
                           f"v{data['model_version']}", "ok", self.source, p.get("top_3", []))
        except Exception as exc:  # noqa: BLE001 - any failure -> safe fallback routing
            log.warning("ML endpoint call failed: %s", type(exc).__name__)
            return _fallback(self.source, type(exc).__name__)


class LocalMLClient:
    source = "local"

    def __init__(self, settings: Settings):
        sys.path.insert(0, str(ROOT / "ml" / "pipeline"))
        import inference  # the SageMaker handler module

        self._inference = inference
        model_dir, self.version = self._resolve(settings.local_model_dir)
        self.artifacts = inference.model_fn(str(model_dir)) if model_dir else None

    @staticmethod
    def _resolve(explicit: str) -> tuple[Path | None, str]:
        if explicit:
            return Path(explicit), "local-explicit"
        index = ROOT / "artifacts" / "registry" / "index.json"
        if not index.exists():
            return None, "n/a"
        approved = [v for v in json.loads(index.read_text())["versions"] if v["status"] == "Approved"]
        if not approved:
            return None, "n/a"
        latest = approved[-1]
        return ROOT / latest["artifact_dir"], f"v{latest['version']}"

    def classify(self, ticket_id: str, subject: str, body: str) -> Routing:
        if self.artifacts is None:
            return _fallback(self.source, "NoApprovedModel")
        try:
            tickets = self._inference.input_fn(json.dumps({"tickets": [{"id": ticket_id, "subject": subject,
                                                                         "body": body}]}))
            p = self._inference.predict_fn(tickets, self.artifacts)[0]
            return Routing(p["queue"], p["confidence"], p["low_confidence"], self.version, "ok",
                           self.source, p["top_3"])
        except Exception as exc:  # noqa: BLE001
            return _fallback(self.source, type(exc).__name__)


class UnavailableMLClient:
    """Used for fault-injection demos: behaves like an unreachable endpoint."""
    source = "fault-injection"

    def classify(self, ticket_id: str, subject: str, body: str) -> Routing:
        return _fallback(self.source, "EndpointUnavailable(injected)")


def build_ml_client(settings: Settings):
    return SageMakerMLClient(settings) if settings.ml_backend == "sagemaker" else LocalMLClient(settings)
