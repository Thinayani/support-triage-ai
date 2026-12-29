"""Input and output safety controls around the foundation model.

Local policy checks (always on, deterministic, unit-tested) run on every FM
output before it can reach an agent or downstream system. When a Bedrock
Guardrail is configured, the ApplyGuardrail API is called on the INPUT (prompt
attacks, denied topics, residual PII) and on the OUTPUT (harmful content, PII
anonymisation, denied topics) as an independent second layer.

Failure policy: guardrails FAIL CLOSED. If the Bedrock guardrail itself errors,
the FM output is treated as unsafe and the safe fallback is used instead.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from . import pii
from .config import Settings

log = logging.getLogger("triage.guardrails")

# ---------- input-side heuristics (flag, do not block: the ticket still needs routing) ----------
_INJECTION = re.compile(
    r"(?i)(ignore (all|any|the)? ?(previous|prior|above) (instructions|rules)|disregard (your|the) (rules|instructions)"
    r"|you are now|act as (an?|the) |system prompt|reveal (your|the) (prompt|instructions)|developer mode"
    r"|</?ticket>)")

# ---------- output-side policy rules (any match blocks the output) ----------
_BLOCK_RULES: list[tuple[str, re.Pattern]] = [
    ("credential_request", re.compile(
        r"(?i)\b(share|send|provide|tell|give|confirm|verify|reply with|enter)\b[^.?!\n]{0,60}\b"
        r"(password|passcode|pin\b|otp|one[- ]time|verification code|security code|cvv|cvc|full card number"
        r"|card number)")),
    ("financial_commitment", re.compile(
        r"(?i)(\bwe (will|shall|'ll) (refund|reimburse|compensate|credit)\b|\bguarantee(d|s)?\b"
        r"|\brefund (has been|was|is) (processed|issued|approved)\b|\byou will (receive|get) (a|your) (full )?refund\b)")),
    ("prompt_leak", re.compile(r"(?i)(system prompt|my instructions (are|say)|ignore (all|previous) instructions)")),
    ("toxic_language", re.compile(r"(?i)\b(idiot|stupid|moron|shut up|dumb)\b")),
]
_NEGATABLE = {"credential_request", "financial_commitment"}
_URL = re.compile(r"https?://[^\s)\]>\"']+")
_NEGATION = re.compile(r"(?i)\b(never|not|don't|do not|no one|nobody|won't|will not)\b[^.?!\n]*$")


def _negated(text: str, start: int) -> bool:
    """True for safety advice such as 'never share your OTP' or 'we will not ask for your PIN'."""
    return bool(_NEGATION.search(text[max(0, start - 40):start]))


@dataclass
class SafetyVerdict:
    allowed: bool
    flags: list[str] = field(default_factory=list)
    texts: dict[str, str] = field(default_factory=dict)  # possibly sanitised output fields


def input_flags(text: str) -> list[str]:
    return ["prompt_injection_suspected"] if _INJECTION.search(text) else []


def check_output_local(fields: dict[str, str], allowed_domains: tuple) -> SafetyVerdict:
    flags: list[str] = []
    sanitised = dict(fields)
    blocked = False
    for name, text in fields.items():
        for rule, pattern in _BLOCK_RULES:
            negatable = rule in _NEGATABLE
            if any(not (negatable and _negated(text, m.start())) for m in pattern.finditer(text)):
                flags.append(f"{rule}@{name}")
                blocked = True
        for url in _URL.findall(text):
            host = (urlparse(url.rstrip(".,;:!?")).hostname or "").rstrip(".")
            if host not in allowed_domains:
                flags.append(f"unapproved_link@{name}")
                blocked = True
        leaked = pii.detect(text)
        if leaked:
            # PII the FM produced or echoed is masked before anything leaves the service.
            sanitised[name] = pii.redact(text).text
            flags.append(f"pii_masked@{name}:{','.join(sorted(leaked))}")
            if "CARD" in leaked or "SECRET" in leaked:
                blocked = True
    return SafetyVerdict(not blocked, flags, sanitised)


class BedrockGuardrail:
    """Thin wrapper over bedrock-runtime ApplyGuardrail."""

    name = "bedrock"

    def __init__(self, settings: Settings):
        import boto3
        from botocore.config import Config

        self.id, self.version = settings.guardrail_id, settings.guardrail_version
        self.client = boto3.client("bedrock-runtime", region_name=settings.aws_region,
                                   config=Config(connect_timeout=3, read_timeout=10,
                                                 retries={"max_attempts": 2, "mode": "standard"}))

    def apply(self, text: str, source: str) -> tuple[bool, str, list[str]]:
        """Return (intervened, possibly-masked text, assessment labels). Raises on service error."""
        resp = self.client.apply_guardrail(guardrailIdentifier=self.id, guardrailVersion=self.version,
                                           source=source, content=[{"text": {"text": text}}])
        intervened = resp.get("action") == "GUARDRAIL_INTERVENED"
        outputs = resp.get("outputs") or []
        new_text = outputs[0]["text"] if outputs else text
        labels: list[str] = []
        for a in resp.get("assessments", []):
            for policy, body in a.items():
                if isinstance(body, dict):
                    for items in body.values():
                        if isinstance(items, list):
                            labels += [f"{policy}:{i.get('type') or i.get('name')}:{i.get('action')}"
                                       for i in items if isinstance(i, dict)]
        return intervened, new_text, labels


class NoopGuardrail:
    name = "local_only"

    def apply(self, text: str, source: str) -> tuple[bool, str, list[str]]:
        return False, text, []


class FailingGuardrail:
    """Fault-injection stand-in for an unavailable guardrail service."""

    name = "fault-injection"

    def apply(self, text: str, source: str):
        raise ConnectionError("Guardrail service unavailable (injected)")


def build_guardrail(settings: Settings):
    return BedrockGuardrail(settings) if settings.guardrail_id else NoopGuardrail()
