"""Triage workflow orchestration.

    ticket -> [ML router] -> [PII redaction] -> [input guardrail] -> [Claude on Bedrock]
           -> [parse + schema validation] -> [business rules] -> [output guardrails] -> agent

Design principle: the ticket is ALWAYS triaged. Every failure path degrades to a
safe, pre-approved fallback and sets needs_human_review, instead of erroring or
letting unvalidated model output through.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import asdict

from . import pii
from .audit import audit
from .config import Settings
from .fm_client import DEPENDENCY_ERRORS, FaultInjectingProvider, FMError, build_provider
from .guardrails import FailingGuardrail, build_guardrail, check_output_local, input_flags
from .ml_client import UnavailableMLClient, build_ml_client
from .prompts import SYSTEM_PROMPT, USER_TEMPLATE
from .resilience import CircuitBreaker
from .validation import FMOutputInvalid, apply_business_rules, parse_and_validate

FALLBACK_REPLIES = {
    "fraud_security": "We have received your report and are treating it as urgent. You can freeze your card "
                      "in the app at any time. A member of our security team will contact you shortly. We will "
                      "never ask for your PIN, password or one-time codes.",
    "default": "Thank you for contacting us. We have received your request and a member of our team will "
               "review it and get back to you as soon as possible.",
}


class TriageService:
    def __init__(self, settings: Settings, ml_client=None, provider=None, guardrail=None):
        self.settings = settings
        self.ml = ml_client or build_ml_client(settings)
        self.provider = provider or build_provider(settings)
        self.guardrail = guardrail or build_guardrail(settings)
        self.breaker = CircuitBreaker(settings.breaker_failure_threshold, settings.breaker_reset_s)

    # ------------------------------------------------------------------ public
    def triage(self, ticket_id: str, subject: str, body: str, channel: str, fault: str | None = None) -> dict:
        request_id = str(uuid.uuid4())
        started = time.perf_counter()
        review: list[str] = []

        ml = UnavailableMLClient() if fault == "ml_down" else self.ml
        routing = ml.classify(ticket_id, subject, body)
        if routing.status != "ok":
            review.append("ml_unavailable")
        elif routing.low_confidence:
            review.append("low_confidence_routing")

        red_subject = pii.redact(subject, self.settings.use_comprehend_pii, self.settings.aws_region)
        red_body = pii.redact(body, self.settings.use_comprehend_pii, self.settings.aws_region)
        pii_counts = _merge(red_subject.counts, red_body.counts)
        in_flags = input_flags(f"{subject}\n{body}")
        review += in_flags

        assist, fm_meta = self._assist(routing, red_subject.text, red_body.text, channel, fault)
        review += fm_meta["review"]

        response = {
            "request_id": request_id,
            "ticket_id": ticket_id,
            "routing": asdict(routing),
            "assist": assist,
            "safety": {
                "pii_redacted_before_fm": pii_counts,
                "input_flags": in_flags,
                "output_flags": fm_meta["output_flags"],
                "guardrail_layer": f"local+{getattr(self.guardrail, 'name', 'unknown')}",
            },
            "needs_human_review": bool(review),
            "review_reasons": sorted(set(review)),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        audit({
            "event": "ticket_triaged", "request_id": request_id, "ticket_id": ticket_id,
            "ticket_sha256": hashlib.sha256(body.encode()).hexdigest()[:16],  # no raw text in logs
            "queue": routing.queue, "model_version": routing.model_version, "ml_status": routing.status,
            "assist_status": assist["status"], "assist_reason": assist.get("reason"),
            "pii_redacted": pii_counts, "flags": in_flags + fm_meta["output_flags"],
            "breaker": self.breaker.state, "fault": fault, "latency_ms": response["latency_ms"],
        })
        return response

    def health(self) -> dict:
        return {"ml_source": getattr(self.ml, "source", "?"), "fm_provider": getattr(self.provider, "name", "?"),
                "fm_circuit": self.breaker.state, "guardrail": getattr(self.guardrail, "name", "?")}

    # ----------------------------------------------------------------- private
    def _assist(self, routing, subject: str, body: str, channel: str, fault: str | None) -> tuple[dict, dict]:
        meta = {"review": [], "output_flags": []}
        guard = FailingGuardrail() if fault == "guardrail_down" else self.guardrail
        provider = FaultInjectingProvider(self.provider, fault) if fault else self.provider

        # 1. Input guardrail (prompt attacks, denied topics, residual PII). Fails closed.
        try:
            intervened, masked_body, labels = guard.apply(f"{subject}\n{body}", "INPUT")
        except Exception:  # noqa: BLE001
            return self._fallback(routing, "guardrail_unavailable", meta)
        if intervened:
            meta["output_flags"] += [f"input:{lbl}" for lbl in labels]
            # On INPUT only prompt attacks / harmful content / unredacted secrets stop the FM call.
            # Denied-topic hits are expected in genuine tickets (e.g. "a scammer asked for my OTP")
            # and are recorded as flags; those topics are enforced strictly on OUTPUT below.
            if any(lbl.endswith(":BLOCKED") and lbl.startswith(("contentPolicy", "sensitiveInformationPolicy"))
                   for lbl in labels):
                return self._fallback(routing, "input_blocked_by_guardrail", meta, status="blocked")
            body = masked_body  # anonymisation only: continue with the guardrail-masked text
            subject = ""

        # 2. Circuit breaker
        if not self.breaker.allow():
            return self._fallback(routing, "circuit_open", meta)

        # 3. Foundation model call
        prompt = USER_TEMPLATE.format(queue=routing.queue, confidence=routing.confidence, channel=channel,
                                      subject=subject, body=body)
        try:
            result = provider.generate(SYSTEM_PROMPT, prompt)
        except FMError as e:
            if e.kind in DEPENDENCY_ERRORS:
                self.breaker.record_failure()
            return self._fallback(routing, f"fm_{e.kind}", meta)
        self.breaker.record_success()

        # 4. Output validation (parse -> schema -> business rules)
        try:
            assist = parse_and_validate(result.text)
        except FMOutputInvalid as e:
            meta["output_flags"].append(f"validation:{e.reason}")
            return self._fallback(routing, f"invalid_output:{e.reason}", meta)
        assist, rule_flags = apply_business_rules(assist, routing.queue)
        meta["review"] += [f for f in rule_flags if f.startswith("fm_disagrees")]
        meta["output_flags"] += rule_flags

        # 5. Output safety: local policy rules, then Bedrock guardrail. Both must pass.
        fields = {"summary": assist.summary, "handover_note": assist.handover_note,
                  "draft_reply": assist.draft_reply, "customer_intent": assist.customer_intent,
                  "key_facts": " | ".join(assist.key_facts)}
        verdict = check_output_local(fields, self.settings.allowed_link_domains)
        meta["output_flags"] += verdict.flags
        if not verdict.allowed:
            return self._fallback(routing, "unsafe_output_blocked", meta, status="blocked")
        texts = verdict.texts
        for name in ("summary", "handover_note", "draft_reply"):
            try:
                intervened, masked, labels = guard.apply(texts[name], "OUTPUT")
            except Exception:  # noqa: BLE001
                return self._fallback(routing, "guardrail_unavailable", meta)
            if intervened:
                meta["output_flags"] += [f"{lbl}@{name}" for lbl in labels]
                if any(lbl.endswith(":BLOCKED") for lbl in labels):
                    return self._fallback(routing, "output_blocked_by_guardrail", meta, status="blocked")
                texts[name] = masked

        return {
            "status": "ok", "reason": None, "model": result.model,
            "fallback_model_used": result.fallback_model_used,
            "summary": texts["summary"], "customer_intent": texts["customer_intent"],
            "urgency": assist.urgency, "sentiment": assist.sentiment, "suggested_queue": assist.suggested_queue,
            "key_facts": [f.strip() for f in texts["key_facts"].split("|") if f.strip()],
            "handover_note": texts["handover_note"], "draft_reply": texts["draft_reply"],
            "draft_requires_agent_approval": True,
        }, meta

    def _fallback(self, routing, reason: str, meta: dict, status: str = "fallback") -> tuple[dict, dict]:
        meta["review"].append(f"assist_{status}:{reason}")
        fraud = routing.queue == "fraud_security"
        return {
            "status": status, "reason": reason, "model": None, "fallback_model_used": False,
            "summary": None, "customer_intent": None,
            "urgency": "high" if fraud or routing.status != "ok" else "medium",
            "sentiment": None, "suggested_queue": None, "key_facts": [],
            "handover_note": f"AI assist not available ({reason}). Please read the original ticket.",
            "draft_reply": FALLBACK_REPLIES["fraud_security" if fraud else "default"],
            "draft_requires_agent_approval": True,
        }, meta


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + v
    return out
