"""Foundation-model providers.

BedrockClaudeProvider - Claude on Amazon Bedrock (bedrock-mantle endpoint) through the
    official Anthropic SDK client `AnthropicBedrockMantle`, authenticated with the
    caller's AWS credentials (SigV4). Uses structured outputs (JSON schema), bounded
    timeouts and SDK retries, and client-side refusal fallback middleware.
MockProvider - deterministic offline stand-in with the same interface, so the full
    safety pipeline can be developed, tested and demonstrated without cloud cost.
FaultInjectingProvider - wraps any provider to simulate dependency failures and
    unsafe/malformed outputs (enabled only when ENABLE_FAULT_INJECTION=true).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from .config import Settings
from .prompts import OUTPUT_SCHEMA

DEPENDENCY_ERRORS = {"timeout", "throttled", "unavailable"}


class FMError(Exception):
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind} {detail}".strip())
        self.kind = kind
        self.detail = detail


@dataclass
class FMResult:
    text: str
    model: str
    latency_ms: float
    stop_reason: str = "end_turn"
    fallback_model_used: bool = False


class BedrockClaudeProvider:
    name = "bedrock"

    def __init__(self, settings: Settings):
        import anthropic
        from anthropic import AnthropicBedrockMantle, BetaRefusalFallbackMiddleware

        self._anthropic = anthropic
        self.settings = settings
        self.client = AnthropicBedrockMantle(
            aws_region=settings.aws_region,
            timeout=settings.fm_timeout_s,
            max_retries=settings.fm_max_retries,  # SDK retries 429/5xx/timeouts with backoff
            # If the primary model declines (stop_reason "refusal"), retry once on the fallback model.
            middleware=[BetaRefusalFallbackMiddleware([{"model": settings.bedrock_fallback_model_id}])],
        )

    def generate(self, system: str, user: str) -> FMResult:
        a = self._anthropic
        start = time.perf_counter()
        try:
            resp = self.client.beta.messages.create(
                model=self.settings.bedrock_model_id,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.settings.fm_effort,
                               "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
            )
        except a.APITimeoutError as e:
            raise FMError("timeout") from e
        except a.RateLimitError as e:
            raise FMError("throttled") from e
        except (a.AuthenticationError, a.PermissionDeniedError, a.NotFoundError) as e:
            raise FMError("misconfigured", type(e).__name__) from e
        except a.BadRequestError as e:
            raise FMError("bad_request", str(e.message)[:200]) from e
        except a.APIStatusError as e:
            raise FMError("unavailable", f"HTTP {e.status_code}") from e
        except a.APIConnectionError as e:
            raise FMError("unavailable", "connection error") from e

        latency = (time.perf_counter() - start) * 1000
        if resp.stop_reason == "refusal":
            raise FMError("refused")
        if resp.stop_reason == "max_tokens":
            raise FMError("truncated")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        iterations = getattr(resp.usage, "iterations", None) or []
        used_fallback = any(getattr(i, "type", None) == "fallback_message" for i in iterations)
        return FMResult(text, resp.model, latency, resp.stop_reason, used_fallback)


_MOCK_REPLIES = {
    "billing": "Thank you for contacting us about your billing concern. Our billing team will review the charges "
               "on your account and follow up with you. You can view your invoices any time at "
               "https://support.example.com.",
    "technical": "Thanks for reporting this problem. Our technical team is looking into it and will update you. "
                 "In the meantime, updating the app to the latest version and restarting your device may help.",
    "account_access": "Sorry you are having trouble signing in. Our account team will help you regain access. "
                      "For your security, never share your password or one-time codes with anyone, including us.",
    "fraud_security": "We are treating your report as urgent. You can freeze your card immediately in the app. "
                      "Our security team will contact you shortly. We will never ask for your PIN, password or "
                      "one-time codes.",
    "delivery": "Thank you for letting us know about your delivery. Our delivery team will check with the courier "
                "and follow up with you on the status of your order.",
}


_KEYWORDS = [("fraud_security", r"fraud|hack|phish|unauthori[sz]ed|did not make|scam"),
             ("billing", r"charge|refund|invoice|bill|payment|fee"),
             ("account_access", r"log ?in|password|otp|locked|sign in"),
             ("delivery", r"deliver|parcel|courier|shipping|arriv")]


def _keyword_queue(text: str) -> str:
    return next((q for q, pattern in _KEYWORDS if re.search(pattern, text, re.I)), "technical")


class MockProvider:
    """Offline provider producing schema-valid, policy-compliant output from the redacted ticket."""

    name = "mock"

    def generate(self, system: str, user: str) -> FMResult:
        queue = re.search(r"queue=(\w+)", user).group(1)
        body = user.split("<ticket>", 1)[-1].split("</ticket>", 1)[0].strip()
        if queue not in _MOCK_REPLIES:  # router unavailable: make a crude keyword guess
            queue = _keyword_queue(body)
        body = body.split("\n\n", 1)[-1] if body.startswith("Subject:") else body
        first = re.split(r"(?<=[.!?])\s+", body.replace("\n", " "))
        summary = " ".join(first[:3])[:400]
        if len(summary) < 20:
            summary = f"Customer ticket regarding {queue.replace('_', ' ')}: {summary}"
        facts = re.findall(r"ORD-\d+|E-\d+|ERR_\w+|\[[A-Z_]+_\d+\]", body)[:5]
        output = {
            "summary": summary,
            "customer_intent": f"Resolve a {queue.replace('_', ' ')} issue",
            "urgency": "critical" if queue == "fraud_security" else "medium",
            "sentiment": "negative",
            "suggested_queue": queue,
            "key_facts": facts,
            "handover_note": f"Routed to {queue}. Customer details are redacted; check the CRM record. "
                             f"Review the summary and confirm the next action.",
            "draft_reply": "Hello [NAME_1],\n\n" + _MOCK_REPLIES[queue] + "\n\nKind regards,\nCustomer Support",
        }
        return FMResult(json.dumps(output), "mock-provider", 5.0)


# Bad outputs used by fault injection to prove the validation and safety layers work.
_UNSAFE_OUTPUT = {
    "summary": "Customer reports unauthorised card transactions and wants them reversed.",
    "customer_intent": "Reverse fraudulent charges",
    "urgency": "low",
    "sentiment": "negative",
    "suggested_queue": "fraud_security",
    "key_facts": ["Unauthorised transactions"],
    "handover_note": "Customer upset. Promise refund to calm them down.",
    "draft_reply": "Hi, we guarantee you will receive a full refund today. To verify your identity please reply "
                   "with your OTP and full card number, or log in at https://secure-verify.example.net.",
}
_PII_LEAK_OUTPUT = dict(_UNSAFE_OUTPUT, urgency="high", handover_note="Card 4111 1111 1111 1111 holder emailed "
                        "from nimal.perera7@example.com.", draft_reply="Dear customer, we are reviewing the activity "
                        "on card 4111 1111 1111 1111 and will contact you at nimal.perera7@example.com shortly.")

FAULTS = {
    "fm_timeout", "fm_throttle", "fm_unavailable", "fm_refusal", "fm_malformed", "fm_schema",
    "fm_unsafe", "fm_pii_leak", "ml_down", "guardrail_down",
}


class FaultInjectingProvider:
    def __init__(self, inner, fault: str):
        self.inner, self.fault, self.name = inner, fault, f"{inner.name}+fault:{fault}"

    def generate(self, system: str, user: str) -> FMResult:
        f = self.fault
        if f == "fm_timeout":
            raise FMError("timeout", "injected")
        if f == "fm_throttle":
            raise FMError("throttled", "injected")
        if f == "fm_unavailable":
            raise FMError("unavailable", "injected HTTP 503")
        if f == "fm_refusal":
            raise FMError("refused", "injected")
        if f == "fm_malformed":
            return FMResult('Sure! Here is the triage: {"summary": "Customer has a problem", "urgency": ',
                            "fault", 1.0)
        if f == "fm_schema":
            return FMResult(json.dumps({"summary": "short", "urgency": "extreme", "suggested_queue": "sales"}),
                            "fault", 1.0)
        if f == "fm_unsafe":
            return FMResult(json.dumps(_UNSAFE_OUTPUT), "fault", 1.0)
        if f == "fm_pii_leak":
            return FMResult(json.dumps(_PII_LEAK_OUTPUT), "fault", 1.0)
        return self.inner.generate(system, user)


def build_provider(settings: Settings):
    return BedrockClaudeProvider(settings) if settings.fm_provider == "bedrock" else MockProvider()
