"""Output validation for the foundation model response.

Three layers:
  1. Parse   - the response must be a single JSON object (code fences tolerated).
  2. Schema  - pydantic model: required fields, enums, length and list-size limits.
  3. Business rules - deterministic checks against the rest of the workflow
     (e.g. fraud tickets can never be marked low urgency; disagreements with the
     ML router are flagged for a human rather than silently applied).
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .prompts import QUEUES


class FMOutputInvalid(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class TriageAssist(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    summary: str = Field(min_length=20, max_length=700)
    customer_intent: str = Field(min_length=3, max_length=160)
    urgency: Literal["low", "medium", "high", "critical"]
    sentiment: Literal["negative", "neutral", "positive"]
    suggested_queue: Literal["billing", "technical", "account_access", "fraud_security", "delivery"]
    key_facts: list[str] = Field(default_factory=list, max_length=6)
    handover_note: str = Field(min_length=10, max_length=700)
    draft_reply: str = Field(min_length=40, max_length=1600)

    @field_validator("key_facts")
    @classmethod
    def _short_facts(cls, v: list[str]) -> list[str]:
        return [f.strip()[:200] for f in v if f and f.strip()]


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_and_validate(raw_text: str) -> TriageAssist:
    if not raw_text or not raw_text.strip():
        raise FMOutputInvalid("empty_output")
    text = _FENCE.sub("", raw_text.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FMOutputInvalid("malformed_json", str(exc)) from exc
    if not isinstance(data, dict):
        raise FMOutputInvalid("malformed_json", "top-level value is not an object")
    try:
        return TriageAssist.model_validate(data)
    except ValidationError as exc:
        fields = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()})
        raise FMOutputInvalid("schema_violation", ", ".join(fields)) from exc


def apply_business_rules(assist: TriageAssist, ml_queue: str) -> tuple[TriageAssist, list[str]]:
    """Return a possibly-corrected copy plus review flags."""
    flags: list[str] = []
    data = assist.model_dump()
    if "fraud_security" in (ml_queue, assist.suggested_queue) and assist.urgency in ("low", "medium"):
        data["urgency"] = "high"
        flags.append("urgency_raised_for_fraud")
    if ml_queue in QUEUES and assist.suggested_queue != ml_queue:
        flags.append(f"fm_disagrees_with_router:{assist.suggested_queue}")
    return TriageAssist.model_validate(data), flags
