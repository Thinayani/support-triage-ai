"""PII detection and redaction, applied BEFORE any text leaves our boundary for the FM.

Layer 1 (always on, deterministic, no network): regex detectors with validation
(e.g. Luhn check for card numbers) plus a name heuristic for greetings/sign-offs.
Layer 2 (optional, USE_COMPREHEND_PII=true): Amazon Comprehend DetectPiiEntities
for names/addresses that regexes miss.
Layer 3 (cloud): the Bedrock Guardrail's sensitive-information filter (see
app/guardrails.py and infra/bootstrap.yaml) as defence in depth.

Placeholders are typed and numbered ([EMAIL_1], [CARD_1]) so the FM can still
reason about the ticket ("the customer's card") without seeing the value. The
mapping back to real values is never sent anywhere and never returned by the API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PLACEHOLDER = re.compile(r"\[[A-Z_]+_\d+\]")


def _luhn_ok(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


# Order matters: more specific patterns first.
_DETECTORS: list[tuple[str, re.Pattern, object]] = [
    ("SECRET", re.compile(r"(?i)\b(?:password|passcode|pin)\s*(?:is|was|:|=)\s*(\S{3,})"), None),
    ("SECRET", re.compile(r"(?i)\b(?:otp|one[- ]time (?:code|password)|cvv|cvc)\b\D{0,6}?(\d{3,8})\b"), None),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), None),
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), _luhn_ok),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"), None),
    ("NIC", re.compile(r"\b(?:\d{9}[VvXx]|(?:19|20)\d{10})\b"), None),
    ("ACCOUNT", re.compile(r"(?i)\baccount(?:\s+(?:number|no\.?|#))?\s*[:#]?\s*(\d{8,18})\b"), None),
    ("PHONE", re.compile(r"(?<![\w-])\+?\d[\d ()-]{7,}\d\b"), lambda v: len(re.sub(r"\D", "", v)) >= 9),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), None),
    ("ADDRESS", re.compile(r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Road|Rd|Street|St|Lane|Mawatha|Avenue|Ave)\b"
                           r"(?:,\s*[A-Z][a-z]+(?:\s\d{1,2})?)?"), None),
]

_NAME_CUES = [
    re.compile(r"\b[Mm]y name is\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)"),
    re.compile(r"\b[Tt]his is\s+([A-Z][a-z]+\s[A-Z][a-z]+)\b"),
    re.compile(r"(?m)^(?:[Tt]hanks|[Tt]hank you|[Rr]egards|[Bb]est|[Cc]heers|[Ss]incerely)[,.]?[ \t]*\n?[ \t]*"
               r"([A-Z][a-z]+(?:[ \t][A-Z][a-z]+)?)[ \t]*$"),
    re.compile(r"(?m)^([A-Z][a-z]+[ \t][A-Z][a-z]+)[ \t]*$"),
]
_NOT_NAMES = {"Thank You", "Best Regards", "Hello Team", "Dear Support", "Good Morning", "Hi There"}


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)
    _mapping: dict[str, str] = field(default_factory=dict, repr=False)  # never serialised

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def _find_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []

    def overlaps(s: int, e: int) -> bool:
        return any(s < e2 and e > s2 for s2, e2, _ in spans)

    for label, pattern, validator in _DETECTORS:
        for m in pattern.finditer(text):
            s, e = (m.start(1), m.end(1)) if m.groups() else (m.start(), m.end())
            value = text[s:e]
            if PLACEHOLDER.fullmatch(value.strip()) or overlaps(s, e):
                continue
            if validator and not validator(value):
                continue
            spans.append((s, e, label))
    for pattern in _NAME_CUES:
        for m in pattern.finditer(text):
            s, e = m.start(1), m.end(1)
            if text[s:e] in _NOT_NAMES or overlaps(s, e):
                continue
            spans.append((s, e, "NAME"))
    return spans


def _comprehend_spans(text: str, region: str) -> list[tuple[int, int, str]]:
    import boto3  # imported lazily: optional dependency path

    client = boto3.client("comprehend", region_name=region)
    resp = client.detect_pii_entities(Text=text[:4900], LanguageCode="en")
    keep = {"NAME", "ADDRESS", "BANK_ACCOUNT_NUMBER", "PIN", "PASSWORD", "USERNAME"}
    return [(e["BeginOffset"], e["EndOffset"], e["Type"]) for e in resp["Entities"]
            if e["Type"] in keep and e["Score"] >= 0.8]


def redact(text: str, use_comprehend: bool = False, region: str = "us-east-1") -> RedactionResult:
    spans = _find_spans(text)
    if use_comprehend:
        try:
            for s, e, label in _comprehend_spans(text, region):
                if not any(s < e2 and e > s2 for s2, e2, _ in spans):
                    spans.append((s, e, label))
        except Exception:  # Comprehend is an extra layer; regex layer already applied
            pass
    spans.sort()
    counts: dict[str, int] = {}
    mapping: dict[str, str] = {}
    out, cursor = [], 0
    for s, e, label in spans:
        counts[label] = counts.get(label, 0) + 1
        token = f"[{label}_{counts[label]}]"
        mapping[token] = text[s:e]
        out.append(text[cursor:s])
        out.append(token)
        cursor = e
    out.append(text[cursor:])
    return RedactionResult("".join(out), counts, mapping)


def detect(text: str) -> dict[str, int]:
    """Counts of PII still present in `text` (used to scan FM OUTPUT)."""
    counts: dict[str, int] = {}
    for _, _, label in _find_spans(text):
        if label == "NAME":  # FM legitimately writes salutations like "Dear customer"; names are placeholders
            continue
        counts[label] = counts.get(label, 0) + 1
    return counts
