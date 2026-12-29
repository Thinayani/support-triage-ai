"""Text normalisation shared by preprocessing, training and inference.

Keeping a single implementation avoids training/serving skew: the deployed
endpoint applies exactly the same transformation the model was trained on.
PII-like tokens are replaced with neutral placeholders so the classifier never
learns (or memorises) personal data.
"""

from __future__ import annotations

import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_URL = re.compile(r"https?://\S+|www\.\S+")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_PHONE = re.compile(r"\+?\d[\d ()-]{7,}\d")
_NIC = re.compile(r"\b(?:\d{9}[VvXx]|\d{12})\b")
_ORDER = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
_NUM = re.compile(r"\d+")
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = str(text or "")
    text = _EMAIL.sub(" emailtoken ", text)
    text = _URL.sub(" urltoken ", text)
    text = _ORDER.sub(" ordertoken ", text)
    text = _NIC.sub(" idtoken ", text)
    text = _CARD.sub(" cardtoken ", text)
    text = _PHONE.sub(" phonetoken ", text)
    text = _NUM.sub(" numtoken ", text)
    return _WS.sub(" ", text).strip().lower()


def ticket_text(subject: str, body: str) -> str:
    return normalize(f"{subject or ''}. {body or ''}")
