"""SageMaker inference handler (scikit-learn serving container).

The SageMaker SKLearn container calls model_fn / input_fn / predict_fn /
output_fn. The same functions are imported by the local ML client so local
and cloud inference behave identically.

Request  (application/json):
    {"tickets": [{"id": "T1", "subject": "...", "body": "..."}]}   or   {"text": "..."}
Response (application/json):
    {"model_version": "...", "model_package_arn": "...", "predictions": [...]}
"""

from __future__ import annotations

import json
import os
import sys

import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from text_normalize import ticket_text  # noqa: E402

MAX_TICKETS_PER_REQUEST = 32
MAX_CHARS = 8000


def model_fn(model_dir: str):
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    meta_path = os.path.join(model_dir, "metadata.json")
    metadata = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    return {"model": model, "metadata": metadata}


def input_fn(request_body, content_type: str = "application/json"):
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    payload = json.loads(request_body)
    if "text" in payload:
        tickets = [{"id": payload.get("id", "0"), "subject": "", "body": payload["text"]}]
    else:
        tickets = payload.get("tickets", [])
    if not tickets or len(tickets) > MAX_TICKETS_PER_REQUEST:
        raise ValueError(f"Provide between 1 and {MAX_TICKETS_PER_REQUEST} tickets")
    for t in tickets:
        if len(str(t.get("subject", "")) + str(t.get("body", ""))) > MAX_CHARS:
            raise ValueError(f"Ticket {t.get('id')} exceeds {MAX_CHARS} characters")
    return tickets


def predict_fn(tickets, artifacts):
    model = artifacts["model"]
    threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.55"))
    texts = [ticket_text(t.get("subject", ""), t.get("body", "")) for t in tickets]
    probs = model.predict_proba(texts)
    classes = model.classes_.tolist()
    preds = []
    for ticket, row in zip(tickets, probs):
        ranked = sorted(zip(classes, row), key=lambda x: x[1], reverse=True)
        queue, conf = ranked[0]
        preds.append({
            "id": ticket.get("id"),
            "queue": queue,
            "confidence": round(float(conf), 4),
            "low_confidence": bool(conf < threshold),
            "top_3": [{"queue": q, "p": round(float(p), 4)} for q, p in ranked[:3]],
        })
    return preds


def output_fn(predictions, accept: str = "application/json"):
    body = {
        # Injected at deploy time so callers can verify WHICH approved version answered.
        "model_version": os.environ.get("MODEL_VERSION", "unknown"),
        "model_package_arn": os.environ.get("MODEL_PACKAGE_ARN", "unknown"),
        "predictions": predictions,
    }
    return json.dumps(body)
