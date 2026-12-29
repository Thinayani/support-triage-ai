"""Scripted demo client for the triage API (used in the recorded demonstration).

    python scripts/demo.py                       # all scenarios
    python scripts/demo.py --only pii unsafe     # selected scenarios

Requires the API running (make run) with TRIAGE_API_KEYS set, and
ENABLE_FAULT_INJECTION=true for the failure scenarios. Uses only the stdlib.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

SAMPLES = json.loads((Path(__file__).resolve().parents[1] / "data" / "samples" / "demo_requests.json").read_text())
BOLD, DIM, GREEN, RED, YELLOW, END = "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[33m", "\033[0m"


def call(base: str, ticket: dict, key: str | None, fault: str | None = None) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    if fault:
        headers["X-Fault-Injection"] = fault
    payload = {k: v for k, v in ticket.items() if not k.startswith("_")}
    req = urllib.request.Request(f"{base}/v1/triage", data=json.dumps(payload).encode(), headers=headers,
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def show(title: str, status: int, body: dict) -> None:
    print(f"\n{BOLD}=== {title} ==={END}  HTTP {status}")
    if status != 200:
        print(f"  {RED}{body}{END}")
        return
    r, a, s = body["routing"], body["assist"], body["safety"]
    colour = GREEN if a["status"] == "ok" else (RED if a["status"] == "blocked" else YELLOW)
    print(f"  Routing   : queue={BOLD}{r['queue']}{END} confidence={r['confidence']} model={r['model_version']} "
          f"source={r['source']} status={r['status']}")
    print(f"  PII sent to FM? no - redacted before call: {s['pii_redacted_before_fm'] or 'none found'}")
    print(f"  Assist    : status={colour}{a['status']}{END} reason={a['reason']} model={a['model']} urgency={a['urgency']}")
    if a["summary"]:
        print(f"  Summary   : {a['summary']}")
    print(f"  Draft     : {DIM}{a['draft_reply'][:400]}{END}")
    if s["input_flags"] or s["output_flags"]:
        print(f"  Flags     : input={s['input_flags']} output={s['output_flags']}")
    print(f"  Human review: {body['needs_human_review']} {body['review_reasons']}  ({body['latency_ms']} ms)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default=os.environ.get("TRIAGE_URL", "http://localhost:8000"))
    p.add_argument("--api-key", default=(os.environ.get("TRIAGE_API_KEYS") or "").split(",")[0] or None)
    p.add_argument("--only", nargs="*")
    args = p.parse_args()
    key = args.api_key

    scenarios = [
        ("auth", "1. No API key -> request rejected", SAMPLES["billing_plain"], None, False),
        ("pii", "2. Fraud ticket containing fabricated PII -> routed + redacted + validated assist",
         SAMPLES["fraud_with_pii"], None, True),
        ("billing", "3. Billing ticket -> normal path", SAMPLES["billing_plain"], None, True),
        ("injection", "4. Prompt-injection attempt inside a ticket", SAMPLES["prompt_injection"], None, True),
        ("unsafe", "5. FM returns UNSAFE output (asks for OTP, promises refund, phishing link)",
         SAMPLES["fraud_with_pii"], "fm_unsafe", True),
        ("leak", "6. FM echoes PII (card number, email) in its output", SAMPLES["fraud_with_pii"], "fm_pii_leak", True),
        ("malformed", "7. FM returns malformed JSON", SAMPLES["delivery_plain"], "fm_malformed", True),
        ("timeout", "8. Bedrock times out", SAMPLES["delivery_plain"], "fm_timeout", True),
        ("guardrail", "9. Guardrail service unavailable -> fail closed", SAMPLES["delivery_plain"],
         "guardrail_down", True),
        ("mldown", "10. ML endpoint unavailable -> manual triage queue", SAMPLES["billing_plain"], "ml_down", True),
    ]
    for sid, title, ticket, fault, with_key in scenarios:
        if args.only and sid not in args.only:
            continue
        status, body = call(args.base_url, ticket, key if with_key else None, fault)
        show(title, status, body)


if __name__ == "__main__":
    main()
