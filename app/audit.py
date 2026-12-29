"""Structured audit logging (JSON lines to stdout -> CloudWatch Logs when containerised).

Only metadata is logged: ids, a truncated hash of the ticket body, routing and
safety outcomes, counts of redacted PII types. Raw ticket text, PII values and
model outputs are never written to logs.
"""

from __future__ import annotations

import json
import logging
import time

_log = logging.getLogger("triage.audit")
if not _log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(message)s"))
    _log.addHandler(_h)
    _log.setLevel(logging.INFO)
    _log.propagate = False


def audit(event: dict) -> None:
    event = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event}
    _log.info(json.dumps(event, default=str))
