"""API-key authentication for the triage API.

Keys come from AWS Secrets Manager (TRIAGE_API_KEY_SECRET_ID, comma-separated
secret string) in cloud deployments, or from TRIAGE_API_KEYS for local runs.
If no key is configured the API refuses requests (fail closed) instead of
running unauthenticated. Comparison is constant-time.
"""

from __future__ import annotations

import hmac
from functools import lru_cache

from fastapi import Header, HTTPException, status

from .config import get_settings


@lru_cache(maxsize=1)
def _load_keys() -> tuple[str, ...]:
    s = get_settings()
    raw = s.api_keys_env
    if s.api_key_secret_id:
        import boto3

        raw = boto3.client("secretsmanager", region_name=s.aws_region).get_secret_value(
            SecretId=s.api_key_secret_id)["SecretString"]
    return tuple(k.strip() for k in raw.split(",") if len(k.strip()) >= 16)


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> str:
    keys = _load_keys()
    if not keys:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API authentication is not configured")
    if not x_api_key or not any(hmac.compare_digest(x_api_key.encode(), k.encode()) for k in keys):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key",
                            headers={"WWW-Authenticate": "ApiKey"})
    return "client"
