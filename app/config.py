"""Runtime configuration, read from environment variables only (no secrets in code).

See .env.example for every variable. Secrets (API keys) are read from AWS
Secrets Manager in cloud mode, or from an environment variable for local runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    aws_region: str = field(default_factory=lambda: os.environ.get("AWS_REGION", "us-east-1"))

    # Custom ML model
    ml_backend: str = field(default_factory=lambda: os.environ.get("ML_BACKEND", "local"))  # local | sagemaker
    endpoint_name: str = field(default_factory=lambda: os.environ.get("ENDPOINT_NAME", "support-triage-staging"))
    local_model_dir: str = field(default_factory=lambda: os.environ.get("LOCAL_MODEL_DIR", ""))
    ml_timeout_s: float = field(default_factory=lambda: float(os.environ.get("ML_TIMEOUT_S", "20")))

    # Foundation model
    fm_provider: str = field(default_factory=lambda: os.environ.get("FM_PROVIDER", "mock"))  # mock | bedrock
    bedrock_model_id: str = field(default_factory=lambda: os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-opus-5-5"))
    bedrock_fallback_model_id: str = field(
        default_factory=lambda: os.environ.get("BEDROCK_FALLBACK_MODEL_ID", "anthropic.claude-opus-4-8"))
    fm_effort: str = field(default_factory=lambda: os.environ.get("FM_EFFORT", "medium"))
    fm_timeout_s: float = field(default_factory=lambda: float(os.environ.get("FM_TIMEOUT_S", "45")))
    fm_max_retries: int = field(default_factory=lambda: int(os.environ.get("FM_MAX_RETRIES", "2")))

    # Guardrails
    guardrail_id: str = field(default_factory=lambda: os.environ.get("BEDROCK_GUARDRAIL_ID", ""))
    guardrail_version: str = field(default_factory=lambda: os.environ.get("BEDROCK_GUARDRAIL_VERSION", "DRAFT"))
    use_comprehend_pii: bool = field(default_factory=lambda: _bool("USE_COMPREHEND_PII"))
    allowed_link_domains: tuple = field(default_factory=lambda: tuple(
        d.strip() for d in os.environ.get("ALLOWED_LINK_DOMAINS", "support.example.com,help.example.com").split(",")
        if d.strip()))

    # Resilience
    breaker_failure_threshold: int = field(default_factory=lambda: int(os.environ.get("BREAKER_FAILURES", "3")))
    breaker_reset_s: float = field(default_factory=lambda: float(os.environ.get("BREAKER_RESET_S", "30")))

    # API security
    api_keys_env: str = field(default_factory=lambda: os.environ.get("TRIAGE_API_KEYS", ""))
    api_key_secret_id: str = field(default_factory=lambda: os.environ.get("TRIAGE_API_KEY_SECRET_ID", ""))
    enable_fault_injection: bool = field(default_factory=lambda: _bool("ENABLE_FAULT_INJECTION"))


def get_settings() -> Settings:
    return Settings()
