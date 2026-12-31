# Technical decision note: support ticket triage on AWS

**Workflow:** a ticket arrives, a SageMaker classifier routes it to a resolver queue, and a foundation model on Bedrock writes a summary, a handover note and a draft reply. A human agent approves the draft before it is sent.

## 1. Architecture decisions
- **Model:** TF-IDF and logistic regression. p95 latency is under 1 ms on CPU, the model is interpretable and cheap to serve, and it passes every threshold, so a transformer is not justified.
- **SageMaker Pipelines, Model Registry and serverless endpoint:** the gate is a native `ConditionStep` with lineage and metrics per version. The endpoint has no idle cost and accepts only IAM SigV4-signed calls.
- **Separation of duties:** `ml-pipeline.yml` only produces *candidates*. The separate `deploy-model.yml` deploys only **Approved** packages, staging first, and promotes the exact tested ARN to production behind a reviewer approval. CI uses GitHub OIDC, so no AWS keys are stored.
- **Single source of truth:** the gate (`gate.py` plus `evaluation_criteria.json`), the text normalisation and the inference handler are shared by the pipeline, the endpoint and the local tests. This prevents training/serving skew.
- **Foundation model:** a managed model on Amazon Bedrock (`BEDROCK_MODEL_ID`), called through the provider's Bedrock SDK client. Data stays in AWS and IAM handles authentication. Structured outputs (a JSON schema) constrain the response, and a refusal falls back to a second model (`BEDROCK_FALLBACK_MODEL_ID`).

## 2. Registration and release criteria
| Metric (held-out test set) | Threshold | Reason |
|---|---|---|
| Macro-F1 / accuracy | ≥ 0.85 / ≥ 0.85 | Imbalanced queues count equally; few manual re-routes |
| Minimum per-class recall | ≥ 0.75 | No resolver team is starved |
| **Fraud/security recall** | **≥ 0.90** | A missed fraud ticket is the costliest error |
| p95 latency | ≤ 50 ms | Routing is synchronous at intake |
| Change against the approved model | ≥ −0.02 macro-F1 | Never ship a regression |

Missing metrics, or fewer than 300 test samples, **fail closed**.

- **Pass:** registered as *PendingManualApproval*. A reviewer checks `evaluation.json` (including the confusion matrix) and sets *Approved*. Then: staging deployment, a smoke test (unsigned call returns 403, SigV4 call succeeds, served ARN matches, golden-set accuracy ≥ 0.85), and promotion.
- **Results:** v1 reached macro-F1 0.958 and fraud recall 0.936. A deliberately weak model reached macro-F1 0.667 and was **rejected and not registered**. This is checked in a local test (exit code 2) and in CI.

## 3. Foundation model safety controls
- **PII protection:** deterministic redaction runs *before* the call. It covers Luhn-checked card numbers, NIC numbers, phone numbers, email addresses, street addresses, account numbers, secrets and names. Values are replaced with typed placeholders (`[CARD_1]`), and the mapping never leaves the process. Amazon Comprehend (optional) and the Bedrock Guardrail PII filter add further layers. The ticket is passed as untrusted data inside `<ticket>` tags, injection phrases are flagged, and `PROMPT_ATTACK` input is blocked.
- **Output validation:** structured output, then a pydantic schema (enums, lengths, no extra fields), then business rules. Fraud tickets have a minimum urgency of "high", and if the FM disagrees with the router the ticket goes to human review rather than being re-routed.
- **Output guardrails:** local rules block credential requests (OTP, PIN, card number), promised refunds or outcomes, links outside the allowlist, system-prompt leaks and toxic language. They mask any PII, and a card number or secret blocks the output entirely. The Bedrock Guardrail then checks the output (denied topics, content filters, PII). Drafts always require agent approval.

## 4. Failure handling
Ticket intake never fails: the API returns HTTP 200 with `status` and `review_reasons`, never a stack trace.

- **Bedrock timeout, throttling or 5xx:** 45 s timeout and 2 retries with backoff, then a pre-approved template and human review. After 3 consecutive failures a **circuit breaker** skips the FM for 30 s.
- **Refusal:** fallback model, then the template. **Malformed or invalid output:** template.
- **Guardrail outage:** fail **closed**.
- **ML endpoint down:** the ticket goes to the `manual_triage` queue.
- **Audit logs** hold IDs, hashes and outcomes only.

## 5. Rollback: perform and verify
**Perform:** run `deploy-model.yml` with `model_package_arn` set to the previous *Approved* version (or `deploy/rollback.py --execute`). Optionally mark the faulty version *Rejected* so that "latest Approved" never resolves to it again. Model and endpoint configs are immutable per version, and `UpdateEndpoint` keeps the old version serving until the new one is healthy, so there is no downtime. Instance-backed endpoints can add blue/green deployment with CloudWatch-alarm auto-rollback.

**Verify:**

1. Endpoint → config → model → `ModelPackageName` equals the target ARN.
2. Every inference response reports the target `model_package_arn`.
3. Golden-set accuracy and latency meet the floor (`smoke_test.py --expected-arn`).
4. CloudWatch 5XX errors and `ModelLatency` stay normal.
5. The app's `routing.model_version` shows the rolled-back version.
