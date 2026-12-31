# Demonstration script (maximum 5 minutes)

The recording must show three things:
1. Authenticated inference against the **approved and deployed** ML model.
2. A successful foundation model integration.
3. At least one safety or failure-handling scenario.

Everything else is linked from [EVIDENCE.md](EVIDENCE.md).

## Before you record (not part of the 5 minutes)
1. Complete the cloud setup in the [README](../README.md#5-cloud-deployment-aws). Model **v1 must be Approved** and deployed to `support-triage-staging` by the `deploy-model.yml` workflow.
2. **Warm up the serverless endpoint**, because the first call after idle has a cold start: `make smoke`.
3. In terminal A, start the API against the cloud services:
   ```bash
   export $(grep -v '^#' .env | xargs)   # ML_BACKEND=sagemaker FM_PROVIDER=bedrock BEDROCK_GUARDRAIL_ID=... ENABLE_FAULT_INJECTION=true
   make run
   ```
4. Open these browser tabs:
   - The architecture diagram.
   - SageMaker Studio → Pipelines → the successful execution graph.
   - Model registry → `support-triage-ticket-router`.
   - GitHub Actions → the successful **Deploy model** run.
5. Use a large terminal font. Set `NO_COLOR` if your recorder handles ANSI colours badly.

## Timeline

| Time | Show on screen | Say (roughly) |
|---|---|---|
| **0:00–0:25** | `docs/architecture.png` | "This prototype triages support tickets for a retail and payments company. A custom classifier on SageMaker routes each ticket to a resolver team, and a foundation model on Bedrock writes a summary and a draft reply. The FM only ever sees redacted text, and a human approves every reply." |
| **0:25–1:10** | Studio pipeline graph, then the registry version with metrics and **Approved**, then the GitHub *Deploy model* run | "The pipeline preprocesses, trains, evaluates and then hits an evaluation gate. Only models that pass are registered, and only as *pending approval*. I approved v1 after checking macro-F1 0.96 and fraud recall 0.94. Deployment is a separate workflow that refuses anything not Approved, deploys to staging and runs a smoke test." |
| **1:10–2:00** | Terminal B: `cd deploy && python smoke_test.py --endpoint-name support-triage-staging --expected-arn <v1 ARN>` | "First, an unsigned request is rejected with 403. A SigV4-signed call succeeds, and the endpoint reports model package v1, which matches both the ARN I approved and the endpoint configuration. Golden-set accuracy is above the floor." |
| **2:00–3:00** | Terminal B: `python scripts/demo.py --only auth pii billing` | "Calling the triage API without an API key gets 401. With a key, the fraud ticket is routed to *fraud_security* by the deployed model. The card number, NIC, phone, email and name are replaced with placeholders **before** the Bedrock call. The foundation model returns schema-validated JSON: a summary, urgency, a handover note and a draft that never asks for credentials." Point at the `model=` field (the Bedrock model ID) and `pii_redacted_before_fm`. |
| **3:00–4:15** | `python scripts/demo.py --only injection unsafe timeout mldown` | "Here is a prompt-injection ticket: it is flagged and sent for human review. Next I simulate the model producing an unsafe reply that asks for an OTP, promises a refund and includes a phishing link. The output guardrails block it and the agent gets a pre-approved template. If Bedrock times out, the ticket is still routed and the agent gets the fallback. If the ML endpoint is down, the ticket goes to manual triage. Nothing fails and nothing unsafe gets through." |
| **4:15–4:45** | `make gate-fail-test`, then `cd deploy && python rollback.py --endpoint-name support-triage-staging` (dry run) | "Locally, a deliberately weak model scores macro-F1 0.67. The gate rejects it and nothing is registered. Rollback means redeploying the previous Approved ARN through the same workflow, then verifying the served ARN, the response version and the golden-set accuracy." |
| **4:45–5:00** | EVIDENCE.md | "Evidence for the remaining criteria is linked here. All resources were deleted afterwards with `make cleanup`." |

## If Bedrock or SageMaker access is not available at recording time
Run the API with `ML_BACKEND=local FM_PROVIDER=mock`. The whole safety pipeline is identical; only the endpoint and model calls are replaced.

**State this clearly in the recording.** The assessment requires real authenticated inference and a real FM call, so record those segments once access is in place.

## After recording
Run `make cleanup`, then delete the CloudFormation stack (see the README). Upload the video (unlisted YouTube, OneDrive or Google Drive) and paste the link into the README "Evidence" section.
