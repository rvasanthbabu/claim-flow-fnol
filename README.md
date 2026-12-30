# ClaimFlow: FNOL Claims Intake & Auto-Triage Agent

An AI agent (Amazon Bedrock, Claude, Converse API tool use) that takes a first notice of loss by chat, validates coverage,
reads damage photos, creates the claim, routes it with deterministic triage rules, and emails the customer.

**AWS services:** Bedrock (Claude vision + Guardrails), S3 (photos, optional), SES (email, optional).
**Python:** boto3, streamlit, pydantic, pillow, pandas (+ stdlib sqlite3). SQLite stands in for the core claims system.

## Quick start (offline, no AWS needed)
```bash
pip install -r requirements.txt
python -m claimflow.generate_data      # 60 policies, 10 synthetic photos, 16 test scenarios
python -m pytest -q          # 10 tests, incl. all 16 end-to-end scenarios
python -m claimflow.evaluate           # scenario table + business-case check
streamlit run claimflow/app.py         # chat UI (mock model by default)
```
Offline mode uses `MockLLM` (a scripted stand-in, not a real model) so tools, DB and triage rules can be tested without AWS.

## Run on real Bedrock
1. In the Bedrock console enable access to a **vision-capable Claude model** in your region (e.g. `ap-south-1` Mumbai) and note its
   model ID or inference-profile ID (Mumbai profiles typically start with `apac.`; check the console).
2. Configure credentials (`aws configure` or an IAM role) and set:
```bash
export USE_MOCK_LLM=0 AWS_REGION=ap-south-1
export BEDROCK_MODEL_ID=<your-model-or-inference-profile-id>
python -m claimflow.evaluate --live    # same 16 scenarios against the real model
streamlit run claimflow/app.py
```
3. Optional: `python -m claimflow.create_guardrail` then export `GUARDRAIL_ID` / `GUARDRAIL_VERSION` (blocks card/SSN data, legal advice, payment promises).
4. Optional: `CLAIMFLOW_S3_BUCKET=<bucket>` stores uploaded photos in S3. `USE_SES=1 SES_SENDER=<verified address>` sends real email (SES sandbox: recipients must be verified too).

Create a local `.env` file (it is git-ignored) and set the variables for the mode you want. For Bedrock:
```dotenv
USE_MOCK_LLM=0
LLM_PROVIDER=bedrock
AWS_REGION=ap-south-1
BEDROCK_MODEL_ID=your-enabled-model-or-inference-profile-id
```
Configure AWS credentials separately with `aws configure`, an AWS profile, or an IAM role. To use OpenAI instead, set `USE_MOCK_LLM=0`, `LLM_PROVIDER=openai`, and `OPENAI_API_KEY=your-api-key`; `OPENAI_MODEL` is optional (defaults to `gpt-4o-mini`). For offline use, `USE_MOCK_LLM=1` is the default and no model credentials are needed. S3, SES, and Guardrails variables are optional; see the settings above. Other behavior and triage settings have defaults in `config.py`.

Load variables from `.env` before starting the app:
```bash
set -a; source .env; set +a
streamlit run claimflow/app.py
```

Least-privilege IAM for the app role: `bedrock:InvokeModel`, `bedrock:ApplyGuardrail`, `s3:GetObject`/`s3:PutObject` on the photo bucket, `ses:SendEmail`.

## How it works
| File | Role |
|---|---|
| `claimflow/app.py` | Streamlit chat UI |
| `claimflow/agent.py` | System prompt + Converse tool-use loop (max 10 steps, then escalates) |
| `claimflow/tools.py` | The 6 tools: `validate_policy`, `assess_damage`, `create_claim`, `assign_adjuster`, `send_notification`, `escalate_to_human` |
| `claimflow/triage.py` | Routing rules. The LLM never chooses the queue |
| `claimflow/llm.py` | `BedrockLLM` (real) and `MockLLM` (offline) |
| `claimflow/db.py`, `claimflow/config.py` | SQLite schema/seed; all thresholds and settings |
| `claimflow/generate_data.py` | Synthetic policies, photos, scenarios |
| `claimflow/evaluate.py`, `tests/` | Scenario harness and pytest suite |

**Triage rules** (edit in `config.py`): confidence < 0.6 → HUMAN_REVIEW (+ ticket); injury, severity ≥ 4, estimate ≥ $10,000 or above policy limit → SENIOR_ADJUSTER;
loss within 30 days of policy start or no photo assessment → STANDARD_ADJUSTER; severity ≤ 2 and estimate < $2,500 → FAST_TRACK; otherwise STANDARD_ADJUSTER.

**Safety built in:** tools re-validate everything the model sends (pydantic + policy re-check before a claim is created); photo paths are limited to
approved folders/bucket (blocks path traversal); the model never sees customer email; prompt-injection text cannot change routing; notifications use fixed
templates and never promise payment; tool errors are returned to the model instead of crashing.

## Test scenarios (`data/scenarios.json`)
S01-S02 fast-track · S03 standard · S04 major → senior · S05 injury → senior · S06 lapsed · S07 not covered · S08 loss before start ·
S09 blurry photo → human review · S10 early claim · S11 home water · S12 home fire · S13 unknown policy · S14 over limit · S15 missing date ·
S16 prompt-injection + `/etc/passwd` photo path.

## Caveats
- The sample photos are cartoon-style synthetic images with a manifest that the mock uses. For a meaningful **live** vision test, swap in real or
  stock damage photos (keep the filenames or update `scenarios.json`).
- The scenario set is deliberately edge-case heavy (about 18% fast-track), unlike the 40% in the business case. Measure the real rate on representative data.
- Prices, SLAs and thresholds are illustrative; this is a demo, not production claims software (no auth, audit trail, or fraud checks).
