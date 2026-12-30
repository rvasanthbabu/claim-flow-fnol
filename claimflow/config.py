"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PHOTO_DIR = DATA_DIR / "photos"
UPLOAD_DIR = ROOT / "uploads"
DB_PATH = Path(os.getenv("CLAIMFLOW_DB", DATA_DIR / "claimflow.db"))

# ---- AWS ---------------------------------------------------------------
# Credentials are NOT read here. Set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY /
# AWS_SESSION_TOKEN (or AWS_PROFILE) as environment variables before running;
# boto3.client(...) picks them up automatically via its default credential chain.
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
# Use a vision-capable Claude model (or inference profile ID) enabled in YOUR account/region.
MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-haiku-4-5-20251001-v1:0")
VISION_MODEL_ID = os.getenv("VISION_MODEL_ID", MODEL_ID)
GUARDRAIL_ID = os.getenv("GUARDRAIL_ID", "")
GUARDRAIL_VERSION = os.getenv("GUARDRAIL_VERSION", "DRAFT")
S3_BUCKET = os.getenv("CLAIMFLOW_S3_BUCKET", "claimsflow-s3-bucket")
USE_SES = os.getenv("USE_SES", "0") == "1"
SES_SENDER = os.getenv("SES_SENDER", "claims@example.com")  # must be SES-verified

# ---- OpenAI (direct API, bypasses Bedrock entirely) ---------------------
# Set LLM_PROVIDER=openai and OPENAI_API_KEY to use the OpenAI Chat Completions
# API instead of Amazon Bedrock. Ignored while USE_MOCK_LLM=1.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "bedrock")  # "bedrock" or "openai"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", OPENAI_MODEL)

# ---- Mock / offline mode ------------------------------------------------
# Scripted MockLLM stand-in (see llm.py) so the app, tests and evaluate.py can
# run end to end with no AWS/OpenAI access. Set 0 to use a real model.
USE_MOCK_LLM = os.getenv("USE_MOCK_LLM", "1") == "1"

# ---- Agent loop -----------------------------------------------------------
MAX_STEPS = int(os.getenv("MAX_STEPS", "10"))  # tool-use turns before the agent gives up and escalates

# ---- Triage thresholds (edit here to change routing; see README "Triage rules") --
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.6"))  # below this, photo assessment -> HUMAN_REVIEW
EARLY_CLAIM_DAYS = int(os.getenv("EARLY_CLAIM_DAYS", "30"))  # loss within this many days of policy start is flagged
SENIOR_MIN_SEVERITY = int(os.getenv("SENIOR_MIN_SEVERITY", "4"))  # severity at/above this -> SENIOR_ADJUSTER
SENIOR_MIN_COST = float(os.getenv("SENIOR_MIN_COST", "10000"))  # estimate at/above this -> SENIOR_ADJUSTER
FAST_TRACK_MAX_SEVERITY = int(os.getenv("FAST_TRACK_MAX_SEVERITY", "2"))  # severity at/below this may fast-track
FAST_TRACK_MAX_COST = float(os.getenv("FAST_TRACK_MAX_COST", "2500"))  # estimate below this may fast-track

# ---- Notification SLAs (hours), keyed by triage queue ---------------------
SLA_HOURS = {
    "FAST_TRACK": 4,
    "STANDARD_ADJUSTER": 24,
    "SENIOR_ADJUSTER": 48,
    "HUMAN_REVIEW": 72,
}

# ---- Damage assessment ----------------------------------------------------
SEVERITY_MIN = 1  # 1 = cosmetic
SEVERITY_MAX = 5  # 5 = total loss or structural
MAX_PHOTO_BYTES = 3_500_000  # 3.5 MB upload limit
ALLOWED_PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png")
VISION_MAX_TOKENS = 400
VISION_TEMPERATURE = 0

# ---- Claim input validation -------------------------------------------
DESCRIPTION_MIN_LENGTH = 5
DESCRIPTION_MAX_LENGTH = 1000

# ---- LLM conversation parameters (agent chat turns) ------------------------
CONVERSE_MAX_TOKENS = 1024
CONVERSE_TEMPERATURE = 0

# ---- Sequential, human-readable ID formats --------------------------------
CLAIM_ID_PREFIX = "CLM"
CLAIM_ID_START = 100001
ESCALATION_ID_PREFIX = "ESC"
ESCALATION_ID_START = 1001

# ---- Business-case reporting (evaluate.py) -- illustrative, not tested -----
BASELINE_MIN_PER_CLAIM = 20  # manual FNOL intake time without the agent
REVIEW_MIN_PER_CLAIM = 5  # time to review/confirm a fast-tracked claim