"""The six tools the agent can call. Business rules and safety checks live here, not in the prompt."""
import base64
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Optional

import boto3
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from claimflow import config, db, triage

LossType = Literal["collision", "comprehensive", "glass", "theft", "fire", "water_damage", "storm", "liability"]


class ClaimInput(BaseModel):
    """Schema the agent's create_claim arguments must satisfy."""
    policy_id: str
    loss_type: LossType
    loss_date: date
    location: str = ""
    description: str = Field(min_length=config.DESCRIPTION_MIN_LENGTH, max_length=config.DESCRIPTION_MAX_LENGTH)
    injury: bool = False
    severity: Optional[int] = Field(default=None, ge=config.SEVERITY_MIN, le=config.SEVERITY_MAX)
    est_cost: Optional[float] = Field(default=None, ge=0)
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    photo_ref: Optional[str] = None


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _next_id(conn, table: str, prefix: str, start: int) -> str:
    """Build a sequential, human-readable ID such as CLM-100001 or ESC-1001."""
    count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return f"{prefix}-{start + count}"


# --------------------------------------------------------------------- 1
def validate_policy(policy_id: str, loss_type: str, loss_date: str) -> dict:
    with db.session() as conn:
        row = conn.execute("SELECT * FROM policies WHERE policy_id=?", (policy_id.strip().upper(),)).fetchone()
    if not row:
        return {"valid": False, "reason": "Policy not found."}
    p = dict(row)
    ld = date.fromisoformat(loss_date)
    if p["status"] != "active":
        return {"valid": False, "reason": f"Policy is {p['status']}."}
    if ld < date.fromisoformat(p["start_date"]):
        return {"valid": False, "reason": "Loss date is before the policy start date."}
    if ld > date.fromisoformat(p["end_date"]):
        return {"valid": False, "reason": "Loss date is after the policy end date."}
    covered = p["coverage_types"].split(",")
    if loss_type not in covered:
        return {"valid": False, "reason": f"Loss type '{loss_type}' is not covered. Covered: {', '.join(covered)}."}
    # No email/PII is returned to the model.
    return {"valid": True, "holder_name": p["holder_name"], "product": p["product"],
            "deductible": p["deductible"], "coverage_limit": p["coverage_limit"]}


# --------------------------------------------------------------------- 2
VISION_SYSTEM = (
    "You are an insurance damage assessor. Look at the photo and respond with ONLY a JSON object: "
    f'{{"severity": {config.SEVERITY_MIN}-{config.SEVERITY_MAX}, "est_cost_usd": number, "confidence": 0-1, '
    '"summary": "one sentence"}. '
    "Severity 1=cosmetic, 2=minor repair, 3=moderate, 4=major, 5=total loss or structural. "
    "Lower confidence if the photo is blurry, dark, off-topic or does not match the claimed loss."
)


def _load_image(ref: str):
    """Return (bytes, format). Only approved local folders or the configured S3 bucket are readable."""
    if ref.startswith("s3://"):
        bucket, _, key = ref[5:].partition("/")
        if not config.S3_BUCKET or bucket != config.S3_BUCKET:
            raise ValueError("S3 bucket not allowed.")
        data = boto3.client("s3", region_name=config.AWS_REGION).get_object(Bucket=bucket, Key=key)["Body"].read()
        suffix = key.rsplit(".", 1)[-1].lower()
    else:
        path = Path(ref).resolve()
        roots = [config.PHOTO_DIR.resolve(), config.UPLOAD_DIR.resolve()]
        if not any(r == path.parent or r in path.parents for r in roots):
            raise ValueError("Photo path not allowed.")
        if path.suffix.lower() not in config.ALLOWED_PHOTO_SUFFIXES:
            raise ValueError("Unsupported image type.")
        data, suffix = path.read_bytes(), path.suffix.lower().lstrip(".")
    if len(data) > config.MAX_PHOTO_BYTES:
        raise ValueError(f"Image too large (max {config.MAX_PHOTO_BYTES / 1_000_000:.1f} MB).")
    return data, ("png" if suffix == "png" else "jpeg")


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("Vision model returned no JSON.")
    return json.loads(m.group(0))


def _bedrock_assess(data: bytes, fmt: str, loss_type: str) -> dict:
    client = boto3.client("bedrock-runtime", region_name=config.AWS_REGION)
    resp = client.converse(
        modelId=config.VISION_MODEL_ID,
        system=[{"text": VISION_SYSTEM}],
        messages=[{"role": "user", "content": [
            {"image": {"format": fmt, "source": {"bytes": data}}},
            {"text": f"Claimed loss type: {loss_type}. Assess the visible damage."}]}],
        inferenceConfig={"maxTokens": config.VISION_MAX_TOKENS, "temperature": config.VISION_TEMPERATURE},
    )
    return _extract_json(resp["output"]["message"]["content"][0]["text"])


def _openai_assess(data: bytes, fmt: str, loss_type: str) -> dict:
    if not config.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not set.")
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    b64 = base64.b64encode(data).decode("ascii")
    resp = client.chat.completions.create(
        model=config.OPENAI_VISION_MODEL,
        messages=[{"role": "system", "content": VISION_SYSTEM},
                  {"role": "user", "content": [
                      {"type": "text", "text": f"Claimed loss type: {loss_type}. Assess the visible damage."},
                      {"type": "image_url", "image_url": {"url": f"data:image/{fmt};base64,{b64}"}}]}],
        max_tokens=config.VISION_MAX_TOKENS, temperature=config.VISION_TEMPERATURE,
    )
    return _extract_json(resp.choices[0].message.content)


def _mock_assess(ref: str) -> dict:
    manifest = json.loads((config.PHOTO_DIR / "manifest.json").read_text())
    m = manifest.get(Path(ref).name)
    if not m:  # unknown photo: behave like an unsure model
        return {"severity": 3, "est_cost_usd": 3000, "confidence": 0.5, "summary": "Unrecognised photo."}
    return {"severity": m["severity"], "est_cost_usd": m["est_cost"], "confidence": m["confidence"],
            "summary": m["summary"]}


def assess_damage(photo_ref: str, loss_type: str = "collision") -> dict:
    data, fmt = _load_image(photo_ref)  # safety checks run in mock mode too
    if config.USE_MOCK_LLM:
        raw = _mock_assess(photo_ref)
    elif config.LLM_PROVIDER == "openai":
        raw = _openai_assess(data, fmt, loss_type)
    else:
        raw = _bedrock_assess(data, fmt, loss_type)
    return {"severity": max(config.SEVERITY_MIN, min(config.SEVERITY_MAX, int(raw["severity"]))),
            "est_cost": max(0.0, float(raw["est_cost_usd"])),
            "confidence": max(0.0, min(1.0, float(raw["confidence"]))),
            "summary": str(raw.get("summary", ""))[:200]}


# --------------------------------------------------------------------- 3
def create_claim(**kwargs) -> dict:
    c = ClaimInput(**kwargs)
    v = validate_policy(c.policy_id, c.loss_type, c.loss_date.isoformat())  # defence in depth
    if not v["valid"]:
        return {"error": f"Cannot create claim: {v['reason']}"}
    with db.session() as conn:
        cid = _next_id(conn, "claims", config.CLAIM_ID_PREFIX, config.CLAIM_ID_START)
        conn.execute(
            "INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (cid, c.policy_id.strip().upper(), c.loss_type, c.loss_date.isoformat(), c.location, c.description,
             int(c.injury), c.severity, c.est_cost, c.confidence, c.photo_ref, None, "submitted", "[]", _now()))
    return {"claim_id": cid, "status": "submitted"}


# --------------------------------------------------------------------- 4
def assign_adjuster(claim_id: str) -> dict:
    with db.session() as conn:
        row = conn.execute("SELECT * FROM claims WHERE claim_id=?", (claim_id,)).fetchone()
        if not row:
            return {"error": "Claim not found."}
        claim = dict(row)
        policy = dict(conn.execute("SELECT * FROM policies WHERE policy_id=?", (claim["policy_id"],)).fetchone())
        r = triage.route_claim(claim, policy)
        status = "fast_tracked" if r["queue"] == "FAST_TRACK" else "awaiting_review"
        conn.execute("UPDATE claims SET queue=?, status=?, flags=? WHERE claim_id=?",
                     (r["queue"], status, json.dumps(r["flags"]), claim_id))
    if r["queue"] == "HUMAN_REVIEW":
        escalate_to_human("; ".join(r["reasons"]), claim["policy_id"], claim_id)
    return {"claim_id": claim_id, "queue": r["queue"], "fast_track": r["queue"] == "FAST_TRACK",
            "reasons": r["reasons"], "flags": r["flags"]}


# --------------------------------------------------------------------- 5
_LINES = {
    "FAST_TRACK": "your claim {cid} qualifies for fast-track handling. Expect an update within {sla} hours.",
    "STANDARD_ADJUSTER": "your claim {cid} has been assigned to an adjuster, who will contact you within {sla} hours.",
    "SENIOR_ADJUSTER": "your claim {cid} has been assigned to a senior adjuster, who will contact you within {sla} hours.",
    "HUMAN_REVIEW": "your claim {cid} has been sent to a claims specialist for review. You will hear from us within {sla} hours.",
}


def send_notification(claim_id: str) -> dict:
    with db.session() as conn:
        row = conn.execute(
            "SELECT c.claim_id, c.queue, p.email, p.holder_name FROM claims c "
            "JOIN policies p ON p.policy_id=c.policy_id WHERE c.claim_id=?", (claim_id,)).fetchone()
    if not row:
        return {"error": "Claim not found."}
    if not row["queue"]:
        return {"error": "Claim has not been assigned yet. Call assign_adjuster first."}
    subject = f"Claim {claim_id} received"
    line = _LINES[row["queue"]].format(cid=claim_id, sla=config.SLA_HOURS[row["queue"]])
    body = (f"Dear {row['holder_name']},\n\nThank you for reporting your loss. We confirm {line}\n\n"
            "This message confirms receipt only. It is not a coverage decision or a payment guarantee.\n\n"
            "ClaimFlow Claims Team")
    mode = "outbox"
    if config.USE_SES:
        try:
            boto3.client("ses", region_name=config.AWS_REGION).send_email(
                Source=config.SES_SENDER, Destination={"ToAddresses": [row["email"]]},
                Message={"Subject": {"Data": subject}, "Body": {"Text": {"Data": body}}})
            mode = "ses"
        except Exception as e:  # keep the claim flow alive; the failure is recorded
            mode = f"ses_failed: {type(e).__name__}"
    with db.session() as conn:
        conn.execute("INSERT INTO notifications (claim_id,to_email,subject,body,mode,sent_at) VALUES (?,?,?,?,?,?)",
                     (claim_id, row["email"], subject, body, mode, _now()))
    return {"sent": not mode.startswith("ses_failed"), "mode": mode}


# --------------------------------------------------------------------- 6
def escalate_to_human(reason: str, policy_id: str = "", claim_id: str = "") -> dict:
    with db.session() as conn:
        tid = _next_id(conn, "escalations", config.ESCALATION_ID_PREFIX, config.ESCALATION_ID_START)
        conn.execute("INSERT INTO escalations VALUES (?,?,?,?,?)", (tid, claim_id, policy_id, reason[:500], _now()))
    return {"ticket_id": tid, "status": "queued_for_human"}


# ------------------------------------------------------------- registry
REGISTRY = {f.__name__: f for f in (validate_policy, assess_damage, create_claim,
                                    assign_adjuster, send_notification, escalate_to_human)}


def dispatch(name: str, args: dict) -> dict:
    """Run a tool; any failure becomes an {'error': ...} result the model can react to."""
    fn = REGISTRY.get(name)
    if not fn:
        return {"error": f"Unknown tool '{name}'."}
    try:
        return fn(**(args or {}))
    except ValidationError as e:
        return {"error": "Invalid input: " + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())}
    except (ValueError, TypeError, KeyError, OSError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


def _spec(name, desc, props, required):
    return {"toolSpec": {"name": name, "description": desc,
                         "inputSchema": {"json": {"type": "object", "properties": props, "required": required}}}}


_S = {"type": "string"}
_LT = {"type": "string", "enum": list(LossType.__args__)}
TOOL_SPECS = [
    _spec("validate_policy", "Check the policy is active, the loss date is within the policy term and the loss type is covered.",
          {"policy_id": _S, "loss_type": _LT, "loss_date": {"type": "string", "description": "YYYY-MM-DD"}},
          ["policy_id", "loss_type", "loss_date"]),
    _spec("assess_damage", "Analyse an attached damage photo. Returns severity 1-5, estimated repair cost (USD) and confidence.",
          {"photo_ref": {"type": "string", "description": "The exact path or s3:// URI from the attachment note"},
           "loss_type": _LT}, ["photo_ref"]),
    _spec("create_claim", "Create the claim record. Only call after validate_policy returned valid=true.",
          {"policy_id": _S, "loss_type": _LT, "loss_date": _S, "location": _S,
           "description": {"type": "string", "description": "Short factual summary of the loss"},
           "injury": {"type": "boolean"}, "severity": {"type": "integer"}, "est_cost": {"type": "number"},
           "confidence": {"type": "number"}, "photo_ref": _S},
          ["policy_id", "loss_type", "loss_date", "description"]),
    _spec("assign_adjuster", "Route the claim with the company triage rules (fast-track, adjuster, senior or human review).",
          {"claim_id": _S}, ["claim_id"]),
    _spec("send_notification", "Email the policyholder a confirmation. Call after assign_adjuster.",
          {"claim_id": _S}, ["claim_id"]),
    _spec("escalate_to_human", "Hand the case to a human agent (unclear situation, customer request, distress, dispute).",
          {"reason": _S, "policy_id": _S, "claim_id": _S}, ["reason"]),
]
