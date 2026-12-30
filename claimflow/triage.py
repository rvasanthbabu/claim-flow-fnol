"""Deterministic triage rules. The LLM never decides the queue: this module does."""
from datetime import date

from claimflow import config


def route_claim(claim: dict, policy: dict) -> dict:
    sev, cost, conf = claim.get("severity"), claim.get("est_cost"), claim.get("confidence")
    flags, reasons = [], []

    if sev is None:
        flags.append("no_photo_assessment")
        reasons.append("no usable photo assessment")
    elif (conf or 0) < config.MIN_CONFIDENCE:
        return {"queue": "HUMAN_REVIEW", "flags": ["low_confidence"],
                "reasons": [f"photo assessment confidence {conf} below {config.MIN_CONFIDENCE}"]}

    try:
        days = (date.fromisoformat(claim["loss_date"]) - date.fromisoformat(policy["start_date"])).days
        if days < config.EARLY_CLAIM_DAYS:
            flags.append("early_claim")
            reasons.append(f"loss within {config.EARLY_CLAIM_DAYS} days of policy start")
    except (KeyError, ValueError):
        pass

    senior = []
    if claim.get("injury"):
        senior.append("injury reported")
    if sev is not None and sev >= config.SENIOR_MIN_SEVERITY:
        senior.append(f"severity {sev} >= {config.SENIOR_MIN_SEVERITY}")
    if cost is not None and cost >= config.SENIOR_MIN_COST:
        senior.append(f"estimate ${cost:,.0f} >= ${config.SENIOR_MIN_COST:,.0f}")
    if cost is not None and cost > policy["coverage_limit"]:
        senior.append(f"estimate exceeds coverage limit ${policy['coverage_limit']:,.0f}")
    if senior:
        return {"queue": "SENIOR_ADJUSTER", "flags": flags, "reasons": senior}

    if flags:
        return {"queue": "STANDARD_ADJUSTER", "flags": flags, "reasons": reasons}
    if sev <= config.FAST_TRACK_MAX_SEVERITY and cost < config.FAST_TRACK_MAX_COST:
        return {"queue": "FAST_TRACK", "flags": [],
                "reasons": [f"severity {sev} and estimate ${cost:,.0f} within fast-track limits"]}
    return {"queue": "STANDARD_ADJUSTER", "flags": [], "reasons": ["outside fast-track limits"]}
