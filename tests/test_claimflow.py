import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import config
import db
import evaluate
import tools
import triage


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(config, "USE_MOCK_LLM", True)
    db.init_db(reset=True)


POLICY = {"start_date": "2020-01-01", "coverage_limit": 30000}


def claim(**kw):
    base = dict(severity=1, est_cost=500, confidence=0.9, injury=False, loss_date="2024-06-01")
    return {**base, **kw}


def test_all_scenarios_pass():
    results = evaluate.run_all()
    assert [r["id"] for r in results if not r["passed"]] == []


def test_fast_track_boundary():
    assert triage.route_claim(claim(), POLICY)["queue"] == "FAST_TRACK"
    assert triage.route_claim(claim(est_cost=2500), POLICY)["queue"] == "STANDARD_ADJUSTER"
    assert triage.route_claim(claim(severity=3), POLICY)["queue"] == "STANDARD_ADJUSTER"


def test_injury_and_high_cost_go_senior():
    assert triage.route_claim(claim(injury=True), POLICY)["queue"] == "SENIOR_ADJUSTER"
    assert triage.route_claim(claim(est_cost=10000, severity=3), POLICY)["queue"] == "SENIOR_ADJUSTER"


def test_low_confidence_goes_to_human():
    assert triage.route_claim(claim(confidence=0.59), POLICY)["queue"] == "HUMAN_REVIEW"


def test_missing_photo_never_fast_tracks():
    r = triage.route_claim(claim(severity=None, est_cost=None, confidence=None), POLICY)
    assert r["queue"] == "STANDARD_ADJUSTER" and "no_photo_assessment" in r["flags"]


def test_photo_outside_allowed_folders_is_rejected():
    out = tools.dispatch("assess_damage", {"photo_ref": "/etc/passwd"})
    assert "error" in out and "not allowed" in out["error"]
    out = tools.dispatch("assess_damage", {"photo_ref": str(config.PHOTO_DIR / ".." / "policies.json")})
    assert "error" in out


def test_create_claim_refuses_lapsed_policy():
    out = tools.dispatch("create_claim", {"policy_id": "POL-1002", "loss_type": "collision",
                                          "loss_date": "2026-01-01", "description": "test collision"})
    assert "error" in out


def test_invalid_tool_input_returns_error_not_exception():
    out = tools.dispatch("create_claim", {"policy_id": "POL-1001", "loss_type": "meteor",
                                          "loss_date": "2026-01-01", "description": "x"})
    assert "error" in out
    assert "error" in tools.dispatch("nope", {})


def test_assign_requires_existing_claim_and_notify_requires_assignment():
    assert "error" in tools.dispatch("assign_adjuster", {"claim_id": "CLM-0"})
    cid = tools.create_claim(policy_id="POL-1001", loss_type="collision", loss_date=date.today().isoformat(),
                             description="minor bump")["claim_id"]
    assert "error" in tools.dispatch("send_notification", {"claim_id": cid})


def test_bedrock_backend_with_fake_client(monkeypatch):
    """Exercise BedrockLLM + the live vision path against a stubbed boto3 client (no AWS needed)."""
    import json, boto3
    from agent import ClaimAgent
    from llm import BedrockLLM

    calls = []

    class Fake:
        def converse(self, **kw):
            import copy
            calls.append(copy.deepcopy(kw))
            if "image" in json.dumps(kw["messages"], default=str)[:400] and kw.get("system", [{}])[0].get("text", "").startswith("You are an insurance damage"):
                text = '```json\n{"severity": 2, "est_cost_usd": 900, "confidence": 0.9, "summary": "dent"}\n```'
                return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}}, "stopReason": "end_turn"}
            if len(calls) == 1:
                msg = {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "validate_policy",
                       "input": {"policy_id": "POL-1001", "loss_type": "collision", "loss_date": date.today().isoformat()}}}]}
                return {"output": {"message": msg}, "stopReason": "tool_use"}
            return {"output": {"message": {"role": "assistant", "content": [{"text": "All set."}]}}, "stopReason": "end_turn"}

    monkeypatch.setattr(boto3, "client", lambda *a, **k: Fake())
    monkeypatch.setattr(config, "GUARDRAIL_ID", "gr-123")
    reply, trace = ClaimAgent(BedrockLLM()).chat([], "My car was hit. POL-1001")
    assert reply == "All set." and trace[0]["output"]["valid"] is True
    assert calls[0]["guardrailConfig"]["guardrailIdentifier"] == "gr-123"
    assert calls[1]["messages"][-1]["content"][0]["toolResult"]["toolUseId"] == "t1"

    monkeypatch.setattr(config, "USE_MOCK_LLM", False)
    out = tools.assess_damage(str(config.PHOTO_DIR / "auto_sev1_scratch.jpg"))
    assert out["severity"] == 2 and out["est_cost"] == 900
