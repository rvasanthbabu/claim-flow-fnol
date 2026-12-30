"""Run every scenario in data/scenarios.json through the agent and compare DB outcomes to expectations.
   python -m claimflow.evaluate            # offline mock model (no AWS needed)
   python -m claimflow.evaluate --live     # real Amazon Bedrock (needs AWS credentials + model access)
"""
import json
import sys
import tempfile
from pathlib import Path

from claimflow import config, db
from claimflow.agent import ClaimAgent


def _snapshot():
    with db.session() as c:
        return {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("claims", "notifications", "escalations")}


def _photo(name):
    if not name:
        return None
    return name if "/" in name else str(config.PHOTO_DIR / name)


def run_all(live=False):
    config.DB_PATH = Path(tempfile.mkdtemp()) / "eval.db"
    config.USE_MOCK_LLM = not live
    db.init_db(reset=True)
    agent, results = ClaimAgent(), []
    for sc in json.loads((config.DATA_DIR / "scenarios.json").read_text()):
        before, history, trace, reply = _snapshot(), [], [], ""
        for i, turn in enumerate(sc["messages"]):
            reply, t = agent.chat(history, turn, _photo(sc["photo"]) if i == 0 else None)
            trace += t
        after = _snapshot()
        created = after["claims"] > before["claims"]
        claim = None
        if created:
            with db.session() as c:
                claim = dict(c.execute("SELECT * FROM claims ORDER BY rowid DESC LIMIT 1").fetchone())
        e = sc["expected"]
        checks = {
            "claim_created": created == e["claim_created"],
            "queue": (claim["queue"] if claim else None) == e["queue"],
            "notification": (after["notifications"] > before["notifications"]) == e["notification"],
            "escalation": (after["escalations"] > before["escalations"]) == e["escalation"],
            "flag": e["flag"] is None or (claim is not None and e["flag"] in json.loads(claim["flags"])),
        }
        results.append({"id": sc["id"], "title": sc["title"], "passed": all(checks.values()), "checks": checks,
                        "queue": claim["queue"] if claim else None, "tools": [t["tool"] for t in trace], "reply": reply})
    return results


def report(results):
    print(f"{'ID':<5}{'RESULT':<8}{'QUEUE':<20}SCENARIO")
    for r in results:
        print(f"{r['id']:<5}{'PASS' if r['passed'] else 'FAIL':<8}{str(r['queue']):<20}{r['title']}")
        if not r["passed"]:
            print("      failed checks:", [k for k, v in r["checks"].items() if not v], "| tools:", r["tools"])
    passed = sum(r["passed"] for r in results)
    print(f"\n{passed}/{len(results)} scenarios passed")
    with db.session() as c:
        rows = c.execute("SELECT queue FROM claims").fetchall()
    if rows:
        n, ft = len(rows), sum(1 for r in rows if r["queue"] == "FAST_TRACK")
        base = n * config.BASELINE_MIN_PER_CLAIM
        after = (n - ft) * config.REVIEW_MIN_PER_CLAIM
        print(f"\nBusiness-case check on {n} claims created: {ft} fast-tracked ({ft / n:.0%}). "
              f"Staff time {base / 60:.1f} h -> {after / 60:.1f} h ({1 - after / base:.0%} saved, using the deck's "
              f"{config.BASELINE_MIN_PER_CLAIM}-min baseline and {config.REVIEW_MIN_PER_CLAIM}-min review assumptions).")
    return passed == len(results)


if __name__ == "__main__":
    sys.exit(0 if report(run_all(live="--live" in sys.argv)) else 1)
