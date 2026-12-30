"""Streamlit chat UI. Run with ``streamlit run claimflow/app.py``."""
import uuid
from pathlib import Path

import boto3
import pandas as pd
import streamlit as st

from claimflow import config, db
from claimflow.agent import ClaimAgent

st.set_page_config(page_title="ClaimFlow FNOL Agent", page_icon="🛡️", layout="wide")
db.init_db()

ss = st.session_state
if "agent" not in ss:
    ss.agent, ss.history, ss.chat, ss.last_photo = ClaimAgent(), [], [], None


def save_photo(upload) -> str:
    config.UPLOAD_DIR.mkdir(exist_ok=True)
    name = f"{uuid.uuid4().hex[:8]}_{Path(upload.name).name}"
    path = config.UPLOAD_DIR / name
    path.write_bytes(upload.getvalue())
    if config.S3_BUCKET and not config.USE_MOCK_LLM:
        boto3.client("s3", region_name=config.AWS_REGION).upload_file(str(path), config.S3_BUCKET, f"photos/{name}")
        return f"s3://{config.S3_BUCKET}/photos/{name}"
    return str(path)


with st.sidebar:
    st.header("ClaimFlow")
    if config.USE_MOCK_LLM:
        mode = "offline mock model"
    elif config.LLM_PROVIDER == "openai":
        mode = f"OpenAI · {config.OPENAI_MODEL}"
    else:
        mode = f"Bedrock · {config.MODEL_ID}"
    st.caption("Mode: **" + mode + "**")
    st.caption("Try policy POL-1001 (auto, active) or POL-1005 (home). Sample photos are in data/photos/.")
    if st.button("New conversation"):
        ss.history, ss.chat, ss.last_photo = [], [], None
        st.rerun()
    if st.button("Reset demo database"):
        db.init_db(reset=True)
        st.rerun()
    st.divider()
    photo = st.file_uploader("Damage photo (attached to your next message)", type=["jpg", "jpeg", "png"])

st.title("🛡️ ClaimFlow · First Notice of Loss")
for m in ss.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["text"])
        if m.get("trace"):
            with st.expander(f"Agent actions ({len(m['trace'])} tool calls)"):
                for t in m["trace"]:
                    st.markdown(f"**{t['tool']}**")
                    st.json({"input": t["input"], "output": t["output"]}, expanded=False)

if prompt := st.chat_input("Describe what happened (policy number, date, location, injuries)…"):
    ref = None
    if photo is not None and photo.file_id != ss.last_photo:
        ref, ss.last_photo = save_photo(photo), photo.file_id
    with st.chat_message("user"):
        st.markdown(prompt + ("\n\n📎 photo attached" if ref else ""))
    with st.chat_message("assistant"), st.spinner("Working on your claim…"):
        try:
            reply, trace = ss.agent.chat(ss.history, prompt, ref)
        except Exception as e:  # e.g. missing AWS credentials or model access
            reply, trace = f"Something went wrong ({type(e).__name__}). Please try again or contact an agent.", []
        st.markdown(reply)
    ss.chat += [{"role": "user", "text": prompt}, {"role": "assistant", "text": reply, "trace": trace}]
    st.rerun()

st.divider()
with db.session() as conn:
    claims = pd.read_sql("SELECT claim_id, policy_id, loss_type, severity, est_cost, confidence, queue, flags, created_at "
                         "FROM claims ORDER BY rowid DESC", conn)
    outbox = pd.read_sql("SELECT claim_id, to_email, subject, mode, body FROM notifications ORDER BY id DESC", conn)
    esc = pd.read_sql("SELECT * FROM escalations ORDER BY created_at DESC", conn)
c1, c2, c3 = st.columns(3)
c1.metric("Claims created", len(claims))
c2.metric("Fast-tracked", int((claims["queue"] == "FAST_TRACK").sum()) if len(claims) else 0)
c3.metric("Escalated to humans", len(esc))
with st.expander("Claims database", expanded=bool(len(claims))):
    st.dataframe(claims, width="stretch", hide_index=True)
with st.expander("Email outbox"):
    st.dataframe(outbox, width="stretch", hide_index=True)
with st.expander("Escalation tickets"):
    st.dataframe(esc, width="stretch", hide_index=True)
