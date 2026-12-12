"""Minimal Streamlit UI that handles both human-in-the-loop pauses.

    streamlit run app.py

State lives in st.session_state: one compiled graph (with its MemorySaver) and one thread_id per
browser session. When the graph pauses we render a form; submitting it calls
graph.invoke(Command(resume=...), same thread_id), exactly like the CLI.
"""
import json
import sys
import uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).parent / "src"))
from scout import config  # noqa: E402
from scout.graph import build_graph  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")
st.title("🔎 Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief built from real job postings.")

from scout.providers import get_provider  # noqa: E402

if (_missing := get_provider().missing_config()):
    st.error("Missing configuration: " + "; ".join(_missing) + ". See .env.example, then restart.")
    st.stop()

S = st.session_state
S.setdefault("graph", build_graph())
S.setdefault("thread", str(uuid.uuid4()))
S.setdefault("pending", None)   # payload of the current interrupt, if any
S.setdefault("result", None)


def advance(payload):
    cfg = {"configurable": {"thread_id": S.thread}}
    with st.spinner("Agent working..."):
        out = S.graph.invoke(payload, cfg)
    pending = out.get("__interrupt__")
    S.pending = pending[0].value if pending else None
    S.result = None if pending else out


def reset():
    S.thread, S.pending, S.result = str(uuid.uuid4()), None, None


if S.pending is None and S.result is None:
    with st.form("request"):
        request = st.text_input("Hiring request", placeholder='e.g. "Data Analyst, Bangalore" or "Engineer, Texas"')
        approve = st.checkbox("Let me approve the search plan before fetching")
        if st.form_submit_button("Run") and request.strip():
            advance({"request": request.strip(), "approve_plan": approve})
            st.rerun()

elif S.pending is not None and S.pending["type"] == "clarify":
    st.info("The agent needs a bit more detail before searching.")
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"q{S.pending['round']}-{i}") for i, q in enumerate(S.pending["questions"])]
        if st.form_submit_button("Continue"):
            advance(Command(resume=answers))
            st.rerun()

elif S.pending is not None and S.pending["type"] == "approve_plan":
    st.info("Review the search plan. Edit it if you like, then approve.")
    plan = S.pending["plan"]
    with st.form("plan"):
        titles = st.text_input("Job titles to search (comma-separated)", ", ".join(plan["title_variants"]))
        where = st.text_input("Location ('' = whole country)", plan["where"])
        days = st.number_input("Max posting age (days)", 1, 365, int(plan["max_days_old"]))
        if st.form_submit_button("Approve and fetch"):
            advance(Command(resume={"title_variants": [t.strip() for t in titles.split(",") if t.strip()][:4], "where": where, "max_days_old": int(days)}))
            st.rerun()

else:
    res = S.result
    st.markdown(res["brief_markdown"])
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download JSON", json.dumps(res["brief"], indent=2), "brief.json", "application/json")
    c2.download_button("Download Markdown", res["brief_markdown"], "brief.md", "text/markdown")
    if c3.button("New request"):
        reset()
        st.rerun()
    with st.expander("Agent trace"):
        st.code("\n".join(res.get("run_notes", [])))
