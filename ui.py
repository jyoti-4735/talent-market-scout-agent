import json
import sys
import types
import uuid

# Bypass Windows Application Control blocking meteorjson's compiled DLL
if "meteorjson" not in sys.modules:
    _mj = types.ModuleType("meteorjson")
    _mj.loads = json.loads
    _mj.dumps = lambda obj, *a, **kw: json.dumps(obj, default=str).encode("utf-8")
    _mj.JSONDecodeError = json.JSONDecodeError
    _mj.JSONEncodeError = TypeError
    _mj.OPT_NON_STR_KEYS = 0
    _mj.OPT_SERIALIZE_NUMPY = 0
    sys.modules["meteorjson"] = _mj

import streamlit as st
from langgraph.types import Command
from app.graph import build_graph

st.set_page_config(page_title="Talent Market Scout Agent", page_icon="🔎", layout="centered")
st.title("🔎 Talent Market Scout Agent")
st.caption("Human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed market brief.")

# Initialize session state
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "status" not in st.session_state:
    st.session_state.status = "idle"  # idle | paused | done
if "interrupt_payload" not in st.session_state:
    st.session_state.interrupt_payload = None
if "result" not in st.session_state:
    st.session_state.result = None

request_text = st.text_input(
    "Enter a hiring request",
    placeholder="e.g., Data Analyst, Bangalore  or  Engineer, Texas",
)

if st.button("Run Scout", type="primary", disabled=not request_text.strip()):
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.result = None
    st.session_state.interrupt_payload = None
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.spinner("Analyzing request and scouting the market..."):
        res = st.session_state.graph.invoke({"raw_request": request_text.strip()}, config=config)
        snapshot = st.session_state.graph.get_state(config)

        if snapshot.next:
            payload = None
            for task in snapshot.tasks:
                if task.interrupts:
                    payload = task.interrupts[0].value
                    break
            st.session_state.interrupt_payload = payload
            st.session_state.status = "paused"
        else:
            st.session_state.result = res
            st.session_state.status = "done"

# Handle Human-in-the-Loop Pause
if st.session_state.status == "paused":
    st.warning("Clarification needed before searching the job market:")
    payload = st.session_state.interrupt_payload
    if isinstance(payload, dict):
        for idx, q in enumerate(payload.get("questions", []), start=1):
            st.markdown(f"**{idx}.** {q}")
    else:
        st.write(payload)

    with st.form("clarify_form"):
        user_reply = st.text_input("Your answer", placeholder="e.g., Senior Software Engineer in Austin, Texas")
        submitted = st.form_submit_button("Resume Agent")

    if submitted and user_reply.strip():
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.spinner("Resuming search, fetching postings, and generating brief..."):
            res = st.session_state.graph.invoke(Command(resume=user_reply.strip()), config=config)
            st.session_state.result = res
            st.session_state.status = "done"
            st.rerun()

# Render Final Brief
if st.session_state.status == "done" and st.session_state.result:
    md_brief = st.session_state.result.get("markdown_brief", "No brief generated.")
    json_brief = json.dumps(st.session_state.result.get("market_brief", {}), indent=2, ensure_ascii=False)

    st.markdown("---")
    st.markdown(md_brief)

    col1, col2 = st.columns(2)
    with col1:
        st.download_button("Download Markdown (.md)", md_brief, file_name="market_brief.md", mime="text/markdown")
    with col2:
        st.download_button("Download JSON (.json)", json_brief, file_name="market_brief.json", mime="application/json")