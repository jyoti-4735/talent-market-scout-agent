from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.edges import route_after_fetch, route_after_intake
from app.nodes import (
    analyze_node,
    broaden_node,
    clarify_node,
    fetch_node,
    intake_node,
    plan_node,
    write_brief_node,
)
from app.state import ScoutState


def build_graph():
    """Construct and compile the Talent Market Scout Agent StateGraph."""
    builder = StateGraph(ScoutState)

    # Register all 7 nodes
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan", plan_node)
    builder.add_node("fetch", fetch_node)
    builder.add_node("broaden", broaden_node)
    builder.add_node("analyze", analyze_node)
    builder.add_node("write_brief", write_brief_node)

    # Entry point
    builder.add_edge(START, "intake")

    # Decision 1: Clear request -> plan, Ambiguous request -> clarify (HITL pause)
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan": "plan"},
    )
    builder.add_edge("clarify", "plan")

    # Search & Fetch
    builder.add_edge("plan", "fetch")

    # Decision 2: Enough postings (or 2 retries used) -> analyze, Too few -> broaden
    builder.add_conditional_edges(
        "fetch",
        route_after_fetch,
        {"broaden": "broaden", "analyze": "analyze"},
    )
    builder.add_edge("broaden", "fetch")

    # Analysis & Final Brief
    builder.add_edge("analyze", "write_brief")
    builder.add_edge("write_brief", END)

    # MemorySaver persists state across interrupt() and Command(resume=...)
    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)