"""Graph wiring. Read this file top to bottom to see the whole agent.

        START -> intake --(clear?)--> plan --(approve?)--> [approve_plan] --> fetch
                    |                                                          ^   |
                    +--(ambiguous)--> clarify (interrupt) -> plan              |   +-- enough? --> prepare_analysis
                                          ^____ loop if still unclear           |   |
                                                                  broaden ------+   +-- too few & retries left
        prepare_analysis --Send x N--> analyse_batch (parallel) --> aggregate --> write_brief --> END
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan", nodes.plan)
    g.add_node("approve_plan", nodes.approve_plan)
    g.add_node("fetch", nodes.fetch)
    g.add_node("broaden", nodes.broaden)
    g.add_node("prepare_analysis", nodes.prepare_analysis)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("aggregate", nodes.aggregate)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    # Decision 1: clarify or skip
    g.add_conditional_edges("intake", nodes.route_after_intake, {"clarify": "clarify", "plan": "plan"})
    g.add_conditional_edges("clarify", nodes.route_after_clarify, {"clarify": "clarify", "plan": "plan"})
    # Optional second pause
    g.add_conditional_edges("plan", nodes.route_after_plan, {"approve_plan": "approve_plan", "fetch": "fetch"})
    g.add_edge("approve_plan", "fetch")
    # Decision 2: enough postings, or broaden and fetch again (max 2)
    g.add_conditional_edges("fetch", nodes.route_after_fetch, {"broaden": "broaden", "prepare_analysis": "prepare_analysis"})
    g.add_edge("broaden", "fetch")
    # Parallel analysis with the Send API, then merge
    g.add_conditional_edges("prepare_analysis", nodes.fan_out, ["analyse_batch", "aggregate"])
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)

    # The checkpointer is what lets a paused run resume on the same thread_id.
    return g.compile(checkpointer=checkpointer or MemorySaver())
