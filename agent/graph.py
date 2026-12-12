"""LangGraph assembly + a convenient runner.

START -> request_understanding -> agent_decision -+-> tool_execution -> result_evaluation -+
                                      ^            |                                       |
                                      +------------|---------------------------------------+
                                                   +-> preprocessing_recommendation -> report_generation -> END
                                                   +-> report_generation (narrow requests)
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.lc_tools import make_tools
from agent.nodes import VisionLabNodes
from agent.routing import route_after_decision, route_after_evaluation
from agent.state import AgentState, initial_state
from agent.store import ResultStore
from config.settings import MAX_AGENT_STEPS
from schemas.report_schema import FinalReport


def build_graph(store: ResultStore, llm=None):
    """llm=None runs fully deterministically (keyword intent + fallback planner + computed summary)."""
    nodes = VisionLabNodes(store, make_tools(store), llm)
    g = StateGraph(AgentState)
    g.add_node("request_understanding", nodes.request_understanding)
    g.add_node("agent_decision", nodes.agent_decision)
    g.add_node("tool_execution", nodes.tool_execution)
    g.add_node("result_evaluation", nodes.result_evaluation)
    g.add_node("preprocessing_recommendation", nodes.finalize_analysis)
    g.add_node("report_generation", nodes.report_generation)

    g.add_edge(START, "request_understanding")
    g.add_edge("request_understanding", "agent_decision")
    g.add_conditional_edges("agent_decision", route_after_decision,
                            {"tools": "tool_execution", "finalize": "preprocessing_recommendation",
                             "report": "report_generation"})
    g.add_edge("tool_execution", "result_evaluation")
    g.add_conditional_edges("result_evaluation", route_after_evaluation,
                            {"decide": "agent_decision", "finalize": "preprocessing_recommendation",
                             "report": "report_generation"})
    g.add_edge("preprocessing_recommendation", "report_generation")
    g.add_edge("report_generation", END)
    return g.compile(checkpointer=MemorySaver())


@dataclass
class RunResult:
    state: dict
    store: ResultStore
    report: FinalReport


def _describe(node: str, update: dict) -> str:
    if node == "request_understanding":
        p = update["request_plan"]
        flags = [k.replace("needs_", "") for k, v in p.items() if k.startswith("needs_") and v]
        return f"intent ({p['source']}): {flags}, target_size={p.get('target_input_size')}"
    if node == "agent_decision":
        m = update["messages"][-1]
        calls = [f"{c['name']}({c['args']})" for c in getattr(m, "tool_calls", [])]
        return f"decision #{update['step_count']}: " + (", ".join(calls) if calls else "no more tools")
    if node == "tool_execution":
        return "executed: " + ", ".join(f"{h['tool']}[{h['status']}, {h['duration_s']}s]" for h in update["tool_history"])
    if node == "result_evaluation":
        return f"{len(update['findings'])} findings; hints: {update['followup_hints'] or 'none'}"
    if node == "preprocessing_recommendation":
        ran = [h["tool"] for h in update["tool_history"]]
        return f"finalize step ran: {ran or 'nothing extra'}"
    if node == "report_generation":
        return "report ready"
    return update.get("status", "")


class AgentCancelled(Exception):
    pass


def run_visionlab(user_request: str, dataset_dir: str, llm=None, max_steps: int = MAX_AGENT_STEPS,
                  verbose: bool = True, index=None, quality_cfg=None, dup_cfg=None,
                  on_event=None, cancel=None) -> RunResult:
    """on_event(dict) receives {'node', 'text', 'update'} after every graph node (for live UIs)."""
    store = ResultStore(dataset_dir, index=index)
    if quality_cfg is not None:
        store.quality_cfg = quality_cfg
    if dup_cfg is not None:
        store.dup_cfg = dup_cfg
    graph = build_graph(store, llm)
    config = {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": max_steps * 3 + 12}
    for chunk in graph.stream(initial_state(user_request, store.dataset_dir, max_steps), config,
                              stream_mode="updates"):
        for node, update in chunk.items():
            if on_event and update:
                on_event({"node": node, "text": _describe(node, update), "update": update})
            if cancel and cancel():
                raise AgentCancelled()
            if verbose and update:
                print(f"[{node}] {_describe(node, update)}")
            if verbose and update and update.get("errors"):
                for e in update["errors"]:
                    print(f"   ! {e}")
    state = graph.get_state(config).values
    return RunResult(state=state, store=store, report=FinalReport(**state["final_report"]))
