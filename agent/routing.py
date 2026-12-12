"""Conditional routing. Pure functions of the state (no LLM, no I/O)."""
from __future__ import annotations

from typing import Literal

from agent.state import AgentState, missing_tools


def limits_hit(state: AgentState) -> bool:
    return (state.get("step_count", 0) >= state.get("max_steps", 8)
            or len(state.get("errors", [])) >= state.get("max_errors", 4))


def finalize_or_report(state: AgentState) -> Literal["finalize", "report"]:
    """Go through the recommendation/gap-filling node only when it has work to do."""
    if state.get("request_plan", {}).get("needs_recommendations") or missing_tools(state):
        return "finalize"
    return "report"


def route_after_decision(state: AgentState) -> Literal["tools", "finalize", "report"]:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return finalize_or_report(state)


def route_after_evaluation(state: AgentState) -> Literal["decide", "finalize", "report"]:
    if limits_hit(state):
        return finalize_or_report(state)
    return "decide"
