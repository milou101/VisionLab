"""LangGraph shared state. Compact only: counts, statistics, paths. No image arrays.

Full per-image results stay in the ResultStore (outside the graph state).
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

# tool name -> (state key, RequestPlan flag)
ANALYSES: dict[str, tuple[str, str]] = {
    "inspect_dataset_structure": ("dataset_stats", "needs_structure"),
    "analyze_image_quality": ("quality_results", "needs_quality"),
    "find_duplicates": ("duplicate_results", "needs_duplicates"),
    "analyze_dimensions": ("dimension_results", "needs_dimensions"),
}


class AgentState(TypedDict, total=False):
    user_request: str
    dataset_dir: str
    request_plan: dict[str, Any]
    messages: Annotated[list[AnyMessage], add_messages]
    dataset_stats: dict[str, Any]
    quality_results: dict[str, Any]
    duplicate_results: dict[str, Any]
    dimension_results: dict[str, Any]
    findings: list[str]
    followup_hints: list[str]
    selected_preprocessing_ops: list[str]
    final_recommendations: dict[str, Any]
    tool_history: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]
    step_count: int
    max_steps: int
    max_errors: int
    final_report: dict[str, Any]
    status: str


def initial_state(user_request: str, dataset_dir: str, max_steps: int, max_errors: int = 4) -> AgentState:
    return AgentState(user_request=user_request, dataset_dir=dataset_dir, messages=[],
                      tool_history=[], errors=[], step_count=0, max_steps=max_steps,
                      max_errors=max_errors, findings=[], followup_hints=[], status="started")


def required_tools(plan: dict[str, Any]) -> list[str]:
    return [tool for tool, (_, flag) in ANALYSES.items() if plan.get(flag)]


def missing_tools(state: AgentState) -> list[str]:
    plan = state.get("request_plan", {})
    return [t for t in required_tools(plan) if not state.get(ANALYSES[t][0])]
