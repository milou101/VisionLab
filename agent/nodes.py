"""LangGraph nodes. LLM-dependent steps all have deterministic fallbacks, so a quota or
network failure degrades the agent instead of breaking it."""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent import summaries as S
from agent.evaluation import evaluate_results
from agent.prompts import DECISION_PROMPT, NARRATIVE_PROMPT, UNDERSTAND_PROMPT
from agent.report_builder import build_report, narrative_facts
from agent.state import ANALYSES, AgentState, missing_tools
from agent.store import ResultStore
from schemas.report_schema import ReportNarrative, RequestIntent, RequestPlan

_KEYWORDS = {
    "needs_structure": ("class", "imbalance", "balanc", "corrupt", "structure", "how many", "empty", "count"),
    "needs_quality": ("blur", "dark", "bright", "contrast", "quality", "exposure", "sharp"),
    "needs_duplicates": ("duplicate", "duplic", "leak", "identical", "similar", "same image"),
    "needs_dimensions": ("size", "resolution", "resize", "dimension", "aspect", "shape"),
    "needs_recommendations": ("preprocess", "pipeline", "recommend", "prepare", "ready", "suitable",
                              "normaliz", "augment", "cnn", "train", "overall", "assess", "everything", "full"),
}


def extract_target_size(text: str) -> int | None:
    """Find a square CNN input size in free text: '224 px', '224x224', 'input size of 224'."""
    t = text.lower()
    m = re.search(r"\b(\d{2,4})\s*[x×]\s*(\d{2,4})\b", t)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
        return w if w == h and 16 <= w <= 1024 else None
    for pat in (r"\b(\d{2,4})\s*(?:px|pixels?)\b", r"\b(?:input|image)\s*size\s*(?:of|=|:|is)?\s*(\d{2,4})\b"):
        m = re.search(pat, t)
        if m and 16 <= int(m.group(1)) <= 1024:
            return int(m.group(1))
    return None


def heuristic_request_plan(text: str) -> RequestPlan:
    """Keyword fallback when the LLM is unavailable. Vague requests get the full analysis."""
    t = text.lower()
    flags = {k: any(w in t for w in words) for k, words in _KEYWORDS.items()}
    if not any(flags.values()):
        flags = {k: True for k in flags}
    size = extract_target_size(t)
    return RequestPlan(**flags, target_input_size=size, focus=text[:150], source="heuristic")


def normalize_plan(plan: RequestPlan) -> RequestPlan:
    if plan.needs_recommendations:  # recommendations need all four analyses
        plan = plan.model_copy(update={"needs_structure": True, "needs_quality": True,
                                       "needs_duplicates": True, "needs_dimensions": True})
    if not any([plan.needs_structure, plan.needs_quality, plan.needs_duplicates,
                plan.needs_dimensions, plan.needs_recommendations]):
        plan = plan.model_copy(update={"needs_structure": True, "needs_quality": True,
                                       "needs_duplicates": True, "needs_dimensions": True,
                                       "needs_recommendations": True})
    return plan


def _tool_call_message(names: list[str], note: str) -> AIMessage:
    return AIMessage(content=note, tool_calls=[
        {"name": n, "args": {}, "id": f"fallback-{uuid.uuid4().hex[:8]}", "type": "tool_call"} for n in names])


class VisionLabNodes:
    def __init__(self, store: ResultStore, tools: list, llm=None):
        self.store, self.llm = store, llm
        self.tool_map = {t.name: t for t in tools}
        self.agent_tools = [t for t in tools if t.name != "recommend_preprocessing"]
        self.llm_tools = llm.bind_tools(self.agent_tools) if llm is not None else None

    # ------------------------------------------------------------------ helpers
    def _state_from_store(self) -> dict:
        st, root = self.store, self.store.dataset_dir
        out: dict = {}
        if st.stats: out["dataset_stats"] = S.summarize_stats(st.stats, root)
        if st.quality: out["quality_results"] = S.summarize_quality(st.quality, root)
        if st.duplicates: out["duplicate_results"] = S.summarize_duplicates(st.duplicates, root)
        if st.dimensions: out["dimension_results"] = S.summarize_dimensions(st.dimensions)
        if st.plan:
            out["final_recommendations"] = S.summarize_plan(st.plan)
            out["selected_preprocessing_ops"] = [r.operation for r in st.plan.recommendations
                                                 if r.category == "necessary" and r.status == "recommended"]
        return out

    def _invoke_tool(self, name: str, args: dict) -> str:
        tool = self.tool_map.get(name)
        if tool is None:
            return json.dumps({"error": f"Unknown tool '{name}'.", "available": list(self.tool_map)})
        try:
            return tool.invoke(args)
        except Exception as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    @staticmethod
    def _error_of(result: str) -> str | None:
        try:
            data = json.loads(result)
            return data.get("error") if isinstance(data, dict) else None
        except Exception:
            return None

    # ------------------------------------------------------------------ nodes
    def request_understanding(self, state: AgentState) -> dict:
        text, errors, plan = state["user_request"], [], None
        if self.llm is not None:
            try:
                intent = self.llm.with_structured_output(RequestIntent).invoke(
                    [SystemMessage(content=UNDERSTAND_PROMPT), HumanMessage(content=text)])
                if isinstance(intent, dict):
                    intent = RequestIntent(**intent)
                plan = RequestPlan(**intent.model_dump(), source="llm")
            except Exception as exc:
                errors.append(f"request_understanding LLM failed ({type(exc).__name__}); used keyword fallback")
        if plan is None:
            plan = heuristic_request_plan(text)
        plan = normalize_plan(plan)
        return {"request_plan": plan.model_dump(), "errors": errors, "status": "understood"}

    def agent_decision(self, state: AgentState) -> dict:
        step = state.get("step_count", 0) + 1
        missing = missing_tools(state)
        hints = state.get("followup_hints") or ["none"]
        ai, errors = None, []
        if self.llm_tools is not None:
            system = DECISION_PROMPT.format(dataset_dir=self.store.dataset_dir,
                                            focus=state["request_plan"].get("focus") or state["user_request"][:150],
                                            missing=missing or "none", hints=" ".join(hints))
            try:
                ai = self.llm_tools.invoke([SystemMessage(content=system),
                                            HumanMessage(content=state["user_request"])] + state.get("messages", []))
                # Gemini sometimes ignores 'no recommend tool'; drop forbidden/unknown calls defensively.
            except Exception as exc:
                errors.append(f"agent_decision LLM failed ({type(exc).__name__}: {str(exc)[:120]}); used fallback planner")
        if ai is None:
            ai = (_tool_call_message(missing, "[fallback planner] running required analyses")
                  if missing else AIMessage(content="[fallback planner] required analyses complete."))
        return {"messages": [ai], "step_count": step, "errors": errors, "status": "deciding"}

    def tool_execution(self, state: AgentState) -> dict:
        last = state["messages"][-1]
        before = len(self.store.history)
        msgs, errors = [], []
        for call in last.tool_calls:
            result = self._invoke_tool(call["name"], call["args"])
            if (err := self._error_of(result)):
                errors.append(f"{call['name']}: {err[:150]}")
            msgs.append(ToolMessage(content=result, tool_call_id=call["id"], name=call["name"]))
        hist = [h.model_dump() for h in self.store.history[before:]]
        return {"messages": msgs, "tool_history": hist, "errors": errors,
                "status": "tools_executed", **self._state_from_store()}

    def result_evaluation(self, state: AgentState) -> dict:
        findings, hints = evaluate_results(self.store)
        return {"findings": findings, "followup_hints": hints, "status": "evaluated"}

    def finalize_analysis(self, state: AgentState) -> dict:
        """'Preprocessing Recommendation' node: fills required gaps, then runs the recommender."""
        before = len(self.store.history)
        plan, errors = state["request_plan"], []
        for tool in missing_tools(state):                       # agent skipped a required analysis
            res = self._invoke_tool(tool, {})
            if (err := self._error_of(res)):
                errors.append(f"{tool}: {err[:150]}")
        if plan.get("needs_recommendations"):
            target = plan.get("target_input_size")
            if self.store.plan is None or (target and self.store.plan.suggested_input_size != target):
                res = self._invoke_tool("recommend_preprocessing", {"target_input_size": target})
                if (err := self._error_of(res)):
                    errors.append(f"recommend_preprocessing: {err[:150]}")
        new = self.store.history[before:]
        for h in new:
            h.message = (h.message + " " if h.message else "") + "[run by graph finalize step]"
        return {"tool_history": [h.model_dump() for h in new], "errors": errors,
                "status": "recommended", **self._state_from_store()}

    def report_generation(self, state: AgentState) -> dict:
        full_state = dict(state)
        full_state["tool_history"] = [h.model_dump() for h in self.store.history]  # authoritative
        report = build_report(self.store, full_state)
        errors = []
        if self.llm is not None:
            try:
                facts = json.dumps(narrative_facts(report), default=str)
                nar = self.llm.with_structured_output(ReportNarrative).invoke(
                    [SystemMessage(content=NARRATIVE_PROMPT), HumanMessage(content=facts)])
                if isinstance(nar, dict):
                    nar = ReportNarrative(**nar)
                report.executive_summary, report.direct_answer = nar.executive_summary, nar.direct_answer
                report.narrative_source = "llm"
            except Exception as exc:
                errors.append(f"report narrative LLM failed ({type(exc).__name__}); used computed summary")
        return {"final_report": report.model_dump(), "errors": errors, "status": "done"}
