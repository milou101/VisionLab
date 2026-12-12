"""Minimal tool-calling loop (Phase 3). Phase 4 replaces this with a LangGraph graph."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agent.prompts import build_system_prompt
from agent.store import ResultStore
from config.settings import MAX_AGENT_STEPS


def message_text(msg: AIMessage) -> str:
    """Gemini may return a string or a list of content parts."""
    content = msg.content
    if isinstance(content, str):
        return content
    parts = [p if isinstance(p, str) else p.get("text", "") for p in content if p]
    return "".join(parts)


@dataclass
class LoopResult:
    final_text: str
    steps: int
    hit_step_limit: bool
    messages: list[BaseMessage] = field(default_factory=list, repr=False)


def run_tool_calling_loop(llm, tools: list, user_request: str, store: ResultStore,
                          max_steps: int = MAX_AGENT_STEPS, verbose: bool = True) -> LoopResult:
    tool_map = {t.name: t for t in tools}
    model = llm.bind_tools(tools)
    messages: list[BaseMessage] = [SystemMessage(content=build_system_prompt(store.dataset_dir)),
                                   HumanMessage(content=user_request)]
    for step in range(1, max_steps + 1):
        ai = model.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return LoopResult(message_text(ai), step, False, messages)
        for call in ai.tool_calls:
            if verbose:
                print(f"[step {step}] tool call: {call['name']}({call['args']})")
            tool = tool_map.get(call["name"])
            if tool is None:
                result = json.dumps({"error": f"Unknown tool '{call['name']}'.",
                                     "available": list(tool_map)})
            else:
                try:
                    result = tool.invoke(call["args"])
                except Exception as exc:  # e.g. invalid arguments
                    result = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
            messages.append(ToolMessage(content=result, tool_call_id=call["id"], name=call["name"]))
    return LoopResult("Stopped: step limit reached before a final answer. "
                      "See store.history for what ran.", max_steps, True, messages)
