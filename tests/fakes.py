"""Scripted fake chat model for testing tool-calling and structured-output code paths."""
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda


class ScriptedModel(BaseChatModel):
    script: list[Any] = []
    structured: dict[str, Any] = {}      # schema class name -> instance (or Exception to raise)
    fail: bool = False
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def respond(_):
            val = self.structured[schema.__name__]
            if isinstance(val, Exception):
                raise val
            return val
        return RunnableLambda(respond)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.fail:
            raise RuntimeError("simulated quota exhausted")
        msg = self.script[min(self.cursor, len(self.script) - 1)]
        msg = msg.model_copy(deep=True, update={"id": None})   # real LLMs return a fresh message each call
        self.cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def call(name, args=None, cid="1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": cid}])
