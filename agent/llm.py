"""LLM factory (Gemini via LangChain). One key is enough; the tools do the heavy work."""
from __future__ import annotations

import os

from config.settings import LLM_MODEL_NAME, LLM_TEMPERATURE


def get_api_key() -> str:
    """GOOGLE_API_KEY from the environment, or from Colab Secrets (key icon in the sidebar)."""
    key = os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    try:
        from google.colab import userdata  # type: ignore
        key = userdata.get("GOOGLE_API_KEY")
        if key:
            return key
    except Exception:
        pass
    raise RuntimeError("No Gemini key found. Set GOOGLE_API_KEY or add it to Colab Secrets.")


def get_llm(model: str = LLM_MODEL_NAME, temperature: float = LLM_TEMPERATURE,
            api_key: str | None = None, max_retries: int = 4, timeout: float = 60):
    """Tool-calling chat model. max_retries gives built-in backoff on transient/rate-limit errors."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model, temperature=temperature,
                                  google_api_key=api_key or get_api_key(),
                                  max_retries=max_retries, timeout=timeout)
