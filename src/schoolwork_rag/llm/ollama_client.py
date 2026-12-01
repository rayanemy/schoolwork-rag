"""Thin client for the local Ollama api: health check and streamed chat."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, Protocol

import httpx
from openinference.semconv.trace import SpanAttributes
from opentelemetry import trace

from schoolwork_rag.config import Settings
from schoolwork_rag.exceptions import OllamaUnavailableError


class LLMClient(Protocol):
    def check_health(self) -> bool:
        """Return whether Ollama is reachable."""

    def stream(self, system: str, user: str, reasoning: bool = False) -> Iterator[str]:
        """Yield the chat model's reply as it is generated."""


class OllamaClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = httpx.Client(
            base_url=settings.ollama_base_url.rstrip("/"),
            timeout=settings.ollama_timeout_seconds,
        )

    def close(self) -> None:
        self._client.close()

    def check_health(self) -> bool:
        try:
            self._client.get("/api/tags").raise_for_status()
        except httpx.HTTPError:
            return False
        return True

    def stream(self, system: str, user: str, reasoning: bool = False) -> Iterator[str]:
        """Yield the reply as it is written. With reasoning, the model first thinks step by step,
        with its own token budget; only the answer that follows is yielded."""
        settings = self._settings
        options: dict[str, Any] = {"temperature": 0, "num_predict": settings.max_answer_tokens}
        if reasoning:
            # qwen3's recommended sampling when thinking: greedy decoding can loop
            options = {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "num_predict": settings.max_answer_tokens + settings.max_reasoning_tokens,
            }
        payload: dict[str, Any] = {
            "model": settings.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": True,
            "options": options,
        }
        if reasoning:
            payload["think"] = True
        elif settings.chat_model.startswith("qwen3"):
            # qwen3 thinks by default, which costs seconds and rarely helps on course questions
            payload["think"] = False
        # the model call's span, opened by the caller: phoenix shows these next to the reply
        span = trace.get_current_span()
        span.set_attribute(SpanAttributes.LLM_MODEL_NAME, settings.chat_model)
        span.set_attribute(SpanAttributes.LLM_INVOCATION_PARAMETERS, json.dumps(options))
        try:
            with self._client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise OllamaUnavailableError(str(data["error"]))
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if data.get("done"):
                        span.set_attribute(
                            SpanAttributes.LLM_TOKEN_COUNT_PROMPT, data.get("prompt_eval_count", 0)
                        )
                        span.set_attribute(
                            SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, data.get("eval_count", 0)
                        )
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError("Failed to communicate with Ollama.") from exc
