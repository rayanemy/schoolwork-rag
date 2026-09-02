"""Thin Ollama client wrapper for chat and embeddings."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx
from langchain_core.documents import Document

from schoolwork_rag.agent import prompts
from schoolwork_rag.config import Settings
from schoolwork_rag.exceptions import OllamaUnavailableError

RouteType = Literal["factual_query", "summarization", "out_of_scope"]


@dataclass(slots=True)
class RouteDecision:
    """Classifier output from the router node."""

    decision: RouteType
    reason: str


@dataclass(slots=True)
class ChunkGrade:
    """Relevance grade for a candidate chunk."""

    relevant: bool
    score: float
    reason: str


@dataclass(slots=True)
class AnswerResult:
    """Final answer returned by the answering node."""

    answer: str
    tokens_used: int


class LLMClient(Protocol):
    """High-level language model contract used across the project."""

    def check_health(self) -> bool:
        """Return whether Ollama is reachable."""

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed multiple texts."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a query string."""

    def route_question(self, question: str) -> RouteDecision:
        """Classify a question for the retrieval graph."""

    def grade_chunk(self, question: str, chunk: Document) -> ChunkGrade:
        """Grade chunk relevance."""

    def rewrite_query(self, question: str) -> str:
        """Rewrite a weak query for a retry."""

    def answer_question(self, question: str, contexts: Sequence[Document]) -> AnswerResult:
        """Synthesize an answer grounded in context documents."""


class OllamaClient:
    """HTTP client for the local Ollama API."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = httpx.Client(
            base_url=settings.ollama_base_url.rstrip("/"),
            timeout=settings.ollama_timeout_seconds,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def check_health(self) -> bool:
        """Check whether Ollama is reachable."""
        try:
            response = self._client.get("/api/tags")
            response.raise_for_status()
        except httpx.HTTPError:
            return False
        return True

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts through Ollama."""
        if not texts:
            return []

        payload = {
            "model": self._settings.embed_model,
            "input": list(texts),
            "truncate": True,
        }
        data = self._post_json("/api/embed", payload)
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list):
            raise OllamaUnavailableError("Ollama did not return embeddings.")
        return [self._coerce_embedding(item) for item in embeddings]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        embeddings = self.embed_texts([text])
        if not embeddings:
            raise OllamaUnavailableError("Embedding query returned no vectors.")
        return embeddings[0]

    def route_question(self, question: str) -> RouteDecision:
        """Classify the request type for the retrieval graph."""
        schema = {
            "type": "object",
            "properties": {
                "decision": {
                    "type": "string",
                    "enum": ["factual_query", "summarization", "out_of_scope"],
                },
                "reason": {"type": "string"},
            },
            "required": ["decision", "reason"],
        }
        parsed = self._chat_json(
            system=prompts.ROUTER_PROMPT_V1,
            user=question,
            schema=schema,
        )
        decision = parsed.get("decision", "out_of_scope")
        if decision not in {"factual_query", "summarization", "out_of_scope"}:
            decision = "out_of_scope"
        reason = str(parsed.get("reason", "No reason provided."))
        return RouteDecision(decision=decision, reason=reason)

    def grade_chunk(self, question: str, chunk: Document) -> ChunkGrade:
        """Score a retrieved chunk for relevance."""
        schema = {
            "type": "object",
            "properties": {
                "relevant": {"type": "boolean"},
                "score": {"type": "number"},
                "reason": {"type": "string"},
            },
            "required": ["relevant", "score", "reason"],
        }
        parsed = self._chat_json(
            system=prompts.GRADE_PROMPT_V1,
            user=(
                f"Question:\n{question}\n\n"
                f"Chunk:\n{chunk.page_content}\n\n"
                f"Metadata:\n{json.dumps(chunk.metadata, default=str, ensure_ascii=True)}"
            ),
            schema=schema,
        )
        score = float(parsed.get("score", 0.0))
        score = min(max(score, 0.0), 1.0)
        relevant = bool(parsed.get("relevant", False))
        reason = str(parsed.get("reason", "No reason provided."))
        return ChunkGrade(relevant=relevant, score=score, reason=reason)

    def rewrite_query(self, question: str) -> str:
        """Rewrite a question to improve retrieval recall."""
        answer, _ = self._chat_text(
            system=prompts.REWRITE_PROMPT_V1,
            user=question,
        )
        return answer.strip()

    def answer_question(self, question: str, contexts: Sequence[Document]) -> AnswerResult:
        """Answer using only the supplied contexts."""
        compiled_context = "\n\n".join(
            self._format_context(index=index, doc=doc)
            for index, doc in enumerate(contexts, start=1)
        )
        answer, tokens_used = self._chat_text(
            system=prompts.ANSWER_PROMPT_V1,
            user=(
                f"Question:\n{question}\n\n"
                f"Context chunks:\n{compiled_context}\n\n"
                "Write a concise grounded answer."
            ),
        )
        return AnswerResult(answer=answer.strip(), tokens_used=tokens_used)

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield the chat model's reply as it is generated."""
        payload: dict[str, Any] = {
            "model": self._settings.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": True,
            "options": {"temperature": 0, "num_predict": self._settings.max_answer_tokens},
        }
        if self._settings.chat_model.startswith("qwen3"):
            # qwen3 reasons step by step by default, which costs seconds and changes nothing here
            payload["think"] = False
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
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError("Failed to communicate with Ollama.") from exc

    def _chat_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "model": self._settings.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": schema,
            "stream": False,
            "options": {"temperature": 0},
        }
        data = self._post_json("/api/chat", payload)
        content = self._extract_message_content(data)
        try:
            parsed = json.loads(self._strip_code_fences(content))
        except json.JSONDecodeError as exc:
            raise OllamaUnavailableError("Ollama returned invalid structured output.") from exc
        if not isinstance(parsed, dict):
            raise OllamaUnavailableError("Ollama structured output was not an object.")
        return parsed

    def _chat_text(self, system: str, user: str) -> tuple[str, int]:
        payload = {
            "model": self._settings.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0},
        }
        data = self._post_json("/api/chat", payload)
        content = self._extract_message_content(data)
        tokens_used = int(data.get("prompt_eval_count", 0)) + int(data.get("eval_count", 0))
        return content, tokens_used

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._client.post(path, json=payload)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaUnavailableError("Failed to communicate with Ollama.") from exc

        if not isinstance(data, dict):
            raise OllamaUnavailableError("Ollama returned an unexpected payload.")
        if "error" in data:
            raise OllamaUnavailableError(str(data["error"]))
        return data

    @staticmethod
    def _extract_message_content(data: dict[str, Any]) -> str:
        message = data.get("message")
        if not isinstance(message, dict):
            raise OllamaUnavailableError("Ollama response did not include a message object.")
        content = message.get("content")
        if not isinstance(content, str):
            raise OllamaUnavailableError("Ollama response did not include message content.")
        return content

    @staticmethod
    def _coerce_embedding(item: Any) -> list[float]:
        if not isinstance(item, list):
            raise OllamaUnavailableError("Embedding payload was not a list.")
        return [float(value) for value in item]

    @staticmethod
    def _strip_code_fences(content: str) -> str:
        stripped = content.strip()
        if stripped.startswith("```") and stripped.endswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 3:
                return "\n".join(lines[1:-1]).strip()
        return stripped

    @staticmethod
    def _format_context(index: int, doc: Document) -> str:
        document_name = str(doc.metadata.get("document_name", "unknown"))
        page_number = doc.metadata.get("page_number")
        page_text = f", page {page_number}" if page_number is not None else ""
        return (
            f"[Source {index}] {document_name}{page_text}\n"
            f"Chunk ID: {doc.metadata.get('chunk_id', 'unknown')}\n"
            f"{doc.page_content}"
        )
