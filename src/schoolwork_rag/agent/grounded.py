"""Answer a question from the course index with page citations, or decline.

The reranker already orders the pages by relevance, so they are not graded one by one: the model
is called once, sees the best pages as numbered sources, and must cite them or say it can't answer.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.types import StreamWriter
from openinference.semconv.trace import SpanAttributes
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import StatusCode
from opentelemetry.util.types import AttributeValue

from schoolwork_rag.agent import prompts
from schoolwork_rag.retrieval.hybrid import Chunk, HybridIndex
from schoolwork_rag.tracing import SpanKind, kind, record_pages, tracer

# the lookahead tells whether another citation follows, which needs the space kept
CITATION = re.compile(r"(\s?)\[(\d+)\](?=(\[\d+\])?)")
FRENCH_WORDS = {
    "le", "la", "les", "un", "une", "des", "du", "est", "sont", "que", "qu", "quel", "quelle",
    "quels", "quelles", "pourquoi", "comment", "dans", "pour", "avec", "et", "ou", "on",
}  # fmt: skip

Source = tuple[Chunk, float]


class ChatModel(Protocol):
    def stream(self, system: str, user: str, reasoning: bool = False) -> Iterator[str]:
        """Yield the model's reply to one system and user message, piece by piece."""


class AnswerState(TypedDict):
    question: str
    course: str | None
    reasoning: bool
    # the answer's trace: langgraph may run a step in another thread, where it isn't current
    trace: Context
    sources: list[Source]
    reply: str
    answer: str
    cited: list[int]
    declined: bool
    timings: dict[str, float]


@dataclass(slots=True)
class GroundedAnswer:
    answer: str
    # every page shown to the model, best first; cited holds positions in it, from 1
    sources: list[Source]
    cited: list[int]
    declined: bool
    timings: dict[str, float] = field(default_factory=dict)

    def cited_sources(self) -> list[Source]:
        return [self.sources[n - 1] for n in self.cited]


@dataclass(slots=True)
class SourcesFound:
    sources: list[Source]


@dataclass(slots=True)
class Token:
    text: str


# what stream() yields: the pages, then each piece of the reply, then the checked answer
StreamEvent = SourcesFound | Token | GroundedAnswer


def looks_french(text: str) -> bool:
    words = re.findall(r"[a-zàâçéèêëîïôûùüœ]+", text.lower())
    return sum(word in FRENCH_WORDS for word in words) >= 2


def format_sources(sources: list[Source]) -> str:
    return "\n\n".join(f"[{n}] {chunk.searchable()}" for n, (chunk, _) in enumerate(sources, 1))


def check_citations(reply: str, count: int) -> tuple[str, list[int]]:
    """Remove citations of sources that were never shown, and list the others in order."""
    cited: list[int] = []

    def keep_if_shown(match: re.Match[str]) -> str:
        number = int(match.group(2))
        if not 1 <= number <= count:
            return match.group(1) if match.group(3) else ""
        if number not in cited:
            cited.append(number)
        return match.group(0)

    return CITATION.sub(keep_if_shown, reply).strip(), cited


class GroundedAgent:
    """Retrieve, then answer with citations, or decline when nothing relevant was found.

    min_score lets the agent decline without calling the model when even the best page scores
    below it; 0 leaves every decision to the model.
    """

    def __init__(
        self, index: HybridIndex, chat: ChatModel, k: int = 5, min_score: float = 0.0
    ) -> None:
        self._index = index
        self._chat = chat
        self._k = k
        self._min_score = min_score
        builder = StateGraph(AnswerState)
        builder.add_node("retrieve", self._retrieve)
        # langgraph passes the stream writer itself, which its type hints don't describe
        builder.add_node("write_answer", self._answer)  # type: ignore[arg-type]
        builder.add_node("check_citations", self._check_citations)
        builder.add_node("decline", self._decline)
        builder.add_edge(START, "retrieve")
        builder.add_conditional_edges(
            "retrieve", self._route, {"answer": "write_answer", "decline": "decline"}
        )
        builder.add_edge("write_answer", "check_citations")
        builder.add_edge("check_citations", END)
        builder.add_edge("decline", END)
        self._graph = builder.compile()

    def run(
        self, question: str, course: str | None = None, reasoning: bool = False
    ) -> GroundedAnswer:
        attributes = {**kind(SpanKind.CHAIN), SpanAttributes.INPUT_VALUE: question}
        with tracer.start_as_current_span("answer", attributes=attributes) as span:
            state = self._start(question, course, reasoning, trace.set_span_in_context(span))
            result = self._result(cast(AnswerState, self._graph.invoke(state)))
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, result.answer)
            return result

    def stream(
        self, question: str, course: str | None = None, reasoning: bool = False
    ) -> Iterator[StreamEvent]:
        attributes = {**kind(SpanKind.CHAIN), SpanAttributes.INPUT_VALUE: question}
        # started but not made current: a generator can be resumed in another thread
        span = tracer.start_span("answer", attributes=attributes)
        try:
            state = self._start(question, course, reasoning, trace.set_span_in_context(span))
            updates = cast(
                Iterator[tuple[str, dict[str, Any]]],
                self._graph.stream(state, stream_mode=["updates", "custom"]),
            )
            for mode, payload in updates:
                if mode == "custom":
                    yield Token(payload["token"])
                    continue
                for node, update in payload.items():
                    state = cast(AnswerState, {**state, **update})
                    if node == "retrieve":
                        yield SourcesFound(update["sources"])
            result = self._result(state)
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, result.answer)
        except Exception as error:
            span.record_exception(error)
            span.set_status(StatusCode.ERROR)
            raise
        finally:
            span.end()
        yield result

    @staticmethod
    def _start(question: str, course: str | None, reasoning: bool, context: Context) -> AnswerState:
        return {
            "question": question,
            "course": course,
            "reasoning": reasoning,
            "trace": context,
            "sources": [],
            "reply": "",
            "answer": "",
            "cited": [],
            "declined": False,
            "timings": {},
        }

    @staticmethod
    def _result(state: AnswerState) -> GroundedAnswer:
        return GroundedAnswer(
            answer=state["answer"],
            sources=state["sources"],
            cited=state["cited"],
            declined=state["declined"],
            timings=state["timings"],
        )

    def _retrieve(self, state: AnswerState) -> dict[str, object]:
        started = time.perf_counter()
        course = state["course"]
        where = {"course": course} if course else None
        attributes = {**kind(SpanKind.RETRIEVER), SpanAttributes.INPUT_VALUE: state["question"]}
        with tracer.start_as_current_span(
            "retrieve", context=state["trace"], attributes=attributes
        ) as span:
            sources = self._index.search(state["question"], self._k, where=where)
            record_pages(span, SpanAttributes.RETRIEVAL_DOCUMENTS, sources)
        return {"sources": sources, "timings": {"retrieve": time.perf_counter() - started}}

    def _route(self, state: AnswerState) -> str:
        sources = state["sources"]
        return "answer" if sources and sources[0][1] >= self._min_score else "decline"

    def _answer(self, state: AnswerState, writer: StreamWriter) -> dict[str, object]:
        started = time.perf_counter()
        timings = dict(state["timings"])
        parts: list[str] = []
        user = f"Sources:\n\n{format_sources(state['sources'])}\n\nQuestion: {state['question']}"
        attributes: dict[str, AttributeValue] = {
            **kind(SpanKind.LLM),
            SpanAttributes.INPUT_VALUE: user,
            "llm.reasoning": state["reasoning"],
        }
        with tracer.start_as_current_span(
            "write answer", context=state["trace"], attributes=attributes
        ) as span:
            for token in self._chat.stream(
                prompts.ANSWER_PROMPT_V2, user, reasoning=state["reasoning"]
            ):
                if not parts:
                    timings["first_token"] = time.perf_counter() - started
                    span.add_event("first token")
                parts.append(token)
                # only stream() listens; run() ignores what the writer sends
                writer({"token": token})
            reply = "".join(parts)
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, reply)
        timings["answer"] = time.perf_counter() - started
        return {"reply": reply, "timings": timings}

    def _check_citations(self, state: AnswerState) -> dict[str, object]:
        with tracer.start_as_current_span(
            "check citations", context=state["trace"], attributes=kind(SpanKind.GUARDRAIL)
        ) as span:
            reply = state["reply"]
            if prompts.NOT_IN_SOURCES in reply:
                span.set_attribute("declined", True)
                return self._declined(state)
            answer, cited = check_citations(reply, len(state["sources"]))
            removed = len(CITATION.findall(reply)) - len(CITATION.findall(answer))
            span.set_attribute("citations.removed", removed)
            return {"answer": answer, "cited": cited}

    def _decline(self, state: AnswerState) -> dict[str, object]:
        """Reached when no page scores high enough to show the model."""
        with tracer.start_as_current_span(
            "decline", context=state["trace"], attributes=kind(SpanKind.GUARDRAIL)
        ):
            return self._declined(state)

    @staticmethod
    def _declined(state: AnswerState) -> dict[str, object]:
        french = looks_french(state["question"])
        message = prompts.DECLINE_MESSAGE_FR if french else prompts.DECLINE_MESSAGE_EN
        return {"answer": message, "cited": [], "declined": True}
