from collections.abc import Iterator

import numpy as np
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from schoolwork_rag.agent import prompts
from schoolwork_rag.agent.grounded import GroundedAgent
from schoolwork_rag.retrieval.hybrid import Chunk, HybridIndex

# a tracer provider can only be set once per process, so every test shares this exporter
EXPORTER = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
trace.set_tracer_provider(_provider)


class FakeChat:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def stream(self, system: str, user: str, reasoning: bool = False) -> Iterator[str]:
        yield self.reply


def agent(reply: str) -> GroundedAgent:
    chunks = [
        Chunk(
            id=f"AO#{n}",
            doc="IE AO/course.pdf",
            page=n,
            text=text,
            metadata={"course": "AO", "doc_type": "lecture"},
        )
        for n, text in enumerate(["Le registre PC pointe la prochaine instruction.", "Le SP."], 1)
    ]
    index = HybridIndex.from_vectors(chunks, np.eye(2, dtype=np.float32), lambda _: [1.0, 0.0])
    return GroundedAgent(index, FakeChat(reply), k=2)


def finished_spans() -> dict[str, ReadableSpan]:
    spans = {span.name: span for span in EXPORTER.get_finished_spans()}
    EXPORTER.clear()
    return spans


def parent_of(spans: dict[str, ReadableSpan], name: str) -> str:
    parent = spans[name].parent
    assert parent is not None
    return next(other for other, span in spans.items() if span.context.span_id == parent.span_id)


def check_one_trace_per_answer(spans: dict[str, ReadableSpan]) -> None:
    assert len({span.context.trace_id for span in spans.values()}) == 1
    assert spans["answer"].parent is None
    assert parent_of(spans, "retrieve") == "answer"
    assert parent_of(spans, "dense search") == "retrieve"
    assert parent_of(spans, "keyword search") == "retrieve"
    assert parent_of(spans, "write answer") == "answer"
    assert parent_of(spans, "check citations") == "answer"


def test_an_answer_is_one_trace_with_a_span_per_step() -> None:
    EXPORTER.clear()
    result = agent("Le PC pointe la prochaine instruction [1].").run("Que contient le PC ?")

    spans = finished_spans()
    check_one_trace_per_answer(spans)
    answer = spans["answer"].attributes or {}
    retrieved = spans["retrieve"].attributes or {}
    assert answer["openinference.span.kind"] == "CHAIN"
    assert answer["output.value"] == result.answer
    assert retrieved["retrieval.documents.0.document.id"] == "IE AO/course.pdf p.1"


def test_a_streamed_answer_is_traced_the_same_way() -> None:
    EXPORTER.clear()
    list(agent("Le PC pointe la prochaine instruction [1].").stream("Que contient le PC ?"))

    check_one_trace_per_answer(finished_spans())


def test_the_citation_check_records_a_decline() -> None:
    EXPORTER.clear()
    agent(prompts.NOT_IN_SOURCES).run("Quelle est la capitale du Pérou ?")

    citations = finished_spans()["check citations"].attributes or {}
    assert citations["declined"] is True
