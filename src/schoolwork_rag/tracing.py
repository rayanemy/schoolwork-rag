"""Optional tracing of each answer, step by step, for a local viewer such as Arize Phoenix.

Spans follow the OpenInference conventions, which Phoenix reads to show the searches, the
reranking and the model call with their inputs, outputs and timings. They are exported with
OpenTelemetry over gRPC; with no endpoint configured, spans record nothing and cost nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry import trace
from opentelemetry.trace import Span
from opentelemetry.util.types import AttributeValue

if TYPE_CHECKING:
    from schoolwork_rag.retrieval.hybrid import Chunk

tracer = trace.get_tracer("schoolwork_rag")

SpanKind = OpenInferenceSpanKindValues


def setup_tracing(endpoint: str | None, service: str = "schoolwork-rag") -> bool:
    """Send spans to an OTLP gRPC endpoint, such as http://localhost:4317 for Phoenix."""
    if not endpoint:
        return False
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    # phoenix files traces by project name
    resource = Resource.create(
        {"service.name": service, ResourceAttributes.PROJECT_NAME: "schoolwork-rag"}
    )
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    return True


def kind(span_kind: OpenInferenceSpanKindValues) -> dict[str, AttributeValue]:
    """The attribute that tells Phoenix what a span is: a retrieval, a model call..."""
    return {SpanAttributes.OPENINFERENCE_SPAN_KIND: span_kind.value}


def record_pages(span: Span, prefix: str, pages: Sequence[tuple[Chunk, float]]) -> None:
    """List pages on a span the way Phoenix shows retrieved documents: id, score and text."""
    for n, (chunk, score) in enumerate(pages):
        key = f"{prefix}.{n}."
        span.set_attribute(key + DocumentAttributes.DOCUMENT_ID, f"{chunk.doc} p.{chunk.page}")
        span.set_attribute(key + DocumentAttributes.DOCUMENT_SCORE, float(score))
        span.set_attribute(key + DocumentAttributes.DOCUMENT_CONTENT, chunk.text)
