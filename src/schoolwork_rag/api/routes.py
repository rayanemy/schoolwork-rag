"""FastAPI route definitions."""

from __future__ import annotations

import json
from collections.abc import Iterator
from time import perf_counter

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import StreamingResponse

from schoolwork_rag.agent.grounded import GroundedAnswer, Source, SourcesFound, Token
from schoolwork_rag.api.schemas import (
    AskRequest,
    AskResponse,
    CourseResponse,
    HealthResponse,
    IndexResponse,
    PageHit,
    RadarResponse,
    SearchRequest,
)
from schoolwork_rag.exceptions import IndexNotBuiltError, RagSchoolworkError, ResetDisabledError
from schoolwork_rag.library import Library

router = APIRouter()


def library_of(request: Request) -> Library:
    library: Library = request.app.state.library
    return library


def to_hits(sources: list[Source]) -> list[PageHit]:
    return [
        PageHit(
            document=chunk.doc,
            page=chunk.page,
            course=chunk.metadata["course"],
            type=chunk.metadata["doc_type"],
            text=chunk.text,
            score=round(score, 4),
        )
        for chunk, score in sources
    ]


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    ollama_available = request.app.state.llm_client.check_health()
    return HealthResponse(
        status="ok" if ollama_available else "degraded",
        ollama_available=ollama_available,
        index_built=library_of(request).is_built(),
    )


@router.get("/courses", response_model=list[CourseResponse])
def courses(request: Request) -> list[CourseResponse]:
    return [CourseResponse.model_validate(course) for course in library_of(request).courses()]


@router.get("/courses/{course}/radar", response_model=list[RadarResponse])
def radar(request: Request, course: str) -> list[RadarResponse]:
    """The course pages past exams draw on most, to revise first."""
    return [
        RadarResponse(
            document=page.doc,
            page=page.page,
            type=page.doc_type,
            exam_pages=page.exam_pages,
            exams=page.exams,
        )
        for page in library_of(request).radar(course)
    ]


@router.post("/search", response_model=list[PageHit])
def search(request: Request, payload: SearchRequest) -> list[PageHit]:
    return to_hits(library_of(request).search(payload.query, payload.course, payload.k))


def to_response(result: GroundedAnswer, started: float) -> AskResponse:
    return AskResponse(
        answer=result.answer,
        declined=result.declined,
        sources=to_hits(result.sources),
        cited=result.cited,
        timings={step: round(seconds, 3) for step, seconds in result.timings.items()},
        elapsed_ms=int((perf_counter() - started) * 1000),
    )


@router.post("/ask", response_model=AskResponse)
def ask(request: Request, payload: AskRequest) -> AskResponse:
    started = perf_counter()
    result = library_of(request).ask(payload.question, payload.course, payload.reasoning)
    return to_response(result, started)


@router.post("/ask/stream")
def ask_stream(request: Request, payload: AskRequest) -> StreamingResponse:
    """Server-sent events: the pages first, then the answer as it is written, then the checked
    answer with its citations."""
    library = library_of(request)
    # errors after the first event can't change the status code, so this one is checked first
    if not library.is_built():
        raise IndexNotBuiltError("No index yet: build it with POST /index.")
    started = perf_counter()

    def events() -> Iterator[str]:
        def event(kind: str, body: object) -> str:
            return f"event: {kind}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n"

        try:
            updates = library.agent().stream(payload.question, payload.course, payload.reasoning)
            for update in updates:
                match update:
                    case SourcesFound(sources):
                        yield event("sources", [hit.model_dump() for hit in to_hits(sources)])
                    case Token(text):
                        yield event("token", text)
                    case GroundedAnswer():
                        yield event("done", to_response(update, started).model_dump())
        except RagSchoolworkError as error:
            yield event("error", str(error))

    return StreamingResponse(events(), media_type="text/event-stream")


@router.get("/pages/image")
def page_image(
    request: Request, doc: str, page: int, width: int = Query(default=900, ge=100, le=2000)
) -> Response:
    image = library_of(request).page_image(doc, page, width)
    return Response(image, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@router.post("/index", response_model=IndexResponse)
def rebuild_index(request: Request) -> IndexResponse:
    """Re-read the course folder; only new or changed pages are read and embedded again."""
    if not request.app.state.settings.enable_reset:
        raise ResetDisabledError("Re-indexing is disabled by configuration.")
    report = library_of(request).build()
    return IndexResponse(
        files=report.files,
        pages=report.pages,
        pages_read_by_vision=report.pages_read_by_vision,
        chunks=report.chunks,
        chunks_embedded=report.chunks_embedded,
        minutes=round(report.minutes, 2),
    )
