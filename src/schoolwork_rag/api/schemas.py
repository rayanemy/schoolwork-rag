"""Pydantic request and response models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    ollama_available: bool
    index_built: bool


class CourseResponse(BaseModel):
    course: str
    documents: int
    exam_taken: bool


class RadarResponse(BaseModel):
    document: str
    page: int | None
    type: str
    exam_pages: int
    exams: list[str]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    course: str | None = None
    k: int = Field(default=5, ge=1, le=20)


class PageHit(BaseModel):
    document: str
    page: int | None
    course: str
    type: str
    text: str
    score: float


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    course: str | None = None
    # think step by step first: slower, for exam questions that need a computation or a chain
    reasoning: bool = False


class AskResponse(BaseModel):
    answer: str
    declined: bool
    # numbered from 1, in the order the answer's [n] citations refer to
    sources: list[PageHit]
    cited: list[int]
    timings: dict[str, float]
    elapsed_ms: int


class IndexResponse(BaseModel):
    files: int
    pages: int
    pages_read_by_vision: int
    chunks: int
    chunks_embedded: int
    minutes: float


class ErrorResponse(BaseModel):
    detail: str
