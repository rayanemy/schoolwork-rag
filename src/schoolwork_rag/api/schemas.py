"""Pydantic request and response models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health endpoint response."""

    status: str
    ollama_available: bool
    vector_backend: str
    document_count: int


class IngestResponse(BaseModel):
    """Single-document ingest response."""

    doc_id: str
    document_name: str
    chunk_count: int
    ingested_at: str


class BatchIngestRequest(BaseModel):
    """Request body for directory ingestion."""

    path: str


class BatchIngestResponse(BaseModel):
    """Response body for directory ingestion."""

    ingested: list[IngestResponse]
    total_documents: int


class AskRequest(BaseModel):
    """Question request model."""

    question: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=20)


class SourceChunkResponse(BaseModel):
    """Grounding chunk returned to API consumers."""

    document: str
    chunk_id: str
    page: int | None = None
    text: str
    relevance_score: float


class AskResponse(BaseModel):
    """Question-answering response."""

    answer: str
    sources: list[SourceChunkResponse]
    retrieval_steps: list[dict[str, Any]]
    elapsed_ms: int


class DocumentSummaryResponse(BaseModel):
    """Indexed document summary."""

    doc_id: str
    document_name: str
    chunk_count: int
    ingested_at: str


class DeleteDocumentResponse(BaseModel):
    """Delete document response."""

    doc_id: str
    deleted: bool


class ResetResponse(BaseModel):
    """Index reset response."""

    status: str
    document_count: int


class ErrorResponse(BaseModel):
    """Error payload."""

    detail: str
