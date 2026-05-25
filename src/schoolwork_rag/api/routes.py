"""FastAPI route definitions."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import APIRouter, File, Request, UploadFile

from schoolwork_rag.api.schemas import (
    AskRequest,
    AskResponse,
    BatchIngestRequest,
    BatchIngestResponse,
    DeleteDocumentResponse,
    DocumentSummaryResponse,
    HealthResponse,
    IngestResponse,
    ResetResponse,
    SourceChunkResponse,
)
from schoolwork_rag.exceptions import (
    BatchIngestDisabledError,
    DocumentNotFoundError,
    ResetDisabledError,
)
from schoolwork_rag.ingestion.pipeline import IngestionResult

router = APIRouter()
INGEST_FILE = File(...)


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Liveness and readiness status."""
    state = request.app.state
    ollama_available = state.llm_client.check_health()
    document_count = state.vector_store.count()
    return HealthResponse(
        status="ok" if ollama_available else "degraded",
        ollama_available=ollama_available,
        vector_backend=state.vector_store.backend_name,
        document_count=document_count,
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(request: Request, file: UploadFile = INGEST_FILE) -> IngestResponse:
    """Ingest one uploaded document."""
    state = request.app.state
    filename = Path(file.filename or f"upload-{uuid4().hex}.txt").name
    destination = state.settings.upload_dir / filename
    destination.write_bytes(await file.read())
    result = state.ingestion_pipeline.ingest_file(destination, document_name=filename)
    return _to_ingest_response(result)


@router.post("/ingest/batch", response_model=BatchIngestResponse)
def ingest_batch(request: Request, payload: BatchIngestRequest) -> BatchIngestResponse:
    """Ingest a directory of supported files."""
    state = request.app.state
    if not state.settings.allow_batch_ingest:
        raise BatchIngestDisabledError("Batch ingest is disabled by configuration.")
    directory = Path(payload.path).expanduser().resolve()
    results = state.ingestion_pipeline.ingest_directory(directory)
    return BatchIngestResponse(
        ingested=[_to_ingest_response(result) for result in results],
        total_documents=len(results),
    )


@router.post("/ask", response_model=AskResponse)
def ask_question(request: Request, payload: AskRequest) -> AskResponse:
    """Run the LangGraph retrieval flow."""
    state = request.app.state
    started_at = perf_counter()
    outcome = state.retrieval_agent.run(question=payload.question, k=payload.k)
    elapsed_ms = int((perf_counter() - started_at) * 1000)
    sources = [
        SourceChunkResponse(
            document=str(source.metadata.get("document_name", "unknown")),
            chunk_id=str(source.metadata.get("chunk_id", "unknown")),
            page=int(source.metadata["page_number"])
            if source.metadata.get("page_number") is not None
            else None,
            text=source.page_content,
            relevance_score=float(source.metadata.get("relevance_score", 0.0)),
        )
        for source in outcome.sources
    ]
    return AskResponse(
        answer=outcome.answer,
        sources=sources,
        retrieval_steps=outcome.retrieval_steps,
        elapsed_ms=elapsed_ms,
    )


@router.get("/documents", response_model=list[DocumentSummaryResponse])
def list_documents(request: Request) -> list[DocumentSummaryResponse]:
    """List documents currently stored in the index."""
    state = request.app.state
    return [
        DocumentSummaryResponse(
            doc_id=document.doc_id,
            document_name=document.document_name,
            chunk_count=document.chunk_count,
            ingested_at=document.ingested_at,
        )
        for document in state.vector_store.list_documents()
    ]


@router.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse)
def delete_document(request: Request, doc_id: str) -> DeleteDocumentResponse:
    """Delete one document from the vector store."""
    state = request.app.state
    deleted = state.vector_store.delete_document(doc_id)
    if not deleted:
        raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")
    return DeleteDocumentResponse(doc_id=doc_id, deleted=True)


@router.post("/reset", response_model=ResetResponse)
def reset_index(request: Request) -> ResetResponse:
    """Clear the active index."""
    state = request.app.state
    if not state.settings.enable_reset:
        raise ResetDisabledError("Reset is disabled by configuration.")
    state.vector_store.reset()
    return ResetResponse(status="reset", document_count=state.vector_store.count())


def _to_ingest_response(result: IngestionResult) -> IngestResponse:
    return IngestResponse(
        doc_id=result.doc_id,
        document_name=result.document_name,
        chunk_count=result.chunk_count,
        ingested_at=result.ingested_at,
    )
