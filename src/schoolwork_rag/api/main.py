"""FastAPI app factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Any
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from schoolwork_rag.agent.graph import RetrievalAgent
from schoolwork_rag.api.routes import router
from schoolwork_rag.config import Settings, get_settings
from schoolwork_rag.exceptions import (
    BatchIngestDisabledError,
    DocumentNotFoundError,
    EmptyIngestionError,
    InvalidBatchPathError,
    OllamaUnavailableError,
    ResetDisabledError,
    UnsupportedFileTypeError,
)
from schoolwork_rag.ingestion.pipeline import IngestionPipeline
from schoolwork_rag.ingestion.splitter import DocumentSplitter
from schoolwork_rag.llm.ollama_client import LLMClient, OllamaClient
from schoolwork_rag.logging_config import configure_logging, get_logger
from schoolwork_rag.retrieval.factory import create_vector_store
from schoolwork_rag.retrieval.vector_store import VectorStore


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | OllamaClient | None = None,
    vector_store: VectorStore | None = None,
    ingestion_pipeline: IngestionPipeline | None = None,
    retrieval_agent: RetrievalAgent | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings)

    resolved_llm_client = llm_client or OllamaClient(resolved_settings)
    resolved_vector_store = vector_store or create_vector_store(
        resolved_settings, resolved_llm_client
    )
    splitter = DocumentSplitter(resolved_settings)
    resolved_ingestion_pipeline = ingestion_pipeline or IngestionPipeline(
        vector_store=resolved_vector_store,
        splitter=splitter,
    )
    resolved_retrieval_agent = retrieval_agent or RetrievalAgent(
        settings=resolved_settings,
        vector_store=resolved_vector_store,
        llm_client=resolved_llm_client,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            close_method = getattr(resolved_llm_client, "close", None)
            if callable(close_method):
                close_method()

    app = FastAPI(
        title="RAG Schoolwork",
        description="Local document question answering for school materials.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    app.state.settings = resolved_settings
    app.state.llm_client = resolved_llm_client
    app.state.vector_store = resolved_vector_store
    app.state.ingestion_pipeline = resolved_ingestion_pipeline
    app.state.retrieval_agent = resolved_retrieval_agent
    app.state.logger = get_logger("schoolwork_rag.api")

    _register_middleware(app)
    _register_exception_handlers(app)

    return app


def _register_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Any,
    ) -> JSONResponse | Any:
        request_id = request.headers.get("x-request-id", uuid4().hex)
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        started_at = perf_counter()
        response = await call_next(request)
        elapsed_ms = int((perf_counter() - started_at) * 1000)
        response.headers["X-Request-ID"] = request_id

        logger = app.state.logger.bind(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            elapsed_ms=elapsed_ms,
        )
        logger.info("request_completed")
        return response


def _register_exception_handlers(app: FastAPI) -> None:
    def error_response(status_code: int, detail: str) -> JSONResponse:
        return JSONResponse(status_code=status_code, content={"detail": detail})

    @app.exception_handler(OllamaUnavailableError)
    async def handle_ollama_error(_: Request, exc: OllamaUnavailableError) -> JSONResponse:
        return error_response(503, str(exc))

    @app.exception_handler(DocumentNotFoundError)
    async def handle_document_not_found(_: Request, exc: DocumentNotFoundError) -> JSONResponse:
        return error_response(404, str(exc))

    @app.exception_handler(ResetDisabledError)
    async def handle_reset_disabled(_: Request, exc: ResetDisabledError) -> JSONResponse:
        return error_response(403, str(exc))

    @app.exception_handler(BatchIngestDisabledError)
    async def handle_batch_disabled(_: Request, exc: BatchIngestDisabledError) -> JSONResponse:
        return error_response(403, str(exc))

    @app.exception_handler(UnsupportedFileTypeError)
    async def handle_unsupported_type(_: Request, exc: UnsupportedFileTypeError) -> JSONResponse:
        return error_response(400, str(exc))

    @app.exception_handler(InvalidBatchPathError)
    async def handle_invalid_path(_: Request, exc: InvalidBatchPathError) -> JSONResponse:
        return error_response(400, str(exc))

    @app.exception_handler(EmptyIngestionError)
    async def handle_empty_ingestion(_: Request, exc: EmptyIngestionError) -> JSONResponse:
        return error_response(400, str(exc))
