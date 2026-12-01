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
from fastapi.staticfiles import StaticFiles

from schoolwork_rag.api.routes import router
from schoolwork_rag.config import Settings, get_settings
from schoolwork_rag.exceptions import (
    DocumentNotFoundError,
    IndexNotBuiltError,
    OllamaUnavailableError,
    ResetDisabledError,
)
from schoolwork_rag.library import Library
from schoolwork_rag.llm.ollama_client import LLMClient, OllamaClient
from schoolwork_rag.logging_config import configure_logging, get_logger
from schoolwork_rag.tracing import setup_tracing


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | OllamaClient | None = None,
    library: Library | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings)
    setup_tracing(resolved_settings.tracing_endpoint)
    resolved_llm_client = llm_client or OllamaClient(resolved_settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            close_method = getattr(resolved_llm_client, "close", None)
            if callable(close_method):
                close_method()

    app = FastAPI(
        title="Schoolwork RAG",
        description="Local question answering over a student's course material.",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.include_router(router, prefix="/api")
    app.state.settings = resolved_settings
    app.state.llm_client = resolved_llm_client
    app.state.library = library or Library(resolved_settings)
    app.state.logger = get_logger("schoolwork_rag.api")

    _register_middleware(app)
    _register_exception_handlers(app)
    if resolved_settings.app_dir.is_dir():
        app.mount("/", StaticFiles(directory=resolved_settings.app_dir, html=True), name="app")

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

    @app.exception_handler(IndexNotBuiltError)
    async def handle_index_not_built(_: Request, exc: IndexNotBuiltError) -> JSONResponse:
        return error_response(409, str(exc))
