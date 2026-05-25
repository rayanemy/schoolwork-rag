from __future__ import annotations

import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.documents import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from schoolwork_rag.agent.graph import RetrievalAgent
from schoolwork_rag.api.main import create_app
from schoolwork_rag.config import Settings
from schoolwork_rag.ingestion.pipeline import IngestionPipeline
from schoolwork_rag.ingestion.splitter import DocumentSplitter
from schoolwork_rag.llm.ollama_client import AnswerResult, ChunkGrade, RouteDecision
from schoolwork_rag.retrieval.factory import create_vector_store
from schoolwork_rag.utils import utcnow_iso


class FakeLLMClient:
    def check_health(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_text(text)

    def route_question(self, question: str) -> RouteDecision:
        lowered = question.lower()
        if "weather" in lowered or "capital of france" in lowered:
            return RouteDecision(decision="out_of_scope", reason="Not about indexed documents.")
        if "summarize" in lowered or "overview" in lowered:
            return RouteDecision(decision="summarization", reason="Broad synthesis request.")
        return RouteDecision(decision="factual_query", reason="Specific factual lookup.")

    def grade_chunk(self, question: str, chunk: Document) -> ChunkGrade:
        question_tokens = _keywords(question)
        chunk_tokens = _keywords(chunk.page_content)
        overlap = question_tokens & chunk_tokens
        if overlap:
            return ChunkGrade(relevant=True, score=0.9, reason="Shared key topic terms.")
        return ChunkGrade(relevant=False, score=0.1, reason="No meaningful keyword overlap.")

    def rewrite_query(self, question: str) -> str:
        return f"{question} lecture notes"

    def answer_question(self, question: str, contexts: Sequence[Document]) -> AnswerResult:
        if not contexts:
            return AnswerResult(
                answer="I couldn't find enough support in the indexed documents to answer that.",
                tokens_used=12,
            )
        source = contexts[0]
        document_name = str(source.metadata.get("document_name", "unknown"))
        excerpt = source.page_content.split(".")[0].strip()
        return AnswerResult(
            answer=f"Based on [Source 1] from {document_name}, {excerpt}.",
            tokens_used=42,
        )

    @staticmethod
    def _embed_text(text: str) -> list[float]:
        lowered = text.lower()
        features = [
            lowered.count("markov"),
            lowered.count("chain"),
            lowered.count("graph"),
            lowered.count("probability"),
            lowered.count("algorithm"),
            lowered.count("sorting"),
            max(len(lowered.split()), 1),
        ]
        return [float(value) for value in features]


def build_settings(tmp_path: Path, backend: str = "faiss", **overrides: object) -> Settings:
    payload: dict[str, object] = {
        "env": "test",
        "pretty_logs": True,
        "enable_reset": True,
        "allow_batch_ingest": True,
        "vector_backend": backend,
        "vector_collection": f"test-{backend}",
        "data_dir": tmp_path / "data",
        "upload_dir": tmp_path / "uploads",
        "chroma_persist_dir": tmp_path / "chroma",
        "faiss_index_dir": tmp_path / "faiss",
        "chunk_size": 120,
        "chunk_overlap": 20,
        "default_top_k": 4,
        "max_top_k": 6,
        "grading_threshold": 0.5,
        "retry_min_relevant": 1,
        "max_retries": 1,
    }
    payload.update(overrides)
    settings = Settings(
        **payload,
    )
    settings.ensure_directories()
    return settings


def build_test_app(tmp_path: Path, backend: str = "faiss"):
    settings = build_settings(tmp_path, backend=backend)
    llm_client = FakeLLMClient()
    vector_store = create_vector_store(settings, llm_client)
    splitter = DocumentSplitter(settings)
    ingestion_pipeline = IngestionPipeline(vector_store=vector_store, splitter=splitter)
    retrieval_agent = RetrievalAgent(
        settings=settings,
        vector_store=vector_store,
        llm_client=llm_client,
    )
    return create_app(
        settings=settings,
        llm_client=llm_client,
        vector_store=vector_store,
        ingestion_pipeline=ingestion_pipeline,
        retrieval_agent=retrieval_agent,
    )


def make_chunk(
    *,
    document_name: str,
    chunk_index: int,
    text: str,
    document_id: str | None = None,
    page_number: int | None = 1,
) -> Document:
    resolved_document_id = document_id or f"{document_name}-id"
    return Document(
        page_content=text,
        metadata={
            "document_id": resolved_document_id,
            "document_name": document_name,
            "chunk_id": f"{document_name}::chunk_{chunk_index}",
            "chunk_index": chunk_index,
            "page_number": page_number,
            "ingested_at": utcnow_iso(),
        },
    )


@pytest.fixture
def fake_llm_client() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def workspace_tmp_path(request: pytest.FixtureRequest) -> Path:
    base = PROJECT_ROOT / "test-artifacts" / "workspace_tmp"
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{request.node.name}-{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _keywords(text: str) -> set[str]:
    return {
        token.strip(".,!?;:()[]{}").lower() for token in text.split() if token.strip(".,!?;:()[]{}")
    }
