from __future__ import annotations

from schoolwork_rag.ingestion.pipeline import IngestionPipeline
from schoolwork_rag.ingestion.splitter import DocumentSplitter
from schoolwork_rag.retrieval.factory import create_vector_store
from tests.conftest import build_settings


def test_pipeline_reingests_document_idempotently(workspace_tmp_path, fake_llm_client):
    settings = build_settings(workspace_tmp_path, backend="faiss")
    store = create_vector_store(settings, fake_llm_client)
    pipeline = IngestionPipeline(vector_store=store, splitter=DocumentSplitter(settings))
    file_path = workspace_tmp_path / "lecture.txt"
    file_path.write_text("Markov chains model random state transitions.", encoding="utf-8")

    first = pipeline.ingest_file(file_path)
    file_path.write_text(
        "Markov chains model random state transitions with probabilities.", encoding="utf-8"
    )
    second = pipeline.ingest_file(file_path)

    assert first.doc_id == second.doc_id
    assert len(store.list_documents()) == 1
