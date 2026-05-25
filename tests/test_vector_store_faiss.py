from __future__ import annotations

import pytest

from schoolwork_rag.retrieval.factory import create_vector_store
from tests.conftest import build_settings, make_chunk

pytest.importorskip("faiss")


def test_faiss_store_add_search_and_snapshot(workspace_tmp_path, fake_llm_client):
    settings = build_settings(workspace_tmp_path, backend="faiss")
    store = create_vector_store(settings, fake_llm_client)
    doc = make_chunk(
        document_name="lecture_markov.txt",
        chunk_index=0,
        text="Markov chains model memoryless state transitions in probability.",
    )

    store.add_documents([doc])
    reloaded = create_vector_store(settings, fake_llm_client)
    results = reloaded.similarity_search("Explain Markov chains", k=1)

    assert reloaded.count() == 1
    assert results[0].metadata["document_name"] == "lecture_markov.txt"


def test_faiss_store_delete_document_and_reset(workspace_tmp_path, fake_llm_client):
    settings = build_settings(workspace_tmp_path, backend="faiss")
    store = create_vector_store(settings, fake_llm_client)
    doc = make_chunk(
        document_name="graphs.txt",
        chunk_index=0,
        text="Graphs contain vertices and edges.",
    )

    store.add_documents([doc])
    assert store.delete_document(str(doc.metadata["document_id"])) is True
    assert store.count() == 0

    store.add_documents([doc])
    store.reset()

    assert store.count() == 0
