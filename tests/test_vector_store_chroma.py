from __future__ import annotations

import pytest

from schoolwork_rag.retrieval.factory import create_vector_store
from tests.conftest import build_settings, make_chunk

pytest.importorskip("chromadb")


def test_chroma_store_add_search_delete(workspace_tmp_path, fake_llm_client):
    settings = build_settings(workspace_tmp_path, backend="chroma")
    store = create_vector_store(settings, fake_llm_client)
    docs = [
        make_chunk(
            document_name="lecture_markov.txt",
            chunk_index=0,
            text="A Markov chain is a stochastic process with state transitions.",
        ),
        make_chunk(
            document_name="sorting_notes.txt",
            chunk_index=0,
            text="Merge sort recursively divides an array into halves.",
        ),
    ]

    store.add_documents(docs)
    results = store.similarity_search("What is a Markov chain?", k=1)

    assert store.count() == 2
    assert results[0].metadata["document_name"] == "lecture_markov.txt"

    store.delete([str(docs[0].metadata["chunk_id"])])

    assert store.count() == 1


def test_chroma_store_lists_and_deletes_documents(workspace_tmp_path, fake_llm_client):
    settings = build_settings(workspace_tmp_path, backend="chroma")
    store = create_vector_store(settings, fake_llm_client)
    doc = make_chunk(
        document_name="probability_notes.txt",
        chunk_index=0,
        text="Probability spaces define outcomes and events.",
    )

    store.add_documents([doc])
    summaries = store.list_documents()

    assert summaries[0].document_name == "probability_notes.txt"
    assert store.delete_document(str(doc.metadata["document_id"])) is True
    assert store.count() == 0
