from __future__ import annotations

from langchain_core.documents import Document

from schoolwork_rag.ingestion.splitter import DocumentSplitter
from tests.conftest import build_settings


def test_splitter_breaks_long_documents(workspace_tmp_path):
    settings = build_settings(workspace_tmp_path, chunk_size=80, chunk_overlap=10)
    splitter = DocumentSplitter(settings)
    document = Document(page_content=("Markov chains are useful. " * 20).strip(), metadata={})

    chunks = splitter.split_documents([document])

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 90 for chunk in chunks)


def test_splitter_preserves_metadata(workspace_tmp_path):
    settings = build_settings(workspace_tmp_path, chunk_size=60, chunk_overlap=10)
    splitter = DocumentSplitter(settings)
    document = Document(
        page_content=("Probability theory. " * 15).strip(), metadata={"page_number": 3}
    )

    chunks = splitter.split_documents([document])

    assert chunks[0].metadata["page_number"] == 3
