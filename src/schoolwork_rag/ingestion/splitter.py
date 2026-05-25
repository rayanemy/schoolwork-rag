"""Wrapper around the recursive text splitter."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from schoolwork_rag.config import Settings


class DocumentSplitter:
    """Project-level wrapper for document chunking."""

    def __init__(self, settings: Settings) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            add_start_index=True,
        )

    def split_documents(self, documents: Sequence[Document]) -> list[Document]:
        """Split documents into retrieval-ready chunks."""
        return list(self._splitter.split_documents(documents))
