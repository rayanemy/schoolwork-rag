"""Vector store protocol and shared models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from langchain_core.documents import Document


@dataclass(slots=True)
class IndexedDocumentSummary:
    """A document listed from the index."""

    doc_id: str
    document_name: str
    chunk_count: int
    ingested_at: str


class VectorStore(Protocol):
    """Shared vector store contract."""

    backend_name: str

    def add_documents(self, docs: list[Document]) -> list[str]:
        """Insert chunked documents into the store."""

    def similarity_search(self, query: str, k: int) -> list[Document]:
        """Return the most relevant documents for a query."""

    def delete(self, ids: list[str]) -> None:
        """Delete by chunk identifier."""

    def count(self) -> int:
        """Return the number of stored chunks."""

    def list_documents(self) -> list[IndexedDocumentSummary]:
        """Return indexed document summaries."""

    def delete_document(self, doc_id: str) -> bool:
        """Delete all chunks for a document and return whether anything was removed."""

    def reset(self) -> None:
        """Clear the index."""
