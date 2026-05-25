"""Shared retrieval helpers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from langchain_core.documents import Document

from schoolwork_rag.retrieval.vector_store import IndexedDocumentSummary


def sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert metadata into Chroma-safe scalar values."""
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, str | int | float | bool):
            sanitized[key] = value
        else:
            sanitized[key] = str(value)
    return sanitized


def build_document(page_content: str, metadata: dict[str, Any]) -> Document:
    """Create a LangChain document with a copied metadata dict."""
    return Document(page_content=page_content, metadata=dict(metadata))


def summarize_metadatas(metadatas: Iterable[dict[str, Any]]) -> list[IndexedDocumentSummary]:
    """Aggregate chunk metadata into document-level summaries."""
    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"document_name": "", "chunk_count": 0, "ingested_at": ""}
    )

    for metadata in metadatas:
        doc_id = str(metadata.get("document_id", ""))
        if not doc_id:
            continue
        entry = grouped[doc_id]
        entry["document_name"] = str(metadata.get("document_name", entry["document_name"]))
        entry["chunk_count"] = int(entry["chunk_count"]) + 1
        ingested_at = str(metadata.get("ingested_at", ""))
        if ingested_at > str(entry["ingested_at"]):
            entry["ingested_at"] = ingested_at

    return sorted(
        [
            IndexedDocumentSummary(
                doc_id=doc_id,
                document_name=str(entry["document_name"]),
                chunk_count=int(entry["chunk_count"]),
                ingested_at=str(entry["ingested_at"]),
            )
            for doc_id, entry in grouped.items()
        ],
        key=lambda item: item.document_name.lower(),
    )
