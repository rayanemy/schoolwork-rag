"""Chroma-backed vector store implementation."""

from __future__ import annotations

from typing import Any, cast

import chromadb
import numpy as np
from chromadb.api.types import IncludeMetadataDocuments, IncludeMetadataDocumentsDistances
from langchain_core.documents import Document

from schoolwork_rag.config import Settings
from schoolwork_rag.llm.ollama_client import LLMClient
from schoolwork_rag.retrieval.common import build_document, sanitize_metadata, summarize_metadatas
from schoolwork_rag.retrieval.vector_store import IndexedDocumentSummary


class ChromaVectorStore:
    """Persistent Chroma-based vector store."""

    backend_name = "chroma"

    def __init__(self, settings: Settings, llm_client: LLMClient) -> None:
        self._settings = settings
        self._llm_client = llm_client
        self._client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=settings.vector_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, docs: list[Document]) -> list[str]:
        if not docs:
            return []
        ids = [str(doc.metadata["chunk_id"]) for doc in docs]
        documents = [doc.page_content for doc in docs]
        embeddings = np.asarray(self._llm_client.embed_texts(documents), dtype=np.float32)
        metadatas = [sanitize_metadata(doc.metadata) for doc in docs]
        self._collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=cast(Any, metadatas),
            embeddings=embeddings,
        )
        return ids

    def similarity_search(self, query: str, k: int) -> list[Document]:
        if self.count() == 0:
            return []
        results = cast(
            dict[str, Any],
            self._collection.query(
                query_embeddings=np.asarray(
                    [self._llm_client.embed_query(query)], dtype=np.float32
                ),
                n_results=k,
                include=IncludeMetadataDocumentsDistances,
            ),
        )
        documents = self._extract_nested_list(results, "documents")
        metadatas = self._extract_nested_list(results, "metadatas")
        distances = self._extract_nested_list(results, "distances")

        output: list[Document] = []
        for page_content, metadata, distance in zip(documents, metadatas, distances, strict=False):
            merged_metadata = dict(metadata)
            merged_metadata["retrieval_score"] = max(0.0, 1.0 - float(distance))
            output.append(build_document(page_content=page_content, metadata=merged_metadata))
        return output

    def delete(self, ids: list[str]) -> None:
        if ids:
            self._collection.delete(ids=ids)

    def count(self) -> int:
        return int(self._collection.count())

    def list_documents(self) -> list[IndexedDocumentSummary]:
        if self.count() == 0:
            return []
        results = cast(dict[str, Any], self._collection.get(include=IncludeMetadataDocuments))
        raw_metadatas = results.get("metadatas") or []
        metadatas = [metadata for metadata in raw_metadatas if isinstance(metadata, dict)]
        return summarize_metadatas(metadatas)

    def delete_document(self, doc_id: str) -> bool:
        results = cast(dict[str, Any], self._collection.get(where={"document_id": doc_id}))
        raw_ids = results.get("ids", [])
        ids = [value for value in raw_ids if isinstance(value, str)]
        if not ids:
            return False
        self._collection.delete(ids=ids)
        return True

    def reset(self) -> None:
        try:
            self._client.delete_collection(name=self._settings.vector_collection)
        except ValueError:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self._settings.vector_collection,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _extract_nested_list(results: dict[str, Any], key: str) -> list[Any]:
        values = results.get(key, [])
        if not isinstance(values, list) or not values:
            return []
        first = values[0]
        if not isinstance(first, list):
            return []
        return first
