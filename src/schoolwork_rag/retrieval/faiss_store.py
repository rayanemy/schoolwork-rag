"""FAISS-backed vector store implementation."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import numpy.typing as npt
from langchain_core.documents import Document

from schoolwork_rag.config import Settings
from schoolwork_rag.llm.ollama_client import LLMClient
from schoolwork_rag.retrieval.common import build_document, summarize_metadatas
from schoolwork_rag.retrieval.vector_store import IndexedDocumentSummary

try:
    import faiss
except ModuleNotFoundError:  # pragma: no cover - exercised when dependency is absent.
    faiss = None  # type: ignore[assignment]


class FAISSVectorStore:
    """Persistent FAISS store backed by a local metadata snapshot."""

    backend_name = "faiss"

    def __init__(self, settings: Settings, llm_client: LLMClient) -> None:
        if faiss is None:
            raise RuntimeError(
                "FAISS backend requested but 'faiss-cpu' is not installed in this environment."
            )
        self._llm_client = llm_client
        self._index_dir = settings.faiss_index_dir
        self._index_path = self._index_dir / "index.faiss"
        self._metadata_path = self._index_dir / "metadata.json"
        self._index: Any | None = None
        self._records: dict[str, dict[str, Any]] = {}
        self._int_to_chunk: dict[int, str] = {}
        self._next_int_id = 1
        self._load_snapshot()

    def add_documents(self, docs: list[Document]) -> list[str]:
        if not docs:
            return []

        ids = [str(doc.metadata["chunk_id"]) for doc in docs]
        duplicate_ids = [chunk_id for chunk_id in ids if chunk_id in self._records]
        if duplicate_ids:
            self.delete(duplicate_ids)

        embeddings = self._normalize_embeddings(
            self._llm_client.embed_texts([doc.page_content for doc in docs])
        )
        self._ensure_index(dimensions=embeddings.shape[1])

        int_ids: list[int] = []
        for doc, chunk_id in zip(docs, ids, strict=False):
            int_id = self._next_int_id
            self._next_int_id += 1
            int_ids.append(int_id)
            self._records[chunk_id] = {
                "int_id": int_id,
                "page_content": doc.page_content,
                "metadata": dict(doc.metadata),
            }
            self._int_to_chunk[int_id] = chunk_id

        assert self._index is not None  # Narrowed by _ensure_index.
        self._index.add_with_ids(embeddings, np.asarray(int_ids, dtype=np.int64))
        self._persist()
        return ids

    def similarity_search(self, query: str, k: int) -> list[Document]:
        if self.count() == 0 or self._index is None:
            return []

        query_vector = self._normalize_embeddings([self._llm_client.embed_query(query)])
        distances, int_ids = self._index.search(query_vector, min(k, self.count()))
        output: list[Document] = []

        for score, int_id in zip(distances[0], int_ids[0], strict=False):
            if int_id < 0:
                continue
            chunk_id = self._int_to_chunk.get(int(int_id))
            if chunk_id is None:
                continue
            record = self._records.get(chunk_id)
            if record is None:
                continue
            metadata = dict(record["metadata"])
            metadata["retrieval_score"] = float(score)
            output.append(
                build_document(page_content=str(record["page_content"]), metadata=metadata)
            )
        return output

    def delete(self, ids: list[str]) -> None:
        removable = [
            self._records[chunk_id]["int_id"] for chunk_id in ids if chunk_id in self._records
        ]
        if not removable:
            return

        if self._index is not None:
            self._index.remove_ids(np.asarray(removable, dtype=np.int64))

        for chunk_id in ids:
            record = self._records.pop(chunk_id, None)
            if record is not None:
                self._int_to_chunk.pop(int(record["int_id"]), None)

        if not self._records:
            self._index = None
        self._persist()

    def count(self) -> int:
        return len(self._records)

    def list_documents(self) -> list[IndexedDocumentSummary]:
        metadatas = [
            record["metadata"]
            for record in self._records.values()
            if isinstance(record["metadata"], dict)
        ]
        return summarize_metadatas(metadatas)

    def delete_document(self, doc_id: str) -> bool:
        ids = [
            chunk_id
            for chunk_id, record in self._records.items()
            if str(record["metadata"].get("document_id", "")) == doc_id
        ]
        if not ids:
            return False
        self.delete(ids)
        return True

    def reset(self) -> None:
        self._index = None
        self._records.clear()
        self._int_to_chunk.clear()
        self._next_int_id = 1
        if self._index_path.exists():
            self._index_path.unlink()
        if self._metadata_path.exists():
            self._metadata_path.unlink()

    def _ensure_index(self, dimensions: int) -> None:
        if self._index is None:
            self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimensions))
            return
        if int(self._index.d) != dimensions:
            raise ValueError(f"Embedding dimensions changed from {self._index.d} to {dimensions}.")

    def _normalize_embeddings(self, embeddings: list[list[float]]) -> npt.NDArray[np.float32]:
        array = np.asarray(embeddings, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")
        assert faiss is not None
        faiss.normalize_L2(array)
        return array

    def _persist(self) -> None:
        self._index_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "next_int_id": self._next_int_id,
            "records": [
                {
                    "chunk_id": chunk_id,
                    "int_id": record["int_id"],
                    "page_content": record["page_content"],
                    "metadata": record["metadata"],
                }
                for chunk_id, record in self._records.items()
            ],
        }
        self._metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if self._index is None or not self._records:
            if self._index_path.exists():
                self._index_path.unlink()
            return

        assert faiss is not None
        faiss.write_index(self._index, str(self._index_path))

    def _load_snapshot(self) -> None:
        if self._metadata_path.exists():
            payload = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            self._next_int_id = int(payload.get("next_int_id", 1))
            records = payload.get("records", [])
            if isinstance(records, list):
                for raw_record in records:
                    if not isinstance(raw_record, dict):
                        continue
                    chunk_id = str(raw_record.get("chunk_id", ""))
                    if not chunk_id:
                        continue
                    int_id = int(raw_record.get("int_id", 0))
                    metadata = raw_record.get("metadata", {})
                    if not isinstance(metadata, dict):
                        metadata = {}
                    self._records[chunk_id] = {
                        "int_id": int_id,
                        "page_content": str(raw_record.get("page_content", "")),
                        "metadata": metadata,
                    }
                    self._int_to_chunk[int_id] = chunk_id

        if self._index_path.exists():
            assert faiss is not None
            self._index = faiss.read_index(str(self._index_path))
