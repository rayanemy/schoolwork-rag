"""Document ingestion pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from schoolwork_rag.exceptions import EmptyIngestionError, InvalidBatchPathError
from schoolwork_rag.ingestion.loaders import discover_supported_files, load_documents
from schoolwork_rag.ingestion.splitter import DocumentSplitter
from schoolwork_rag.retrieval.vector_store import VectorStore
from schoolwork_rag.utils import build_document_id, utcnow_iso


@dataclass(slots=True)
class IngestionResult:
    """Result of ingesting one document."""

    doc_id: str
    document_name: str
    chunk_count: int
    ingested_at: str


class IngestionPipeline:
    """Load, split, annotate, and store documents."""

    def __init__(self, vector_store: VectorStore, splitter: DocumentSplitter) -> None:
        self._vector_store = vector_store
        self._splitter = splitter

    def ingest_file(self, file_path: Path, document_name: str | None = None) -> IngestionResult:
        """Ingest a single file into the vector store."""
        if not file_path.exists() or not file_path.is_file():
            raise InvalidBatchPathError(f"File does not exist: {file_path}")

        resolved_name = document_name or file_path.name
        document_id = build_document_id(resolved_name)
        raw_documents = load_documents(file_path)
        if not raw_documents:
            raise EmptyIngestionError(f"No content could be loaded from {resolved_name}.")

        prepared_documents = self._prepare_documents(
            raw_documents=raw_documents,
            file_path=file_path,
            document_id=document_id,
            document_name=resolved_name,
        )
        split_documents = self._splitter.split_documents(prepared_documents)
        if not split_documents:
            raise EmptyIngestionError(f"No chunks could be created from {resolved_name}.")

        ingested_at = utcnow_iso()
        chunked_documents = self._annotate_chunks(
            documents=split_documents,
            document_id=document_id,
            document_name=resolved_name,
            ingested_at=ingested_at,
        )
        self._vector_store.delete_document(document_id)
        self._vector_store.add_documents(chunked_documents)

        return IngestionResult(
            doc_id=document_id,
            document_name=resolved_name,
            chunk_count=len(chunked_documents),
            ingested_at=ingested_at,
        )

    def ingest_directory(self, directory: Path) -> list[IngestionResult]:
        """Ingest every supported file in a directory tree."""
        if not directory.exists() or not directory.is_dir():
            raise InvalidBatchPathError(f"Directory does not exist: {directory}")

        files = discover_supported_files(directory)
        return [self.ingest_file(file_path=path) for path in files]

    @staticmethod
    def _prepare_documents(
        raw_documents: list[Document],
        file_path: Path,
        document_id: str,
        document_name: str,
    ) -> list[Document]:
        prepared: list[Document] = []
        for raw_document in raw_documents:
            metadata = dict(raw_document.metadata)
            metadata["source"] = str(file_path)
            metadata["document_id"] = document_id
            metadata["document_name"] = document_name
            metadata["page_number"] = _extract_page_number(metadata)
            prepared.append(Document(page_content=raw_document.page_content, metadata=metadata))
        return prepared

    @staticmethod
    def _annotate_chunks(
        documents: list[Document],
        document_id: str,
        document_name: str,
        ingested_at: str,
    ) -> list[Document]:
        annotated: list[Document] = []
        for index, document in enumerate(documents):
            metadata = dict(document.metadata)
            metadata["document_id"] = document_id
            metadata["document_name"] = document_name
            metadata["chunk_index"] = index
            metadata["chunk_id"] = f"{document_name}::chunk_{index}"
            metadata["ingested_at"] = ingested_at
            metadata["page_number"] = _extract_page_number(metadata)
            annotated.append(Document(page_content=document.page_content, metadata=metadata))
        return annotated


def _extract_page_number(metadata: dict[str, object]) -> int | None:
    """Normalize page metadata into 1-based numbering when available."""
    for key in ("page_number", "page"):
        value = metadata.get(key)
        if isinstance(value, int):
            return value if key == "page_number" else value + 1
        if isinstance(value, str) and value.isdigit():
            numeric = int(value)
            return numeric if key == "page_number" else numeric + 1
    return None
