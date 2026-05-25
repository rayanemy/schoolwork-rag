"""Document loaders for supported file types."""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredMarkdownLoader
from langchain_core.documents import Document

from schoolwork_rag.exceptions import UnsupportedFileTypeError

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_documents(file_path: Path) -> list[Document]:
    """Load a supported document into LangChain documents."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()
    if suffix == ".txt":
        return TextLoader(str(file_path), encoding="utf-8").load()
    if suffix == ".md":
        try:
            return UnstructuredMarkdownLoader(str(file_path), mode="single").load()
        except (LookupError, ModuleNotFoundError):
            # Unstructured markdown parsing may depend on optional local NLP data or parser
            # packages that are unavailable in CI or lightweight environments.
            return TextLoader(str(file_path), encoding="utf-8").load()
    raise UnsupportedFileTypeError(f"Unsupported file type: {file_path.suffix}")


def discover_supported_files(directory: Path) -> list[Path]:
    """Recursively discover supported files in a directory."""
    return sorted(
        [
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    )
