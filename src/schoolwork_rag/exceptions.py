"""Custom domain exceptions."""

from __future__ import annotations


class RagSchoolworkError(Exception):
    """Base exception for the project."""


class UnsupportedFileTypeError(RagSchoolworkError):
    """Raised when a loader does not support a file extension."""


class OllamaUnavailableError(RagSchoolworkError):
    """Raised when Ollama cannot be reached."""


class DocumentNotFoundError(RagSchoolworkError):
    """Raised when a document identifier is missing from the index."""


class ResetDisabledError(RagSchoolworkError):
    """Raised when a reset is requested but disabled in configuration."""


class BatchIngestDisabledError(RagSchoolworkError):
    """Raised when batch ingest is disabled by configuration."""


class InvalidBatchPathError(RagSchoolworkError):
    """Raised when a batch ingest path does not exist or is invalid."""


class EmptyIngestionError(RagSchoolworkError):
    """Raised when a file could not produce ingestible content."""


class IndexNotBuiltError(RagSchoolworkError):
    """Raised when the course index is needed before it was built."""
