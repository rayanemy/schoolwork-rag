"""Custom domain exceptions."""

from __future__ import annotations


class RagSchoolworkError(Exception):
    """Base exception for the project."""


class OllamaUnavailableError(RagSchoolworkError):
    """Raised when Ollama cannot be reached."""


class DocumentNotFoundError(RagSchoolworkError):
    """Raised when a document or page is not in the corpus."""


class ResetDisabledError(RagSchoolworkError):
    """Raised when re-indexing is requested but disabled in configuration."""


class IndexNotBuiltError(RagSchoolworkError):
    """Raised when the course index is needed before it was built."""
