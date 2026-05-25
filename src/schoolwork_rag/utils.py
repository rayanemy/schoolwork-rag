"""General utility helpers."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime


def utcnow_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(tz=UTC).isoformat()


def build_document_id(document_name: str) -> str:
    """Build a stable human-readable identifier for a document name."""
    normalized = document_name.strip().lower().replace(" ", "-")
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:10]
    safe_name = "".join(ch for ch in normalized if ch.isalnum() or ch in {"-", "_", "."})
    return f"{safe_name}-{digest}"
