"""General utility helpers."""

from __future__ import annotations

import hashlib
import unicodedata
from datetime import UTC, datetime
from pathlib import Path


def utcnow_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(tz=UTC).isoformat()


def canonical_name(name: str) -> str:
    """The same name whatever the way its accents are encoded.

    Files downloaded from Moodle can spell "é" as one character or as "e" plus an accent mark: both
    look identical but are different strings, so names are put in NFC form before any comparison.
    """
    return unicodedata.normalize("NFC", name)


def corpus_name(path: Path, root: Path) -> str:
    """Canonical path of a file relative to the corpus folder, with forward slashes."""
    return canonical_name(path.relative_to(root).as_posix())


def build_document_id(document_name: str) -> str:
    """Build a stable human-readable identifier for a document name."""
    normalized = canonical_name(document_name).strip().lower().replace(" ", "-")
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:10]
    safe_name = "".join(ch for ch in normalized if ch.isalnum() or ch in {"-", "_", "."})
    return f"{safe_name}-{digest}"
