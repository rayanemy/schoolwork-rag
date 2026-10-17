"""General utility helpers."""

from __future__ import annotations

import unicodedata
from pathlib import Path


def canonical_name(name: str) -> str:
    """The same name whatever the way its accents are encoded.

    Files downloaded from Moodle can spell "é" as one character or as "e" plus an accent mark: both
    look identical but are different strings, so names are put in NFC form before any comparison.
    """
    return unicodedata.normalize("NFC", name)


def corpus_name(path: Path, root: Path) -> str:
    """Canonical path of a file relative to the corpus folder, with forward slashes."""
    return canonical_name(path.relative_to(root).as_posix())
