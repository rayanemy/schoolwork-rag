"""Read course files page by page, and describe where each page comes from.

PDF pages keep their own text; pages with almost none (scans, image-only slides) are read by a
vision model instead. Code and notes become a single page each.
"""

from __future__ import annotations

import hashlib
import html
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from schoolwork_rag.utils import corpus_name

PDF = {".pdf"}
TEXT = {".txt", ".md", ".sql", ".cpp", ".h", ".py", ".m", ".html"}
# below this many characters, a pdf page is treated as an image (scan, figure, title slide)
MIN_TEXT_CHARS = 100
# text files bigger than this are data dumps (e.g. thousands of sql inserts), not course content
MAX_TEXT_BYTES = 200_000

# checked in order: the first match wins ("Guide_Examen" is an ai guide, not an exam)
DOCUMENT_TYPES = [
    ("correction", r"corrig|correction"),
    ("ai guide", r"guide_|fiche_|cheatsheet|cahier_exercices|etude|étude"),
    ("exam", r"exam|sujet ?20|ds_tsi|ds[ _]blanc|consignes ds"),
    ("quiz", r"qcm|mcq"),
    ("lab", r"\btp|labs?\b|labs-"),
    ("exercises", r"\btd|exercice"),
    ("reference", r"datasheet|msp430x4xx|motherboard"),
    ("notes", r"\.(txt|md)$"),
    ("code", r"\.(sql|cpp|h|py|m)$"),
]


@dataclass(slots=True)
class Page:
    doc: str
    page: int | None
    text: str
    source: str = "text"  # "text" when read from the file, "vision" when read from an image
    metadata: dict[str, str] = field(default_factory=dict)


def describe(doc: str) -> dict[str, str]:
    """Course and document type, from the folder and file names (e.g. "IE AO/PastExams/...")."""
    folder = doc.split("/")[0]
    course = re.sub(r"^IE\s+|\s*\(done\)$", "", folder, flags=re.IGNORECASE).strip()
    lowered = doc.lower()
    doc_type = next(
        (name for name, pattern in DOCUMENT_TYPES if re.search(pattern, lowered)), "lecture"
    )
    return {
        "course": course,
        "course_done": str("(done)" in folder.lower()).lower(),
        "doc_type": doc_type,
    }


def supported(path: Path) -> bool:
    suffix = path.suffix.lower()
    return suffix in PDF or (suffix in TEXT and path.stat().st_size <= MAX_TEXT_BYTES)


def read_pdf(path: Path, doc: str, read_image: Callable[[bytes], str] | None) -> list[Page]:
    pages = []
    with pymupdf.open(path) as document:
        for number, pdf_page in enumerate(document, 1):
            text = pdf_page.get_text().strip()
            source = "text"
            if len(text) < MIN_TEXT_CHARS and read_image is not None:
                zoom = 1100 / pdf_page.rect.width
                image = pdf_page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes(
                    "jpeg", jpg_quality=85
                )
                text, source = read_image(image), "vision"
            pages.append(Page(doc=doc, page=number, text=text, source=source))
    return pages


def read_text_file(path: Path, doc: str) -> Page:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".html":
        text = re.sub(r"(?s)<(script|style)\b.*?</\1>", " ", text)
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
        text = re.sub(r"[ \t]+", " ", text)
    return Page(doc=doc, page=None, text=text.strip())


def read_corpus(
    root: Path,
    read_image: Callable[[bytes], str] | None = None,
    skip: Callable[[str], bool] = lambda doc: False,
) -> tuple[list[Page], dict[str, list[str]]]:
    """Every readable page under root, without exact duplicates.

    Returns the pages and, for each document kept, the copies of it that were dropped (the same
    file in two folders, or a "(1)" download), so that a citation can still point to them.
    """
    pages: list[Page] = []
    copies: dict[str, list[str]] = {}
    kept_by_hash: dict[str, str] = {}
    # shortest paths first: "Cours.pdf" is kept rather than "CPP/Cours.pdf" or "Cours (1).pdf"
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and supported(p)),
        key=lambda p: (len(str(p)), str(p)),
    )
    for path in files:
        doc = corpus_name(path, root)
        if skip(doc):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in kept_by_hash:
            copies.setdefault(kept_by_hash[digest], []).append(doc)
            continue
        kept_by_hash[digest] = doc
        document_pages = (
            read_pdf(path, doc, read_image)
            if path.suffix.lower() in PDF
            else [read_text_file(path, doc)]
        )
        info = describe(doc)
        for page in document_pages:
            page.metadata = info
            if page.text:
                pages.append(page)
    return pages, copies
