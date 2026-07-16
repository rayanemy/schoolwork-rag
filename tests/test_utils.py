import unicodedata
from pathlib import Path

from schoolwork_rag.utils import build_document_id, canonical_name, corpus_name

COMPOSED = "Spécification.pdf"
DECOMPOSED = unicodedata.normalize("NFD", COMPOSED)


def test_both_accent_encodings_give_the_same_name() -> None:
    assert COMPOSED != DECOMPOSED
    assert canonical_name(DECOMPOSED) == canonical_name(COMPOSED) == COMPOSED


def test_both_accent_encodings_give_the_same_document_id() -> None:
    assert build_document_id(DECOMPOSED) == build_document_id(COMPOSED)


def test_corpus_names_are_relative_with_forward_slashes() -> None:
    root = Path("C:/Exams")

    assert corpus_name(root / "IE SGBD" / "TP3" / DECOMPOSED, root) == f"IE SGBD/TP3/{COMPOSED}"
