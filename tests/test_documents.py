from pathlib import Path

import pymupdf

from schoolwork_rag.ingestion.documents import describe, read_corpus, read_pdf, read_text_file


def test_course_and_document_type_come_from_the_path() -> None:
    assert describe("IE AO/PastExams/2024-25-AO-exam-CORRIGE.pdf") == {
        "course": "AO",
        "course_done": "false",
        "doc_type": "correction",
    }
    assert (
        describe("IE MDD (Done)/Guide_Examen_ModelisationDonnees_v7.pdf")["doc_type"] == "ai guide"
    )
    assert describe("IE MDD (Done)/td2.pdf")["course_done"] == "true"
    assert describe("IE TSI/Poly TSI/07-Convolution.pdf")["doc_type"] == "lecture"


def test_html_is_reduced_to_its_visible_text(tmp_path: Path) -> None:
    page = tmp_path / "mock.html"
    page.write_text(
        "<html><style>p {}</style><body><p>Question 1 &amp; 2</p></body></html>", "utf-8"
    )

    assert read_text_file(page, "mock.html").text == "Question 1 & 2"


def test_pages_without_text_are_read_as_images(tmp_path: Path) -> None:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Le produit de convolution est commutatif. " * 4)
    document.new_page()  # a blank page stands for a scan
    path = tmp_path / "course.pdf"
    document.save(path)

    pages = read_pdf(path, "course.pdf", read_image=lambda image: "text seen in the image")

    assert pages[0].source == "text" and "convolution" in pages[0].text
    assert pages[1].source == "vision" and pages[1].text == "text seen in the image"


def test_identical_files_are_indexed_once_under_the_shortest_path(tmp_path: Path) -> None:
    (tmp_path / "IE AO" / "copy").mkdir(parents=True)
    for name in ("IE AO/notes.txt", "IE AO/copy/notes.txt", "IE AO/notes (1).txt"):
        (tmp_path / name).write_text("the same notes", "utf-8")
    (tmp_path / "IE AO" / "other.txt").write_text("other notes", "utf-8")

    pages, copies = read_corpus(tmp_path)

    assert sorted(page.doc for page in pages) == ["IE AO/notes.txt", "IE AO/other.txt"]
    assert sorted(copies["IE AO/notes.txt"]) == ["IE AO/copy/notes.txt", "IE AO/notes (1).txt"]


def test_skipped_documents_are_not_read(tmp_path: Path) -> None:
    (tmp_path / "IE AO").mkdir()
    (tmp_path / "IE AO" / "exam.txt").write_text("held-out exam", "utf-8")

    pages, _ = read_corpus(tmp_path, skip=lambda doc: doc == "IE AO/exam.txt")

    assert pages == []
