from pathlib import Path

import numpy as np

from schoolwork_rag.ingestion.documents import Page
from schoolwork_rag.retrieval.hybrid import HybridIndex, make_chunks

METADATA = {"course": "SGBD", "course_done": "false", "doc_type": "lecture"}


def page(doc: str, number: int, text: str) -> Page:
    return Page(doc=doc, page=number, text=text, metadata=METADATA)


def test_short_pages_stay_whole_and_long_pages_are_split() -> None:
    chunks = make_chunks(
        [page("IE SGBD/a.pdf", 1, "short slide"), page("IE SGBD/b.pdf", 2, "word " * 600)],
        1500,
        200,
    )

    assert chunks[0].text == "short slide"
    assert len(chunks) > 2 and {c.doc for c in chunks[1:]} == {"IE SGBD/b.pdf"}
    assert len({c.id for c in chunks}) == len(chunks)
    assert chunks[0].searchable().startswith("SGBD · lecture · a · p.1\n")


def small_index() -> HybridIndex:
    texts = [
        "transactions and isolation levels",
        "sql update syntax",
        "fourier transform of a signal",
    ]
    chunks = make_chunks([page(f"IE SGBD/{i}.pdf", 1, text) for i, text in enumerate(texts)])
    # one direction per topic stands in for a real embedding model
    vectors = np.eye(3, dtype=np.float32)
    topics = {"transaction": 0, "sql": 1, "fourier": 2}

    def embed_query(query: str) -> list[float]:
        topic = topics[next(t for t in topics if t in query)]
        return [1.0 if index == topic else 0.0 for index in range(3)]

    return HybridIndex(chunks, vectors, embed_query)


def test_each_mode_finds_the_matching_chunk() -> None:
    index = small_index()
    for mode in ("dense", "keyword", "hybrid"):
        best, _ = index.search("sql update", k=1, mode=mode)[0]
        assert best.text == "sql update syntax"


def test_keep_filters_chunks_before_ranking() -> None:
    index = small_index()

    found = index.search("sql update", k=3, keep=lambda chunk: chunk.doc != "IE SGBD/1.pdf")

    assert all(chunk.doc != "IE SGBD/1.pdf" for chunk, _ in found)


def test_an_index_reloads_identically(tmp_path: Path) -> None:
    index = small_index()
    index.save(tmp_path)

    reloaded = HybridIndex.load(tmp_path, index._embed_query)

    assert [c.id for c in reloaded.chunks] == [c.id for c in index.chunks]
    assert reloaded.search("fourier", k=1)[0][0].text == "fourier transform of a signal"


def test_rebuilding_only_embeds_new_chunks() -> None:
    embedded: list[str] = []

    def embed_texts(texts: list[str]) -> list[list[float]]:
        embedded.extend(texts)
        return [[1.0, float(len(text))] for text in texts]

    old = make_chunks([page("IE SGBD/a.pdf", 1, "first page")])
    first = HybridIndex.build(old, embed_texts, lambda query: [1.0, 0.0])
    new = make_chunks([page("IE SGBD/a.pdf", 1, "first page"), page("IE SGBD/b.pdf", 1, "added")])
    second = HybridIndex.build(new, embed_texts, lambda query: [1.0, 0.0], reuse=first)

    assert (first.newly_embedded, second.newly_embedded) == (1, 1)
    assert len(embedded) == 2 and "added" in embedded[1]
