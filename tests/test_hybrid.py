from functools import partial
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
        return [
            1.0 if index == topics[next(t for t in topics if t in query)] else 0.0
            for index in range(3)
        ]

    return HybridIndex.from_vectors(chunks, vectors, embed_query)


def test_each_mode_finds_the_matching_chunk() -> None:
    index = small_index()
    for mode in ("dense", "keyword", "hybrid"):
        best, _ = index.search("sql update", k=1, mode=mode)[0]
        assert best.text == "sql update syntax"


def test_metadata_filter_applies_to_both_searches() -> None:
    pages = [page("IE SGBD/a.pdf", 1, "sql update syntax"), page("IE AO/b.pdf", 1, "sql update")]
    pages[1].metadata = {**METADATA, "course": "AO"}
    chunks = make_chunks(pages)
    index = HybridIndex.from_vectors(chunks, np.eye(2, dtype=np.float32), lambda query: [0, 1])

    for mode in ("dense", "keyword", "hybrid"):
        found = index.search("sql update", k=3, mode=mode, where={"course": "SGBD"})
        assert found and all(chunk.metadata["course"] == "SGBD" for chunk, _ in found)


def test_an_index_reloads_identically(tmp_path: Path) -> None:
    texts = ["transactions and isolation levels", "sql update syntax"]
    chunks = make_chunks([page(f"IE SGBD/{i}.pdf", 1, text) for i, text in enumerate(texts)])
    vectors = {"transactions": [1.0, 0.0], "sql": [0.0, 1.0]}

    def embed_texts(batch: list[str]) -> list[list[float]]:
        return [next(v for word, v in vectors.items() if word in text) for text in batch]

    def embed_query(query: str) -> list[float]:
        return embed_texts([query])[0]

    built = HybridIndex.build(chunks, embed_texts, embed_query, folder=tmp_path)
    reloaded = HybridIndex.load(tmp_path, embed_query)

    assert [c.id for c in reloaded.chunks] == [c.id for c in built.chunks]
    assert reloaded.chunks[0].metadata == built.chunks[0].metadata
    assert reloaded.search("sql", k=1, mode="dense")[0][0].text == "sql update syntax"


def test_changing_the_embedding_model_embeds_every_chunk_again(tmp_path: Path) -> None:
    def embed_texts(texts: list[str]) -> list[list[float]]:
        return [[1.0, float(len(text))] for text in texts]

    chunks = make_chunks([page("IE SGBD/a.pdf", 1, "first page"), page("IE SGBD/b.pdf", 1, "two")])
    build = partial(HybridIndex.build, chunks, embed_texts, lambda query: [1.0, 0.0], tmp_path)
    build(embedder="BAAI/bge-m3")
    again = build(embedder="BAAI/bge-m3")
    other = build(embedder="bge-m3-exam")

    assert (again.newly_embedded, other.newly_embedded) == (0, 2)


def test_rebuilding_only_embeds_new_chunks(tmp_path: Path) -> None:
    embedded: list[str] = []

    def embed_texts(texts: list[str]) -> list[list[float]]:
        embedded.extend(texts)
        return [[1.0, float(len(text))] for text in texts]

    old = make_chunks([page("IE SGBD/a.pdf", 1, "first page")])
    first = HybridIndex.build(old, embed_texts, lambda query: [1.0, 0.0], folder=tmp_path)
    new = make_chunks([page("IE SGBD/a.pdf", 1, "first page"), page("IE SGBD/b.pdf", 1, "added")])
    second = HybridIndex.build(new, embed_texts, lambda query: [1.0, 0.0], folder=tmp_path)

    assert (first.newly_embedded, second.newly_embedded) == (1, 1)
    assert len(embedded) == 2 and "added" in embedded[1]
    assert len(HybridIndex.load(tmp_path, lambda query: [1.0, 0.0]).chunks) == 2
