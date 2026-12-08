"""The indexed course folder: search, answers and pages, shared by the api and the mcp server."""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf

from schoolwork_rag.agent.grounded import ChatModel, GroundedAgent, GroundedAnswer, Source
from schoolwork_rag.config import Settings
from schoolwork_rag.exceptions import DocumentNotFoundError, IndexNotBuiltError
from schoolwork_rag.ingestion.documents import read_corpus
from schoolwork_rag.ingestion.vision import VisionReader
from schoolwork_rag.llm.ollama_client import OllamaClient
from schoolwork_rag.retrieval.embeddings import Embedder
from schoolwork_rag.retrieval.hybrid import Chunk, HybridIndex, Reranker, make_chunks

EXAM_TYPES = {"exam", "correction", "quiz"}
TEACHING_TYPES = {"lecture", "exercises", "lab"}


@dataclass(slots=True)
class RadarPage:
    doc: str
    page: int | None
    doc_type: str
    # past exam pages whose closest course pages include this one
    exam_pages: int
    exams: list[str]


@dataclass(slots=True)
class IndexReport:
    files: int
    duplicates_dropped: int
    pages: int
    pages_read_by_vision: int
    chunks: int
    chunks_embedded: int
    embedder: str
    reading_minutes: float
    minutes: float
    failed: list[str] = field(default_factory=list)


def build_index(
    settings: Settings, folder: Path, skip: Callable[[str], bool] = lambda doc: False
) -> IndexReport:
    """Read every supported file of the corpus, then embed and save its chunks in folder."""
    started = time.perf_counter()
    reader = VisionReader(
        settings.vision_model, settings.ollama_base_url, settings.index_dir / "vision.jsonl"
    )
    pages, copies = read_corpus(settings.corpus_dir, read_image=reader, skip=skip)
    reader.release()
    read_minutes = (time.perf_counter() - started) / 60
    chunks = make_chunks(pages)
    embedder = Embedder(settings.embedding_model)
    index = HybridIndex.build(
        chunks,
        embedder.embed_texts,
        embedder.embed_query,
        folder=folder,
        embedder=settings.embedding_model,
    )
    return IndexReport(
        files=len({page.doc for page in pages}),
        duplicates_dropped=sum(len(paths) for paths in copies.values()),
        pages=len(pages),
        pages_read_by_vision=sum(page.source == "vision" for page in pages),
        chunks=len(chunks),
        chunks_embedded=index.newly_embedded,
        # a local model is named by its folder, so reports never hold a path from this machine
        embedder=Path(settings.embedding_model).name
        if Path(settings.embedding_model).is_absolute()
        else settings.embedding_model,
        reading_minutes=read_minutes,
        minutes=(time.perf_counter() - started) / 60,
    )


class Library:
    """Loads the index on first use, so starting the api or the mcp server stays instant.

    Tests pass an index and a chat model directly.
    """

    def __init__(
        self, settings: Settings, index: HybridIndex | None = None, chat: ChatModel | None = None
    ) -> None:
        self._settings = settings
        self._index = index
        self._chat = chat
        self._agent: GroundedAgent | None = None
        # pymupdf is not thread-safe, and fastapi serves requests in parallel threads
        self._render_lock = threading.Lock()

    def is_built(self) -> bool:
        return self._index is not None or (self._settings.index_dir / "chroma").exists()

    def build(self) -> IndexReport:
        report = build_index(self._settings, self._settings.index_dir)
        self._index = self._agent = None
        return report

    def index(self) -> HybridIndex:
        if self._index is None:
            if not self.is_built():
                raise IndexNotBuiltError("No index yet: build it with POST /index.")
            embedder = Embedder(self._settings.embedding_model)
            self._index = HybridIndex.load(self._settings.index_dir, embedder.embed_query)
            self._index.reranker = Reranker(self._settings.rerank_model)
        return self._index

    def courses(self) -> list[dict[str, object]]:
        documents: dict[str, set[str]] = {}
        done: dict[str, bool] = {}
        for chunk in self.index().chunks:
            course = chunk.metadata["course"]
            documents.setdefault(course, set()).add(chunk.doc)
            done[course] = chunk.metadata["course_done"] == "true"
        return [
            {"course": course, "documents": len(docs), "exam_taken": done[course]}
            for course, docs in sorted(documents.items())
        ]

    def document_types(self, course: str | None = None) -> Counter[str]:
        return Counter(
            chunk.metadata["doc_type"]
            for chunk in self.index().chunks
            if course is None or chunk.metadata["course"] == course
        )

    def search(self, query: str, course: str | None = None, k: int = 5) -> list[Source]:
        return self.index().search(query, k, where={"course": course} if course else None)

    def agent(self) -> GroundedAgent:
        if self._agent is None:
            chat = self._chat or OllamaClient(self._settings)
            self._agent = GroundedAgent(self.index(), chat, k=self._settings.answer_top_k)
        return self._agent

    def ask(
        self, question: str, course: str | None = None, reasoning: bool = False
    ) -> GroundedAnswer:
        return self.agent().run(question, course=course, reasoning=reasoning)

    def radar(self, course: str, per_exam_page: int = 3, top: int = 12) -> list[RadarPage]:
        """The course pages that past exams draw on most: each exam page votes for its closest
        lecture, exercise and lab pages, and pages are ranked by their votes."""
        index = self.index()
        in_course = [i for i, c in enumerate(index.chunks) if c.metadata["course"] == course]
        exams = [i for i in in_course if index.chunks[i].metadata["doc_type"] in EXAM_TYPES]
        teaching = [i for i in in_course if index.chunks[i].metadata["doc_type"] in TEACHING_TYPES]
        if not exams or not teaching:
            return []
        votes: dict[tuple[str, int | None], set[int]] = {}
        for exam, row in zip(exams, index.similarity(exams, teaching), strict=True):
            for column in np.argsort(-row)[:per_exam_page]:
                chunk = index.chunks[teaching[column]]
                votes.setdefault((chunk.doc, chunk.page), set()).add(exam)
        first_chunk = {
            (index.chunks[i].doc, index.chunks[i].page): index.chunks[i] for i in teaching
        }
        ranked = sorted(votes.items(), key=lambda item: (-len(item[1]), item[0][0]))[:top]
        return [
            RadarPage(
                doc=doc,
                page=page,
                doc_type=first_chunk[doc, page].metadata["doc_type"],
                exam_pages=len(voters),
                exams=sorted({index.chunks[e].doc for e in voters}),
            )
            for (doc, page), voters in ranked
        ]

    def page(self, doc: str, page: int | None = None) -> list[Chunk]:
        """The chunks of one page, or of a whole file without pages (notes, code)."""
        return [c for c in self.index().chunks if c.doc == doc and c.page in {page, None}]

    def page_image(self, doc: str, page: int, width: int) -> bytes:
        """Render one pdf page as a jpeg, width pixels wide."""
        path = (self._settings.corpus_dir / doc).resolve()
        if not path.is_relative_to(self._settings.corpus_dir.resolve()) or not path.is_file():
            raise DocumentNotFoundError(f"No document named {doc}.")
        with self._render_lock, pymupdf.open(path) as document:
            if not 1 <= page <= document.page_count:
                raise DocumentNotFoundError(f"{doc} has no page {page}.")
            rendered = document[page - 1]
            zoom = width / rendered.rect.width
            pixmap = rendered.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
            image: bytes = pixmap.tobytes("jpeg", jpg_quality=82)
            return image
