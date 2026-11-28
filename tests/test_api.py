from collections.abc import Iterator
from pathlib import Path

import httpx
import numpy as np
import pymupdf
import pytest

from schoolwork_rag.api.main import create_app
from schoolwork_rag.config import Settings
from schoolwork_rag.library import Library
from schoolwork_rag.retrieval.hybrid import Chunk, HybridIndex

DOC = "IE AO/AO2-processeur.pdf"


class FakeChat:
    def __init__(self) -> None:
        self.reasoning: list[bool] = []

    def check_health(self) -> bool:
        return True

    def stream(self, system: str, user: str, reasoning: bool = False) -> Iterator[str]:
        self.reasoning.append(reasoning)
        yield "Le PC contient l'adresse de la prochaine instruction [1]."


def make_app(tmp_path: Path, chat: FakeChat | None = None) -> httpx.AsyncClient:
    corpus = tmp_path / "courses"
    (corpus / "IE AO").mkdir(parents=True)
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Le registre PC")
    document.save(corpus / DOC)

    chunks = [
        Chunk(
            id=f"{DOC}#p1#0",
            doc=DOC,
            page=1,
            text="Le registre PC contient l'adresse de la prochaine instruction.",
            metadata={"course": "AO", "course_done": "false", "doc_type": "lecture"},
        )
    ]
    vectors = np.ones((1, 2), dtype=np.float32)
    index = HybridIndex.from_vectors(chunks, vectors, lambda query: [1.0, 1.0])
    settings = Settings(env="test", corpus_dir=corpus, index_dir=tmp_path / "index")
    library = Library(settings, index=index, chat=chat or FakeChat())
    app = create_app(settings, FakeChat(), library)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
async def test_health_reports_the_index(tmp_path: Path) -> None:
    async with make_app(tmp_path) as client:
        payload = (await client.get("/api/health")).json()

    assert payload == {"status": "ok", "ollama_available": True, "index_built": True}


@pytest.mark.asyncio
async def test_courses_and_search(tmp_path: Path) -> None:
    async with make_app(tmp_path) as client:
        courses = (await client.get("/api/courses")).json()
        hits = (await client.post("/api/search", json={"query": "registre PC"})).json()

    assert courses == [{"course": "AO", "documents": 1, "exam_taken": False}]
    assert hits[0]["document"] == DOC and hits[0]["page"] == 1


@pytest.mark.asyncio
async def test_ask_returns_the_cited_pages(tmp_path: Path) -> None:
    async with make_app(tmp_path) as client:
        response = await client.post("/api/ask", json={"question": "Que contient le PC ?"})

    payload = response.json()
    assert response.status_code == 200
    assert payload["cited"] == [1] and not payload["declined"]
    assert payload["sources"][0]["document"] == DOC


@pytest.mark.asyncio
async def test_reasoning_is_asked_for_per_question(tmp_path: Path) -> None:
    chat = FakeChat()
    async with make_app(tmp_path, chat) as client:
        await client.post("/api/ask", json={"question": "Que contient le PC ?"})
        await client.post("/api/ask", json={"question": "Que contient le PC ?", "reasoning": True})

    assert chat.reasoning == [False, True]


@pytest.mark.asyncio
async def test_page_images_stay_inside_the_corpus(tmp_path: Path) -> None:
    async with make_app(tmp_path) as client:
        image = await client.get("/api/pages/image", params={"doc": DOC, "page": 1, "width": 300})
        outside = await client.get("/api/pages/image", params={"doc": "../secret.pdf", "page": 1})
        missing = await client.get("/api/pages/image", params={"doc": DOC, "page": 9})

    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
    assert outside.status_code == 404 and missing.status_code == 404


@pytest.mark.asyncio
async def test_questions_before_the_index_is_built_get_a_clear_error(tmp_path: Path) -> None:
    settings = Settings(env="test", corpus_dir=tmp_path, index_dir=tmp_path / "none")
    app = create_app(settings, FakeChat())
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/ask", json={"question": "Que contient le PC ?"})

    assert response.status_code == 409


@pytest.mark.asyncio
async def test_streamed_answer_ends_with_the_checked_answer(tmp_path: Path) -> None:
    async with make_app(tmp_path) as client:
        response = await client.post("/api/ask/stream", json={"question": "Que contient le PC ?"})

    events = [block.split("\n")[0] for block in response.text.strip().split("\n\n")]
    assert response.headers["content-type"].startswith("text/event-stream")
    assert events == ["event: sources", "event: token", "event: done"]


@pytest.mark.asyncio
async def test_radar_ranks_the_pages_exams_draw_on(tmp_path: Path) -> None:
    metadata = {"course": "AO", "course_done": "false"}
    pages = [
        ("lecture", "IE AO/cours.pdf", [1.0, 0.0, 0.0]),
        ("lecture", "IE AO/cours2.pdf", [0.0, 1.0, 0.0]),
        ("exam", "IE AO/exam-2024.pdf", [0.9, 0.1, 0.0]),
        ("exam", "IE AO/exam-2025.pdf", [1.0, 0.0, 0.1]),
    ]
    chunks = [
        Chunk(id=str(n), doc=doc, page=1, text=doc, metadata={**metadata, "doc_type": kind})
        for n, (kind, doc, _) in enumerate(pages)
    ]
    vectors = np.asarray([vector for _, _, vector in pages], dtype=np.float32)
    index = HybridIndex.from_vectors(chunks, vectors, lambda query: [1.0, 0.0, 0.0])
    settings = Settings(env="test", corpus_dir=tmp_path, index_dir=tmp_path / "index")
    library = Library(settings, index=index, chat=FakeChat())

    radar = library.radar("AO", per_exam_page=1)

    assert [(page.doc, page.exam_pages) for page in radar] == [("IE AO/cours.pdf", 2)]
    assert radar[0].exams == ["IE AO/exam-2024.pdf", "IE AO/exam-2025.pdf"]
