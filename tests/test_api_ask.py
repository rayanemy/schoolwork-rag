from __future__ import annotations

import httpx
import pytest

from tests.conftest import build_test_app


@pytest.mark.asyncio
async def test_ask_endpoint_returns_answer_sources_and_steps(workspace_tmp_path):
    app = build_test_app(workspace_tmp_path, backend="faiss")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/ingest",
            files={
                "file": (
                    "lecture_notes.txt",
                    b"Markov chains are stochastic processes that move between states.",
                    "text/plain",
                )
            },
        )
        response = await client.post("/ask", json={"question": "What is a Markov chain?", "k": 4})

    payload = response.json()
    assert response.status_code == 200
    assert payload["sources"]
    assert payload["retrieval_steps"]
    assert payload["sources"][0]["document"] == "lecture_notes.txt"


@pytest.mark.asyncio
async def test_ask_endpoint_refuses_out_of_scope_questions(workspace_tmp_path):
    app = build_test_app(workspace_tmp_path, backend="faiss")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/ask", json={"question": "What is the weather in Paris?", "k": 4}
        )

    payload = response.json()
    assert response.status_code == 200
    assert "out of scope" in payload["answer"].lower()
    assert payload["retrieval_steps"][0]["step"] == "router"
