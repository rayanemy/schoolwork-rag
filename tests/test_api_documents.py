from __future__ import annotations

import httpx
import pytest

from tests.conftest import build_test_app


@pytest.mark.asyncio
async def test_delete_document_endpoint_removes_indexed_document(workspace_tmp_path):
    app = build_test_app(workspace_tmp_path, backend="faiss")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ingest_response = await client.post(
            "/ingest",
            files={"file": ("graphs.txt", b"Graphs have vertices and edges.", "text/plain")},
        )
        doc_id = ingest_response.json()["doc_id"]
        delete_response = await client.delete(f"/documents/{doc_id}")
        documents_response = await client.get("/documents")

    assert delete_response.status_code == 200
    assert delete_response.json()["deleted"] is True
    assert documents_response.json() == []


@pytest.mark.asyncio
async def test_reset_endpoint_clears_the_index(workspace_tmp_path):
    app = build_test_app(workspace_tmp_path, backend="faiss")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/ingest",
            files={
                "file": (
                    "probability.txt",
                    b"Probability theory studies random events.",
                    "text/plain",
                )
            },
        )
        reset_response = await client.post("/reset")
        health_response = await client.get("/health")

    assert reset_response.status_code == 200
    assert health_response.json()["document_count"] == 0
