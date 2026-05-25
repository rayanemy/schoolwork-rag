from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from tests.conftest import build_test_app


@pytest.mark.asyncio
async def test_ingest_endpoint_accepts_text_uploads(workspace_tmp_path):
    app = build_test_app(workspace_tmp_path, backend="faiss")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/ingest",
            files={
                "file": (
                    "lecture_notes.txt",
                    b"Markov chains have transition probabilities.",
                    "text/plain",
                )
            },
        )
        documents_response = await client.get("/documents")

    payload = response.json()
    assert response.status_code == 200
    assert payload["document_name"] == "lecture_notes.txt"
    assert payload["chunk_count"] >= 1
    assert documents_response.json()[0]["document_name"] == "lecture_notes.txt"


@pytest.mark.asyncio
async def test_batch_ingest_endpoint_indexes_supported_files(workspace_tmp_path):
    app = build_test_app(workspace_tmp_path, backend="faiss")
    transport = httpx.ASGITransport(app=app)
    batch_dir = workspace_tmp_path / "batch"
    batch_dir.mkdir()
    (batch_dir / "one.txt").write_text("Markov chains use transition matrices.", encoding="utf-8")
    (batch_dir / "two.md").write_text(
        "# Graph Theory\nGraphs contain nodes and edges.", encoding="utf-8"
    )

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/ingest/batch", json={"path": str(Path(batch_dir).resolve())})

    payload = response.json()
    assert response.status_code == 200
    assert payload["total_documents"] == 2
    assert len(payload["ingested"]) == 2
