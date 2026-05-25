from __future__ import annotations

import httpx
import pytest

from tests.conftest import build_test_app


@pytest.mark.asyncio
async def test_health_endpoint_reports_backend_and_count(workspace_tmp_path):
    app = build_test_app(workspace_tmp_path, backend="faiss")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    payload = response.json()
    assert response.status_code == 200
    assert payload["status"] == "ok"
    assert payload["vector_backend"] == "faiss"
    assert payload["document_count"] == 0
