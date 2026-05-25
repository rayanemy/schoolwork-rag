from __future__ import annotations

from unittest.mock import Mock

import httpx
import pytest

from schoolwork_rag.config import Settings
from schoolwork_rag.exceptions import OllamaUnavailableError
from schoolwork_rag.llm.ollama_client import OllamaClient


def test_ollama_client_healthcheck_returns_false_on_error(workspace_tmp_path):
    settings = Settings(
        env="test",
        ollama_base_url="http://ollama.test",
        data_dir=workspace_tmp_path / "data",
        upload_dir=workspace_tmp_path / "uploads",
        chroma_persist_dir=workspace_tmp_path / "chroma",
        faiss_index_dir=workspace_tmp_path / "faiss",
    )
    settings.ensure_directories()
    client = OllamaClient(settings)
    client._client.get = Mock(side_effect=httpx.ConnectError("boom"))  # type: ignore[method-assign]

    assert client.check_health() is False


def test_ollama_client_embed_raises_on_http_failure(workspace_tmp_path):
    settings = Settings(
        env="test",
        ollama_base_url="http://ollama.test",
        data_dir=workspace_tmp_path / "data",
        upload_dir=workspace_tmp_path / "uploads",
        chroma_persist_dir=workspace_tmp_path / "chroma",
        faiss_index_dir=workspace_tmp_path / "faiss",
    )
    settings.ensure_directories()
    client = OllamaClient(settings)
    client._client.post = Mock(side_effect=httpx.ConnectError("boom"))  # type: ignore[method-assign]

    with pytest.raises(OllamaUnavailableError):
        client.embed_texts(["hello"])


def test_ollama_client_route_question_parses_structured_output(workspace_tmp_path):
    settings = Settings(
        env="test",
        ollama_base_url="http://ollama.test",
        data_dir=workspace_tmp_path / "data",
        upload_dir=workspace_tmp_path / "uploads",
        chroma_persist_dir=workspace_tmp_path / "chroma",
        faiss_index_dir=workspace_tmp_path / "faiss",
    )
    settings.ensure_directories()
    client = OllamaClient(settings)
    response = Mock()
    response.raise_for_status = Mock()
    response.json = Mock(
        return_value={
            "message": {"content": '{"decision":"factual_query","reason":"specific lookup"}'},
            "prompt_eval_count": 10,
            "eval_count": 3,
        }
    )
    client._client.post = Mock(return_value=response)  # type: ignore[method-assign]

    decision = client.route_question("What is a Markov chain?")

    assert decision.decision == "factual_query"
    assert decision.reason == "specific lookup"
