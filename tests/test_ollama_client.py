import json

import httpx
import pytest

from schoolwork_rag.config import Settings
from schoolwork_rag.exceptions import OllamaUnavailableError
from schoolwork_rag.llm.ollama_client import OllamaClient


def client_answering(handler: httpx.MockTransport, model: str = "qwen3:8b") -> OllamaClient:
    client = OllamaClient(Settings(env="test", chat_model=model))
    client._client = httpx.Client(base_url="http://ollama.test", transport=handler)
    return client


def test_stream_yields_each_piece_of_the_reply() -> None:
    requests: list[dict] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        lines = [
            {"message": {"content": "Le PC "}},
            {"message": {"content": "[1]."}},
            {"done": True},
        ]
        return httpx.Response(200, text="\n".join(json.dumps(line) for line in lines))

    pieces = list(client_answering(httpx.MockTransport(reply)).stream("system", "question"))

    assert pieces == ["Le PC ", "[1]."]
    assert requests[0]["think"] is False and requests[0]["options"]["num_predict"] == 800


def test_reasoning_thinks_first_with_its_own_budget_and_yields_only_the_answer() -> None:
    requests: list[dict] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        lines = [
            {"message": {"thinking": "A - B met le flag N à 1 si...", "content": ""}},
            {"message": {"content": "N vaut 1 [1]."}},
            {"done": True, "prompt_eval_count": 900, "eval_count": 120},
        ]
        return httpx.Response(200, text="\n".join(json.dumps(line) for line in lines))

    client = client_answering(httpx.MockTransport(reply))
    pieces = list(client.stream("system", "question", reasoning=True))

    assert pieces == ["N vaut 1 [1]."]
    assert requests[0]["think"] is True
    # qwen3's thinking settings: greedy decoding can loop while it thinks
    assert requests[0]["options"]["temperature"] == 0.6
    assert requests[0]["options"]["num_predict"] == 800 + 3000


def test_models_without_reasoning_get_no_think_flag() -> None:
    requests: list[dict] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, text=json.dumps({"done": True}))

    list(client_answering(httpx.MockTransport(reply), model="llama3.2").stream("s", "q"))

    assert "think" not in requests[0]


def test_errors_from_ollama_become_unavailable_errors() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=json.dumps({"error": "model not found"}))

    with pytest.raises(OllamaUnavailableError, match="model not found"):
        list(client_answering(httpx.MockTransport(fail)).stream("system", "question"))


def test_health_check_is_false_when_ollama_is_down() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert client_answering(httpx.MockTransport(down)).check_health() is False
