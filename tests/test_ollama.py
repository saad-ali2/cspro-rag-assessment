import json

import httpx
import pytest

from app.config import Settings
from app.errors import RuntimeUnavailable
from app.ollama import OllamaClient


def client(handler) -> OllamaClient:
    return OllamaClient(Settings(), httpx.MockTransport(handler))


def test_chat_sends_schema_and_varies_only_sampling_on_retry():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "{}"}})

    c = client(handler)
    assert c.chat([{"role": "user", "content": "q"}], {"type": "object"}, 1) == "{}"
    c.chat([{"role": "user", "content": "q"}], {"type": "object"}, 2)
    assert seen[0]["model"] == "qwen3:0.6b" and seen[0]["format"] == {"type": "object"} and seen[0]["think"] is False
    assert seen[0]["options"]["temperature"] == 0 and seen[1]["options"]["temperature"] > 0
    assert {k: v for k, v in seen[0].items() if k != "options"} == {k: v for k, v in seen[1].items() if k != "options"}


def timeout(request):
    raise httpx.ReadTimeout("slow")


@pytest.mark.parametrize("handler", [
    timeout,
    lambda r: httpx.Response(500),
    lambda r: httpx.Response(200, text="not json"),
    lambda r: httpx.Response(200, json={"embeddings": []}),
])
def test_runtime_failures_become_one_known_error(handler):
    with pytest.raises(RuntimeUnavailable):
        client(handler).embed(["text"], "search_query")


def test_embeddings_are_prefixed_and_normalised():
    def handler(request):
        assert json.loads(request.content)["input"] == ["search_query: hi"]
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0]]})
    assert client(handler).embed(["hi"], "search_query")[0].tolist() == pytest.approx([0.6, 0.8])


def test_missing_models():
    c = client(lambda r: httpx.Response(200, json={"models": [{"name": "nomic-embed-text:latest"}]}))
    assert c.missing_models() == ["qwen3:0.6b"]
    assert client(timeout).missing_models() is None
