"""Unit tests for `ChatPerplexityOrchestrator`."""

import json
from types import TracebackType
from typing import Any, Self
from unittest.mock import MagicMock, patch

import httpx
import pytest
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableBinding

from langchain_perplexity import ChatPerplexityOrchestrator
from langchain_perplexity.chat_models_orchestrator import (
    DEFAULT_API_BASE,
    DEFAULT_MODEL,
)


class _MockStream:
    def __init__(self, chunks: list[dict]) -> None:
        self._chunks = iter(chunks)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        pass

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> dict:
        return next(self._chunks)


_STREAM_CHUNKS: list[dict] = [
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": DEFAULT_MODEL,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "Hello"},
                "finish_reason": None,
            }
        ],
    },
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": DEFAULT_MODEL,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    },
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": DEFAULT_MODEL,
        "choices": [],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    },
]


@pytest.fixture(autouse=True)
def _clear_api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PPLX_API_KEY", raising=False)
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)


def test_defaults() -> None:
    model = ChatPerplexityOrchestrator(api_key="test")
    assert model.model_name == DEFAULT_MODEL
    assert model.pplx_api_base == DEFAULT_API_BASE
    assert str(model.root_client.base_url).rstrip("/") == DEFAULT_API_BASE
    assert str(model.root_async_client.base_url).rstrip("/") == DEFAULT_API_BASE
    assert model.stream_usage is True


def test_base_url_override() -> None:
    model = ChatPerplexityOrchestrator(
        api_key="test", base_url="https://example.com/v1"
    )
    assert str(model.root_client.base_url).rstrip("/") == "https://example.com/v1"


def test_api_key_from_perplexity_api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PERPLEXITY_API_KEY", "env-key")
    model = ChatPerplexityOrchestrator()
    assert model.pplx_api_key is not None
    assert model.pplx_api_key.get_secret_value() == "env-key"


def test_missing_api_key_raises() -> None:
    with pytest.raises(ValueError, match="PPLX_API_KEY"):
        ChatPerplexityOrchestrator()


def test_api_key_not_in_repr() -> None:
    model = ChatPerplexityOrchestrator(api_key="secret-value")
    assert "secret-value" not in str(model)
    assert "secret-value" not in repr(model)


def test_ls_params() -> None:
    model = ChatPerplexityOrchestrator(api_key="test")
    ls_params = model._get_ls_params()
    assert ls_params["ls_provider"] == "perplexity"
    assert ls_params["ls_model_name"] == DEFAULT_MODEL


def test_request_payload() -> None:
    model = ChatPerplexityOrchestrator(
        api_key="test", max_tokens=64, reasoning_effort="none"
    )
    payload = model._get_request_payload("Hello")
    assert payload["model"] == DEFAULT_MODEL
    assert payload["max_tokens"] == 64
    assert "max_completion_tokens" not in payload
    assert payload["reasoning_effort"] == "none"
    assert payload["messages"] == [{"role": "user", "content": "Hello"}]


def test_bind_tools_payload() -> None:
    def get_weather(location: str) -> str:
        """Get the current weather in a location."""
        return "sunny"

    model = ChatPerplexityOrchestrator(api_key="test")
    bound = model.bind_tools([get_weather])
    assert isinstance(bound, RunnableBinding)
    payload = model._get_request_payload(
        "What is the weather in Paris?", **bound.kwargs
    )
    assert payload["tools"][0]["type"] == "function"
    assert payload["tools"][0]["function"]["name"] == "get_weather"


def test_stream_requests_usage() -> None:
    model = ChatPerplexityOrchestrator(api_key="test")
    call_kwargs: list[dict[str, Any]] = []

    def mock_create(*args: Any, **kwargs: Any) -> _MockStream:
        call_kwargs.append(kwargs)
        return _MockStream(_STREAM_CHUNKS)

    mock_client = MagicMock()
    mock_client.create = mock_create
    usage_metadata = None
    with patch.object(model, "client", mock_client):
        for chunk in model.stream("Hello"):
            assert isinstance(chunk, AIMessageChunk)
            if chunk.usage_metadata is not None:
                usage_metadata = chunk.usage_metadata

    assert call_kwargs[-1]["stream_options"] == {"include_usage": True}
    assert call_kwargs[-1]["model"] == DEFAULT_MODEL
    assert usage_metadata is not None
    assert usage_metadata["input_tokens"] == 5
    assert usage_metadata["output_tokens"] == 1
    assert usage_metadata["total_tokens"] == 6


@pytest.mark.parametrize(
    "params",
    [
        {"use_responses_api": True},
        {"output_version": "responses/v1"},
        {"use_previous_response_id": True},
        {"reasoning": {"effort": "high"}},
        {"include": ["reasoning.encrypted_content"]},
        {"truncation": "auto"},
        {"context_management": [{"type": "compaction"}]},
    ],
)
def test_responses_api_options_raise(params: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Chat Completions only"):
        ChatPerplexityOrchestrator(api_key="test", **params)


def test_use_responses_api_false_allowed() -> None:
    model = ChatPerplexityOrchestrator(api_key="test", use_responses_api=False)
    assert model._use_responses_api({}) is False


def test_always_uses_chat_completions() -> None:
    model = ChatPerplexityOrchestrator(api_key="test")
    builtin_tool_payload = {"tools": [{"type": "web_search"}]}
    assert model._use_responses_api(builtin_tool_payload) is False
    payload = model._get_request_payload("Hello")
    assert "messages" in payload
    assert "input" not in payload


@pytest.mark.parametrize("key", ["reasoning", "include", "previous_response_id"])
def test_responses_api_call_kwargs_raise(key: str) -> None:
    model = ChatPerplexityOrchestrator(api_key="test")
    kwargs: dict[str, Any] = {key: {"effort": "high"}}
    with pytest.raises(ValueError, match="Chat Completions only"):
        model._get_request_payload("Hello", **kwargs)


def test_use_responses_api_call_kwarg_raises() -> None:
    model = ChatPerplexityOrchestrator(api_key="test")
    with pytest.raises(ValueError, match="Chat Completions only"):
        model._get_request_payload("Hello", use_responses_api=True)


def test_responses_api_model_kwargs_raise() -> None:
    model = ChatPerplexityOrchestrator(
        api_key="test", model_kwargs={"text": {"verbosity": "low"}}
    )
    with pytest.raises(ValueError, match="Chat Completions only"):
        model._get_request_payload("Hello")


def test_invoke_posts_to_chat_completions() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": DEFAULT_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6,
                },
            },
        )

    model = ChatPerplexityOrchestrator(
        api_key="test",
        reasoning_effort="high",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = model.invoke("Hello")

    assert result.content == "Hi"
    assert len(requests) == 1
    assert str(requests[0].url) == f"{DEFAULT_API_BASE}/chat/completions"
    body = json.loads(requests[0].content)
    assert body["model"] == DEFAULT_MODEL
    assert body["reasoning_effort"] == "high"
    assert body["messages"] == [{"role": "user", "content": "Hello"}]
    assert "input" not in body
