import io
import json
import socket
from urllib.error import HTTPError
from unittest.mock import patch

import pytest

from stebench.model_client import (
    ModelHTTPError,
    ModelProtocolError,
    ModelTimeoutError,
    OpenAICompatibleClient,
)


class _FakeResponse:
    def __init__(self, body: dict) -> None:
        self._body = json.dumps(body).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def test_client_posts_openai_tools_and_parses_tool_calls_and_usage() -> None:
    body = {
        "id": "chatcmpl-local",
        "model": "local-model",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "lookup_order",
                                "arguments": '{"order_id":"000042"}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    client = OpenAICompatibleClient(
        "http://127.0.0.1:8000", model="local-model", timeout_seconds=12.0
    )
    stebench_tool = {
        "name": "lookup_order",
        "description": "Look up an order.",
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
        "outputSchema": {"type": "object"},
    }

    with patch(
        "stebench.model_client.urlopen", return_value=_FakeResponse(body)
    ) as mocked_urlopen:
        response = client.complete(
            [{"role": "user", "content": "Find the order."}],
            tools=[stebench_tool],
            seed=9,
        )

    request = mocked_urlopen.call_args.args[0]
    payload = json.loads(request.data)
    assert request.full_url == "http://127.0.0.1:8000/v1/chat/completions"
    assert mocked_urlopen.call_args.kwargs["timeout"] == 12.0
    assert payload["tools"][0]["function"]["parameters"] == stebench_tool["inputSchema"]
    assert "outputSchema" not in payload["tools"][0]["function"]
    assert payload["seed"] == 9
    assert payload["n"] == 1
    assert payload["parallel_tool_calls"] is False
    assert response.tool_calls[0].name == "lookup_order"
    assert response.tool_calls[0].arguments == {"order_id": "000042"}
    assert response.tool_calls[0].raw_arguments == '{"order_id":"000042"}'
    assert response.tool_calls[0].parse_error is None
    assert response.tool_calls[0].valid
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 5
    assert response.total_tokens == 15
    assert response.latency_ms >= 0
    assert response.raw_message == body["choices"][0]["message"]
    assert response.raw_response == body


def test_client_rejects_non_local_endpoint_by_default() -> None:
    with pytest.raises(ValueError, match="loopback"):
        OpenAICompatibleClient("https://api.example.com", model="remote")


@pytest.mark.parametrize(
    "raw_arguments",
    ["not-json", '{"value":NaN}', '{"value":Infinity}', '{"value":-Infinity}'],
)
def test_client_retains_invalid_tool_arguments_for_malformed_outcome(
    raw_arguments: str,
) -> None:
    body = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "lookup",
                                "arguments": raw_arguments,
                            },
                        }
                    ],
                },
            }
        ]
    }
    client = OpenAICompatibleClient("http://localhost:8000", model="local")

    with patch("stebench.model_client.urlopen", return_value=_FakeResponse(body)):
        response = client.complete([{"role": "user", "content": "go"}])

    malformed = response.tool_calls[0]
    assert malformed.name == "lookup"
    assert malformed.arguments is None
    assert malformed.raw_arguments == raw_arguments
    assert "invalid JSON" in (malformed.parse_error or "")
    assert not malformed.valid
    assert response.raw_message == body["choices"][0]["message"]


def test_client_turns_socket_timeout_into_clear_error() -> None:
    client = OpenAICompatibleClient("http://localhost:8000/v1", model="local")

    with patch("stebench.model_client.urlopen", side_effect=socket.timeout):
        with pytest.raises(ModelTimeoutError, match="timed out"):
            client.complete([{"role": "user", "content": "go"}])


def test_client_reports_http_status_and_response_body() -> None:
    client = OpenAICompatibleClient("http://localhost:8000", model="local")
    error = HTTPError(
        url="http://localhost:8000/v1/chat/completions",
        code=500,
        msg="Internal Server Error",
        hdrs=None,
        fp=io.BytesIO(b'{"error":"model failed"}'),
    )

    with patch("stebench.model_client.urlopen", side_effect=error):
        with pytest.raises(ModelHTTPError, match="500.*model failed"):
            client.complete([{"role": "user", "content": "go"}])
