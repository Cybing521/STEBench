"""Minimal client for a local OpenAI-compatible chat-completions server."""

from __future__ import annotations

import ipaddress
import json
import math
import socket
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class ModelClientError(RuntimeError):
    """Base class for local model request failures."""


class ModelTimeoutError(ModelClientError):
    """The local model server did not respond before the configured timeout."""


class ModelConnectionError(ModelClientError):
    """The local model server could not be reached."""


class ModelHTTPError(ModelClientError):
    """The local server returned a non-success HTTP status."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        detail = f": {body}" if body else ""
        super().__init__(f"local model server returned HTTP {status}{detail}")


class ModelProtocolError(ModelClientError):
    """The server response was not a usable chat-completions response."""

    def __init__(self, message: str, *, raw_body: bytes | None = None) -> None:
        self.raw_body = raw_body
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ParsedToolCall:
    call_id: str | None
    name: str
    arguments: dict[str, Any] | None
    raw_arguments: Any
    parse_error: str | None = None

    @property
    def valid(self) -> bool:
        return self.parse_error is None and self.arguments is not None


@dataclass(frozen=True, slots=True)
class ChatCompletion:
    content: str | None
    tool_calls: tuple[ParsedToolCall, ...]
    finish_reason: str | None
    response_id: str | None
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    latency_ms: float
    raw_message: dict[str, Any]
    raw_response: dict[str, Any]


class OpenAICompatibleClient:
    """Call ``/v1/chat/completions`` on a loopback-only model endpoint."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str,
        timeout_seconds: float = 60.0,
        api_key: str | None = None,
    ) -> None:
        if not model:
            raise ValueError("model must not be empty")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive finite number")
        self.endpoint = _chat_completions_endpoint(base_url)
        _require_loopback_endpoint(self.endpoint)
        self.model = model
        self.timeout_seconds = float(timeout_seconds)
        self.api_key = api_key

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] = (),
        temperature: float = 0.0,
        max_tokens: int | None = None,
        seed: int | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
    ) -> ChatCompletion:
        """Request one assistant turn and parse any function tool calls."""

        payload = build_chat_completion_payload(
            self.model,
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            tool_choice=tool_choice,
        )

        try:
            encoded = json.dumps(
                payload, ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
        except (TypeError, ValueError) as error:
            raise ValueError("messages and tools must contain valid JSON values") from error
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "STEBench/0.1",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.endpoint, data=encoded, headers=headers, method="POST")

        started = time.perf_counter()
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read()
        except HTTPError as error:
            body = error.read(4096).decode("utf-8", errors="replace")
            raise ModelHTTPError(error.code, body) from error
        except (TimeoutError, socket.timeout) as error:
            raise ModelTimeoutError(
                f"local model request timed out after {self.timeout_seconds:g} seconds"
            ) from error
        except URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                raise ModelTimeoutError(
                    f"local model request timed out after {self.timeout_seconds:g} seconds"
                ) from error
            raise ModelConnectionError(
                f"could not connect to local model server at {self.endpoint}: "
                f"{error.reason}"
            ) from error
        latency_ms = (time.perf_counter() - started) * 1_000.0
        try:
            return _parse_chat_completion(raw, latency_ms, fallback_model=self.model)
        except ModelProtocolError as error:
            if error.raw_body is None:
                error.raw_body = raw
            raise


def build_chat_completion_payload(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] = (),
    temperature: float = 0.0,
    max_tokens: int | None = None,
    seed: int | None = None,
    tool_choice: str | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the exact finite JSON body used by the local OpenAI client."""

    if not model:
        raise ValueError("model must not be empty")
    if not messages:
        raise ValueError("messages must not be empty")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be positive when provided")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer when provided")

    payload: dict[str, Any] = {
        "model": model,
        "messages": [dict(message) for message in messages],
        "temperature": temperature,
        "n": 1,
    }
    if tools:
        payload["tools"] = [_openai_tool(tool) for tool in tools]
        payload["parallel_tool_calls"] = False
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if seed is not None:
        payload["seed"] = seed
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    try:
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("messages and tools must contain valid JSON values") from error
    return payload


def _chat_completions_endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    if not base:
        raise ValueError("base_url must not be empty")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _require_loopback_endpoint(endpoint: str) -> None:
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("base_url must be an http(s) URL")
    hostname = parsed.hostname.lower()
    if hostname == "localhost":
        return
    try:
        is_loopback = ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback:
        raise ValueError("local model endpoint must use a loopback host")


def _openai_tool(tool: Mapping[str, Any]) -> dict[str, Any]:
    if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
        function = dict(tool["function"])
        if not function.get("name") or not isinstance(function.get("parameters"), Mapping):
            raise ValueError("OpenAI function tools require name and parameters")
        return {"type": "function", "function": function}

    name = tool.get("name")
    parameters = tool.get("inputSchema")
    if not isinstance(name, str) or not name:
        raise ValueError("STEBench tools require a nonempty name")
    if not isinstance(parameters, Mapping):
        raise ValueError(f"tool {name!r} requires an inputSchema object")
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": str(tool.get("description", "")),
            "parameters": dict(parameters),
        },
    }


def _parse_chat_completion(
    raw: bytes, latency_ms: float, *, fallback_model: str
) -> ChatCompletion:
    try:
        payload = _strict_json_loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        raise ModelProtocolError("local model server returned invalid JSON") from error
    if not isinstance(payload, dict):
        raise ModelProtocolError("chat-completions response must be a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ModelProtocolError("chat-completions response has no choices")
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise ModelProtocolError("first chat-completions choice has no message")
    message = choice["message"]
    content = _text_content(message.get("content"))

    raw_tool_calls = message.get("tool_calls", [])
    if not raw_tool_calls and isinstance(message.get("function_call"), Mapping):
        raw_tool_calls = [{"id": None, "function": message["function_call"]}]
    if not isinstance(raw_tool_calls, list):
        raise ModelProtocolError("message.tool_calls must be a list")
    tool_calls = tuple(_parse_tool_call(call) for call in raw_tool_calls)

    usage = payload.get("usage") or {}
    if not isinstance(usage, dict):
        raise ModelProtocolError("response usage must be an object")
    prompt_tokens = _usage_integer(usage, "prompt_tokens")
    completion_tokens = _usage_integer(usage, "completion_tokens")
    total_tokens = _usage_integer(usage, "total_tokens")
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens

    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ModelProtocolError("finish_reason must be a string or null")
    response_id = payload.get("id")
    if response_id is not None and not isinstance(response_id, str):
        raise ModelProtocolError("response id must be a string or null")
    response_model = payload.get("model", fallback_model)
    if not isinstance(response_model, str):
        raise ModelProtocolError("response model must be a string")

    return ChatCompletion(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        response_id=response_id,
        model=response_model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
        raw_message=dict(message),
        raw_response=payload,
    )


def _parse_tool_call(call: Any) -> ParsedToolCall:
    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
        raise ModelProtocolError("each tool call must contain a function object")
    function = call["function"]
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise ModelProtocolError("tool call function name must be nonempty")
    raw_arguments = function.get("arguments", {})
    if raw_arguments is None or raw_arguments == "":
        arguments: Any = {}
    elif isinstance(raw_arguments, str):
        try:
            arguments = _strict_json_loads(raw_arguments)
        except (json.JSONDecodeError, ValueError) as error:
            return ParsedToolCall(
                call_id=_optional_call_id(call),
                name=name,
                arguments=None,
                raw_arguments=raw_arguments,
                parse_error=(
                    f"tool call {name!r} has invalid JSON arguments: {error}"
                ),
            )
    else:
        arguments = raw_arguments
    if not isinstance(arguments, dict):
        return ParsedToolCall(
            call_id=_optional_call_id(call),
            name=name,
            arguments=None,
            raw_arguments=raw_arguments,
            parse_error=f"tool call {name!r} arguments must be an object",
        )
    return ParsedToolCall(
        call_id=_optional_call_id(call),
        name=name,
        arguments=arguments,
        raw_arguments=raw_arguments,
    )


def _optional_call_id(call: Mapping[str, Any]) -> str | None:
    call_id = call.get("id")
    if call_id is not None and not isinstance(call_id, str):
        raise ModelProtocolError("tool call id must be a string or null")
    return call_id


def _strict_json_loads(value: str | bytes) -> Any:
    return json.loads(value, parse_constant=_reject_non_finite_constant)


def _reject_non_finite_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r} is not allowed")


def _text_content(content: Any) -> str | None:
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        return "".join(text_parts) if text_parts else None
    raise ModelProtocolError("message content must be text, text parts, or null")


def _usage_integer(usage: Mapping[str, Any], key: str) -> int | None:
    value = usage.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelProtocolError(f"usage.{key} must be a nonnegative integer")
    return value
