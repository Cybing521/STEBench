#!/usr/bin/env python3
"""Non-benchmark health and dummy tool-call probe for a local model server."""

from __future__ import annotations

import argparse
import json
from urllib.request import Request, urlopen


def request_json(url: str, *, payload: dict[str, object] | None = None) -> object:
    data = None
    method = "GET"
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        method = "POST"
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    models = request_json(f"{base_url}/v1/models")
    available = {
        item.get("id")
        for item in models.get("data", [])
        if isinstance(item, dict)
    }
    if args.model not in available:
        raise SystemExit(f"served model mismatch: {sorted(available)!r}")

    completion = request_json(
        f"{base_url}/v1/chat/completions",
        payload={
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Use the echo_value function exactly once with the string "
                        "value 000042. Do not answer in prose."
                    ),
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "echo_value",
                        "description": "Return one supplied string.",
                        "parameters": {
                            "type": "object",
                            "properties": {"value": {"type": "string"}},
                            "required": ["value"],
                            "additionalProperties": False,
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "temperature": 0,
            "max_tokens": 64,
            "seed": 424242,
        },
    )
    choices = completion.get("choices", [])
    if len(choices) != 1:
        raise SystemExit(f"unexpected choice count: {len(choices)}")
    message = choices[0].get("message", {})
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise SystemExit(
            f"expected one tool call, received: {calls!r}; message={message!r}"
        )
    function = calls[0].get("function", {})
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if function.get("name") != "echo_value" or arguments != {"value": "000042"}:
        raise SystemExit(f"unexpected tool call: {function!r}")

    print(
        json.dumps(
            {
                "status": "pass",
                "model": completion.get("model"),
                "finish_reason": choices[0].get("finish_reason"),
                "tool_name": function.get("name"),
                "arguments": arguments,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
