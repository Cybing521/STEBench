"""vLLM tool-call parser plugin for Falcon3-Instruct's array-wrapped output.

Falcon3-10B-Instruct emits `<tool_call>[{"name": ..., "arguments": ...}]
</tool_call>` -- the same `<tool_call>` / `</tool_call>` tag pair as the
Hermes format, but the JSON payload is always a list, even for a single
call. vLLM's built-in `hermes` parser uses the identical tag regex, so it
correctly isolates the payload, but its post-processing assumes each
top-level JSON value is one call object; handed a list, it raises inside its
own broad except-Exception handler and silently reports zero tool calls.

This plugin is a minimal, surgical fix: identical tag regex to the built-in
hermes parser, extended to flatten one level of list-wrapping before
building ToolCall objects. It changes no vLLM installation files, so the
pinned environment (0.23.1rc1.dev1141+g7aab6e268) stays byte-identical;
load it explicitly per run with `--tool-parser-plugin` and
`--tool-call-parser falcon3_array`.
"""

import json

import regex as re

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import (
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.logger import init_logger
from vllm.tool_parsers.abstract_tool_parser import ToolParser, ToolParserManager

logger = init_logger(__name__)


@ToolParserManager.register_module("falcon3_array")
class Falcon3ArrayToolParser(ToolParser):
    tool_call_start_token: str = "<tool_call>"
    tool_call_end_token: str = "</tool_call>"
    tool_call_regex = re.compile(
        r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL
    )

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        if self.tool_call_start_token not in model_output:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
        try:
            function_call_tuples = self.tool_call_regex.findall(model_output)
            raw_function_calls = []
            for match in function_call_tuples:
                parsed = json.loads(match[0] if match[0] else match[1])
                if isinstance(parsed, list):
                    raw_function_calls.extend(parsed)
                else:
                    raw_function_calls.append(parsed)

            tool_calls = [
                ToolCall(
                    type="function",
                    function=FunctionCall(
                        name=function_call["name"],
                        arguments=json.dumps(
                            function_call["arguments"], ensure_ascii=False
                        ),
                    ),
                )
                for function_call in raw_function_calls
            ]

            content = model_output[: model_output.find(self.tool_call_start_token)]
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=content if content else None,
            )
        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
