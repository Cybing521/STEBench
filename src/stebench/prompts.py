"""Deterministic prompt construction without leaking evaluator-only types."""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Iterable

from .types import (
    PrimitiveType,
    SchemaCondition,
    TaskInstance,
    ValueRecord,
    public_semantic_annotations,
)

SYSTEM_INSTRUCTION = (
    "Complete the task by calling the provided tools. Make one tool call at a "
    "time, reuse exact values returned by prior tools, and stop only when the "
    "requested target value is available. Do not invent identifiers or numeric "
    "values."
)


class PromptVariant(StrEnum):
    BASE = "base"
    VARIABLE_RESTATEMENT = "variable_restatement"


@dataclass(frozen=True, slots=True)
class PublicValue:
    name: str
    value: str | int | float | bool | None
    primitive: PrimitiveType
    annotations: dict[str, str]

    @classmethod
    def from_record(cls, task: TaskInstance, record: ValueRecord) -> "PublicValue":
        labels = (
            task.shuffled_labels
            if task.condition is SchemaCondition.SHUFFLED
            else None
        )
        return cls(
            record.name,
            record.value,
            record.semantic_type.primitive,
            public_semantic_annotations(
                record.semantic_type,
                task.condition,
                labels,
            ),
        )


def initial_messages(task: TaskInstance) -> list[dict[str, Any]]:
    """Build the public task interface without losing output contracts.

    OpenAI-compatible function tools expose input schemas but not MCP-style
    output schemas.  Output contracts therefore travel in the user payload.
    Across paired conditions, their ordinary fields and ordering are fixed;
    only the ``x-*`` semantic annotations differ.
    """

    values = [
        PublicValue.from_record(task, value)
        for value in sorted(task.initial_values, key=lambda item: _display_key(task, item))
    ]
    labels = (
        task.shuffled_labels
        if task.condition is SchemaCondition.SHUFFLED
        else None
    )
    public_tool_schemas = task.public_tool_schemas()
    payload = {
        "task": task.prompt,
        "available_values": [
            {
                "name": value.name,
                "value": value.value,
                "schema": {
                    "type": value.primitive.value,
                    **value.annotations,
                },
            }
            for value in values
        ],
        "tool_output_contracts": [
            {
                "tool_name": tool.name,
                "output_name": tool.output_name,
                "schema": {
                    "type": tool.output_type.primitive.value,
                    **public_semantic_annotations(
                        tool.output_type,
                        task.condition,
                        labels,
                    ),
                },
            }
            for tool in task.tools
        ],
        # Duplicate input contracts in the visible user payload because some
        # OpenAI-compatible chat templates silently strip unknown JSON Schema
        # extension fields before rendering function definitions.
        "tool_input_contracts": [
            {
                "tool_name": tool.name,
                "input_schema": schema["inputSchema"],
            }
            for tool, schema in zip(task.tools, public_tool_schemas, strict=True)
        ],
    }
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
        },
    ]


def _display_key(task: TaskInstance, record: ValueRecord) -> str:
    """Give initial values a deterministic, pair-stable non-role ordering."""

    payload = f"prompt-order-v1|{task.pair_id}|{record.name}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tool_result_message(
    *,
    tool_call_id: str,
    tool_name: str,
    output_name: str,
    output_value: str | int | float | bool | None,
    observed_values: Iterable[ValueRecord],
    variant: PromptVariant = PromptVariant.BASE,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tool": tool_name,
        "result": {output_name: output_value},
    }
    if variant is PromptVariant.VARIABLE_RESTATEMENT:
        payload["observed_values"] = [
            {"name": value.name, "value": value.value}
            for value in observed_values
        ]
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
    }
