#!/usr/bin/env python3
"""Build a semantically transparent-name view of the frozen core split.

This is a single-factor naming intervention. It changes only public identifiers
(tool, parameter, value, output, and goal names) while preserving the hidden
task graph, raw values, operations, semantic types, annotations, and reference
trace. The same deterministic rename is applied to Erased, Typed, and Shuffled
views of each task.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import re
from typing import Any, Mapping

from stebench.dataset import (
    load_benchmark_config,
    read_tasks_jsonl,
    validate_split,
    write_tasks_jsonl,
)
from stebench.types import (
    ParameterSpec,
    TaskFamily,
    TaskInstance,
    ToolCall,
    ToolSpec,
    ValueRecord,
)


PROTOCOL = "natural-name-isolation-v1"


def _slug(label: str) -> str:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", label)
    expanded = re.sub(r"[^A-Za-z0-9]+", "_", expanded)
    return expanded.strip("_").lower()


def _unique(candidate: str, used: set[str]) -> str:
    if candidate not in used:
        used.add(candidate)
        return candidate
    suffix = 2
    while f"{candidate}_{suffix}" in used:
        suffix += 1
    result = f"{candidate}_{suffix}"
    used.add(result)
    return result


def _replace_metadata(value: Any, mapping: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [_replace_metadata(item, mapping) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_metadata(item, mapping) for item in value)
    if isinstance(value, dict):
        return {
            key: _replace_metadata(item, mapping)
            for key, item in value.items()
        }
    return value


def naturalize_task(task: TaskInstance, builder_sha256: str) -> TaskInstance:
    used_values: set[str] = set()
    value_names: dict[str, str] = {}
    for record in task.initial_values:
        value_names[record.name] = _unique(
            f"input_{_slug(record.semantic_type.name)}", used_values
        )
    for tool in task.tools:
        value_names[tool.output_name] = _unique(
            _slug(tool.output_type.name), used_values
        )

    used_tools: set[str] = set()
    tool_names: dict[str, str] = {}
    parameter_names: dict[tuple[str, str], str] = {}
    for tool in task.tools:
        if len(tool.parameters) != 1:
            raise ValueError(
                f"{PROTOCOL} expects unary tools, got {tool.name}"
            )
        parameter = tool.parameters[0]
        verb = "convert" if task.family is TaskFamily.UNIT else "lookup"
        tool_names[tool.name] = _unique(
            (
                f"{verb}_{_slug(parameter.semantic_type.name)}"
                f"_to_{_slug(tool.output_type.name)}"
            ),
            used_tools,
        )
        parameter_names[(tool.name, parameter.name)] = _slug(
            parameter.semantic_type.name
        )

    renamed_tools: list[ToolSpec] = []
    for tool in task.tools:
        renamed_parameters = tuple(
            replace(
                parameter,
                name=parameter_names[(tool.name, parameter.name)],
            )
            for parameter in tool.parameters
        )
        renamed_tools.append(
            replace(
                tool,
                name=tool_names[tool.name],
                parameters=renamed_parameters,
                output_name=value_names[tool.output_name],
            )
        )

    renamed_initial = tuple(
        replace(record, name=value_names[record.name])
        for record in task.initial_values
    )
    renamed_calls: list[ToolCall] = []
    for call in task.reference_calls:
        renamed_arguments = {
            parameter_names[(call.tool_name, name)]: value
            for name, value in call.arguments.items()
        }
        renamed_calls.append(
            ToolCall(tool_names[call.tool_name], renamed_arguments)
        )

    identifier_map = {**value_names, **tool_names}
    renamed_metadata = _replace_metadata(task.metadata, identifier_map)
    renamed_metadata = {
        **renamed_metadata,
        "lexical_interface": {
            "protocol": PROTOCOL,
            "builder_sha256": builder_sha256,
            "changed_fields": [
                "tool.name",
                "tool.parameter.name",
                "tool.output_name",
                "initial_value.name",
                "prompt.target_name",
            ],
            "preserved_fields": [
                "pair_id",
                "task_id",
                "condition",
                "family",
                "depth",
                "distractor_count",
                "seed",
                "raw_values",
                "operations",
                "operation_args",
                "semantic_types",
                "shuffled_labels",
                "reference_values",
                "target_value",
            ],
        },
    }
    old_target = task.target_name
    new_target = value_names[old_target]
    renamed_prompt = task.prompt.replace(old_target, new_target)
    if renamed_prompt == task.prompt:
        raise ValueError(f"target name {old_target!r} was absent from prompt")

    return replace(
        task,
        prompt=renamed_prompt,
        tools=tuple(renamed_tools),
        initial_values=renamed_initial,
        reference_calls=tuple(renamed_calls),
        target_name=new_target,
        metadata=renamed_metadata,
    )


def _scientific_signature(task: TaskInstance) -> tuple[Any, ...]:
    return (
        task.pair_id,
        task.task_id,
        task.family,
        task.condition,
        task.depth,
        task.distractor_count,
        task.seed,
        tuple(
            (record.value, record.semantic_type, record.source)
            for record in task.initial_values
        ),
        tuple(
            (
                tool.description,
                tuple(
                    (parameter.semantic_type, parameter.description)
                    for parameter in tool.parameters
                ),
                tool.output_type,
                tool.operation,
                tool.operation_args,
            )
            for tool in task.tools
        ),
        tuple(
            tuple(call.arguments.values())
            for call in task.reference_calls
        ),
        task.target_type,
        task.target_value,
        task.shuffled_labels,
    )


def build(input_path: Path, output_path: Path, config_path: Path) -> None:
    builder_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config = load_benchmark_config(config_path)
    source = read_tasks_jsonl(input_path)
    validate_split(source, config, "full")
    transformed = tuple(
        naturalize_task(task, builder_sha256) for task in source
    )
    validate_split(transformed, config, "full")

    if len(source) != len(transformed):
        raise AssertionError("task count changed")
    for original, renamed in zip(source, transformed, strict=True):
        if _scientific_signature(original) != _scientific_signature(renamed):
            raise AssertionError(
                f"scientific content changed for {original.task_id}"
            )
        if original.prompt == renamed.prompt:
            raise AssertionError(f"prompt target was not renamed: {original.task_id}")
        if [tool.name for tool in original.tools] == [
            tool.name for tool in renamed.tools
        ]:
            raise AssertionError(f"tool names were not changed: {original.task_id}")

    write_tasks_jsonl(output_path, transformed, overwrite=False)
    print(
        f"BUILT {PROTOCOL}: {len(transformed)} instances -> {output_path}"
    )
    print(f"builder_sha256={builder_sha256}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/benchmark.json")
    )
    args = parser.parse_args()
    build(args.input, args.output, args.config)


if __name__ == "__main__":
    main()
