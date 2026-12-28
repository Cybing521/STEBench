"""JSONL persistence and split generation for STEBench task instances."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Mapping

from .generator import generate_task_triplet
from .types import (
    ParameterSpec,
    PrimitiveType,
    SchemaCondition,
    SemanticType,
    TaskFamily,
    TaskInstance,
    ToolCall,
    ToolSpec,
    ValueRecord,
)

SPLITS = ("infrastructure", "pilot", "full")


def canonical_sha256(payload: Any) -> str:
    """Hash a finite JSON payload with one canonical serialization."""

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def benchmark_config_hash(config: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 fingerprint of the benchmark protocol config."""

    return canonical_sha256(dict(config))


def task_payload_hash(task: TaskInstance) -> str:
    """Fingerprint one exact condition-specific task and all hidden semantics."""

    return canonical_sha256(task_to_dict(task))


def pair_payload_hash(task: TaskInstance) -> str:
    """Fingerprint the condition-independent task content shared by one pair."""

    payload = task_to_dict(task)
    payload.pop("condition", None)
    payload.pop("shuffled_labels", None)
    payload.pop("task_id", None)
    return canonical_sha256(payload)


def dataset_payload_hash(tasks: Iterable[TaskInstance]) -> str:
    """Fingerprint the ordered exact task payloads supplied to a model run."""

    return canonical_sha256([task_to_dict(task) for task in tasks])


def load_benchmark_config(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate ``configs/benchmark.json``."""

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid benchmark config JSON: {error.msg}") from error
    if not isinstance(payload, dict):
        raise ValueError("benchmark config must be a JSON object")
    _matrix(payload)
    _split_spec(payload, "infrastructure")
    _split_spec(payload, "pilot")
    _split_spec(payload, "full")
    _validate_protocol_settings(payload)
    return payload


def generate_split(
    config: Mapping[str, Any], split: str
) -> tuple[TaskInstance, ...]:
    """Generate one deterministic split, including all three paired views."""

    normalized_split = _normalize_split(split)
    matrix = _matrix(config, normalized_split)
    start, base_task_count, seeds_per_cell = _split_spec(config, normalized_split)

    requests: list[tuple[int, TaskFamily, int, int]] = []
    if normalized_split == "infrastructure":
        for offset in range(base_task_count):
            family, depth, distractor_count = matrix[offset % len(matrix)]
            requests.append((start + offset, family, depth, distractor_count))
    else:
        next_seed = start
        for family, depth, distractor_count in matrix:
            for _ in range(seeds_per_cell):
                requests.append((next_seed, family, depth, distractor_count))
                next_seed += 1

    if len(requests) != base_task_count:
        raise ValueError(
            f"{normalized_split} config declares {base_task_count} base tasks, "
            f"but its factorial design produces {len(requests)}"
        )

    tasks = tuple(
        task
        for seed, family, depth, distractor_count in requests
        for task in generate_task_triplet(seed, family, depth, distractor_count)
    )
    validate_split(tasks, config, normalized_split)
    return tasks


def validate_split(
    tasks: Iterable[TaskInstance],
    config: Mapping[str, Any],
    split: str,
) -> dict[str, Any]:
    """Validate split size, seed allocation, cells, and paired conditions."""

    normalized_split = _normalize_split(split)
    records = tuple(tasks)
    start, base_task_count, seeds_per_cell = _split_spec(config, normalized_split)
    expected_conditions = tuple(SchemaCondition(item) for item in config["conditions"])
    if set(expected_conditions) != set(SchemaCondition):
        raise ValueError("STEBench generation requires erased, typed, and shuffled")
    expected_instance_count = base_task_count * len(expected_conditions)
    if len(records) != expected_instance_count:
        raise ValueError(
            f"{normalized_split} requires {expected_instance_count} instances "
            f"({base_task_count} base tasks x {len(expected_conditions)} views), "
            f"got {len(records)}"
        )

    grouped: dict[str, list[TaskInstance]] = {}
    task_ids: set[str] = set()
    for task in records:
        if task.task_id in task_ids:
            raise ValueError(f"duplicate task_id: {task.task_id}")
        task_ids.add(task.task_id)
        expected_task_id = f"{task.pair_id}:{task.condition.value}"
        if task.task_id != expected_task_id:
            raise ValueError(
                f"task_id must be condition-specific: expected {expected_task_id}"
            )
        grouped.setdefault(task.pair_id, []).append(task)
    if len(grouped) != base_task_count:
        raise ValueError(
            f"{normalized_split} requires {base_task_count} distinct pair_id values, "
            f"got {len(grouped)}"
        )
    for pair_id, views in grouped.items():
        conditions = [view.condition for view in views]
        if len(views) != len(expected_conditions) or set(conditions) != set(
            expected_conditions
        ):
            raise ValueError(f"pair {pair_id} does not contain exactly one of each view")
        if len(set(conditions)) != len(conditions):
            raise ValueError(f"pair {pair_id} contains duplicate schema views")
        _validate_pair_invariants(views)

    seeds = {task.seed for task in records}
    expected_seeds = set(range(start, start + base_task_count))
    if seeds != expected_seeds:
        raise ValueError(
            f"{normalized_split} seeds must be exactly {start} through "
            f"{start + base_task_count - 1}"
        )

    if normalized_split != "infrastructure":
        infra_start, infra_count, _ = _split_spec(config, "infrastructure")
        reserved = set(range(infra_start, infra_start + infra_count))
        if seeds & reserved:
            raise ValueError("model split contains infrastructure-only seeds")
        cell_counts = Counter(
            (task.family, task.depth, task.distractor_count)
            for task in (views[0] for views in grouped.values())
        )
        expected_cells = set(_matrix(config, normalized_split))
        if set(cell_counts) != expected_cells or any(
            count != seeds_per_cell for count in cell_counts.values()
        ):
            raise ValueError(
                f"{normalized_split} must contain {seeds_per_cell} base tasks per cell"
            )

    return {
        "split": normalized_split,
        "base_task_count": len(grouped),
        "instance_count": len(records),
        "condition_counts": dict(
            sorted(Counter(task.condition.value for task in records).items())
        ),
        "seed_min": min(seeds),
        "seed_max": max(seeds),
    }


def task_to_dict(task: TaskInstance) -> dict[str, Any]:
    """Convert a task and all nested dataclasses to finite JSON values."""

    result = {
        "pair_id": task.pair_id,
        "task_id": task.task_id,
        "family": task.family.value,
        "condition": task.condition.value,
        "depth": task.depth,
        "distractor_count": task.distractor_count,
        "seed": task.seed,
        "prompt": task.prompt,
        "tools": [_tool_to_dict(tool) for tool in task.tools],
        "initial_values": [_value_to_dict(value) for value in task.initial_values],
        "reference_calls": [_call_to_dict(call) for call in task.reference_calls],
        "target_name": task.target_name,
        "target_type": _semantic_type_to_dict(task.target_type),
        "target_value": task.target_value,
        "shuffled_labels": dict(task.shuffled_labels),
        "metadata": task.metadata,
    }
    _json_line(result)
    return result


def task_from_dict(data: Mapping[str, Any]) -> TaskInstance:
    """Reconstruct a :class:`TaskInstance` from ``task_to_dict`` output."""

    try:
        return TaskInstance(
            pair_id=str(data["pair_id"]),
            task_id=str(data["task_id"]),
            family=TaskFamily(data["family"]),
            condition=SchemaCondition(data["condition"]),
            depth=int(data["depth"]),
            distractor_count=int(data["distractor_count"]),
            seed=int(data["seed"]),
            prompt=str(data["prompt"]),
            tools=tuple(_tool_from_dict(item) for item in data["tools"]),
            initial_values=tuple(
                _value_from_dict(item) for item in data["initial_values"]
            ),
            reference_calls=tuple(
                _call_from_dict(item) for item in data["reference_calls"]
            ),
            target_name=str(data["target_name"]),
            target_type=_semantic_type_from_dict(data["target_type"]),
            target_value=data["target_value"],
            shuffled_labels={
                str(key): str(value)
                for key, value in dict(data.get("shuffled_labels", {})).items()
            },
            metadata=dict(data.get("metadata", {})),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid TaskInstance payload: {error}") from error


def write_tasks_jsonl(
    path: str | Path,
    tasks: Iterable[TaskInstance],
    *,
    overwrite: bool = False,
) -> int:
    """Write task records, refusing accidental overwrite by default."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    count = 0
    with destination.open(mode, encoding="utf-8") as stream:
        for task in tasks:
            stream.write(_json_line(task_to_dict(task)))
            stream.write("\n")
            count += 1
    return count


def read_tasks_jsonl(path: str | Path) -> tuple[TaskInstance, ...]:
    """Read task JSONL with line-numbered validation errors."""

    records: list[TaskInstance] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("record must be an object")
                records.append(task_from_dict(payload))
            except (json.JSONDecodeError, ValueError) as error:
                raise ValueError(f"invalid task JSONL at line {line_number}: {error}") from error
    return tuple(records)


def infrastructure_seed_bounds(config: Mapping[str, Any]) -> tuple[int, int]:
    """Return the inclusive infrastructure-only seed interval."""

    start, count, _ = _split_spec(config, "infrastructure")
    return start, start + count - 1


def _matrix(
    config: Mapping[str, Any], split: str | None = None
) -> tuple[tuple[TaskFamily, int, int], ...]:
    try:
        families = tuple(TaskFamily(item) for item in config["families"])
        depths = tuple(int(item) for item in config["depths"])
        if split in {"pilot", "full"}:
            distractors = tuple(int(item) for item in config[split]["distractor_counts"])
        else:
            distractors = tuple(int(item) for item in config["distractor_counts"])
        conditions = tuple(SchemaCondition(item) for item in config["conditions"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid benchmark matrix: {error}") from error
    if not families or not depths or not distractors or not conditions:
        raise ValueError("benchmark matrix dimensions must not be empty")
    return tuple(product(families, depths, distractors))


def _split_spec(
    config: Mapping[str, Any], split: str
) -> tuple[int, int, int]:
    try:
        if split == "infrastructure":
            first, last = config["infrastructure_seed_range"]
            start = int(first)
            count = int(last) - start + 1
            seeds_per_cell = 0
        else:
            section = config[split]
            start = int(section["seed_start"])
            count = int(section["base_task_count"])
            seeds_per_cell = int(section["seeds_per_cell"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid {split} split config: {error}") from error
    if start < 0 or count < 1 or (split != "infrastructure" and seeds_per_cell < 1):
        raise ValueError(f"invalid {split} seed allocation")
    return start, count, seeds_per_cell


def _normalize_split(split: str) -> str:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}")
    return split


def _validate_protocol_settings(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != 1:
        raise ValueError("benchmark config schema_version must be 1")
    if set(SchemaCondition(item) for item in config["conditions"]) != set(
        SchemaCondition
    ):
        raise ValueError("benchmark config requires erased, typed, and shuffled")
    max_tool_turns = config.get("max_tool_turns")
    if (
        isinstance(max_tool_turns, bool)
        or not isinstance(max_tool_turns, int)
        or max_tool_turns < 1
    ):
        raise ValueError("max_tool_turns must be a positive integer")
    decoding = config.get("decoding")
    if not isinstance(decoding, Mapping):
        raise ValueError("benchmark config requires decoding settings")
    temperature = decoding.get("temperature")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError("decoding.temperature must be finite and nonnegative")
    if decoding.get("trajectories_per_task") != 1:
        raise ValueError("decoding.trajectories_per_task must be 1")

    model_protocol = config.get("model_protocol")
    if not isinstance(model_protocol, Mapping):
        raise ValueError("benchmark config requires model_protocol")
    required_models = model_protocol.get("required_model_count")
    if (
        isinstance(required_models, bool)
        or not isinstance(required_models, int)
        or required_models < 1
    ):
        raise ValueError("model_protocol.required_model_count must be positive")
    minimum_size = _finite_config_number(
        model_protocol.get("minimum_parameter_count_b"),
        "model_protocol.minimum_parameter_count_b",
    )
    maximum_size = _finite_config_number(
        model_protocol.get("maximum_parameter_count_b"),
        "model_protocol.maximum_parameter_count_b",
    )
    if minimum_size <= 0 or minimum_size > maximum_size:
        raise ValueError("model_protocol parameter bounds are invalid")
    if model_protocol.get("require_distinct_families") is not True:
        raise ValueError("model_protocol must require distinct model families")

    gate = config.get("go_no_go")
    if not isinstance(gate, Mapping):
        raise ValueError("benchmark config requires go_no_go thresholds")
    for key in (
        "minimum_erasure_silent_error_delta_pp",
        "minimum_typedledger_success_delta_pp",
        "maximum_typedledger_false_rejection_percent",
    ):
        value = _finite_config_number(gate.get(key), f"go_no_go.{key}")
        if not 0 <= value <= 100:
            raise ValueError(f"go_no_go.{key} must be between 0 and 100")
    reproducing = gate.get("minimum_models_reproducing_effect")
    if (
        isinstance(reproducing, bool)
        or not isinstance(reproducing, int)
        or not 1 <= reproducing <= required_models
    ):
        raise ValueError(
            "minimum_models_reproducing_effect must be between 1 and required_model_count"
        )


def _finite_config_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _validate_pair_invariants(views: list[TaskInstance]) -> None:
    baseline = task_to_dict(views[0])
    for view in views[1:]:
        candidate = task_to_dict(view)
        for payload in (baseline, candidate):
            payload.pop("condition", None)
            payload.pop("shuffled_labels", None)
            payload.pop("task_id", None)
        if baseline != candidate:
            raise ValueError(f"pair {views[0].pair_id} differs beyond condition labels")


def _semantic_type_to_dict(item: SemanticType) -> dict[str, Any]:
    return {
        "name": item.name,
        "primitive": item.primitive.value,
        "dimension": item.dimension,
        "unit": item.unit,
    }


def _semantic_type_from_dict(data: Mapping[str, Any]) -> SemanticType:
    return SemanticType(
        name=str(data["name"]),
        primitive=PrimitiveType(data["primitive"]),
        dimension=data.get("dimension"),
        unit=data.get("unit"),
    )


def _parameter_to_dict(item: ParameterSpec) -> dict[str, Any]:
    return {
        "name": item.name,
        "semantic_type": _semantic_type_to_dict(item.semantic_type),
        "description": item.description,
    }


def _parameter_from_dict(data: Mapping[str, Any]) -> ParameterSpec:
    return ParameterSpec(
        name=str(data["name"]),
        semantic_type=_semantic_type_from_dict(data["semantic_type"]),
        description=str(data.get("description", "")),
    )


def _tool_to_dict(item: ToolSpec) -> dict[str, Any]:
    return {
        "name": item.name,
        "description": item.description,
        "parameters": [_parameter_to_dict(parameter) for parameter in item.parameters],
        "output_name": item.output_name,
        "output_type": _semantic_type_to_dict(item.output_type),
        "operation": item.operation,
        "operation_args": item.operation_args,
    }


def _tool_from_dict(data: Mapping[str, Any]) -> ToolSpec:
    return ToolSpec(
        name=str(data["name"]),
        description=str(data["description"]),
        parameters=tuple(_parameter_from_dict(item) for item in data["parameters"]),
        output_name=str(data["output_name"]),
        output_type=_semantic_type_from_dict(data["output_type"]),
        operation=str(data["operation"]),
        operation_args=dict(data.get("operation_args", {})),
    )


def _value_to_dict(item: ValueRecord) -> dict[str, Any]:
    return {
        "name": item.name,
        "value": item.value,
        "semantic_type": _semantic_type_to_dict(item.semantic_type),
        "source": item.source,
    }


def _value_from_dict(data: Mapping[str, Any]) -> ValueRecord:
    return ValueRecord(
        name=str(data["name"]),
        value=data["value"],
        semantic_type=_semantic_type_from_dict(data["semantic_type"]),
        source=str(data["source"]),
    )


def _call_to_dict(item: ToolCall) -> dict[str, Any]:
    return {"tool_name": item.tool_name, "arguments": item.arguments}


def _call_from_dict(data: Mapping[str, Any]) -> ToolCall:
    return ToolCall(str(data["tool_name"]), dict(data["arguments"]))


def _json_line(payload: Any) -> str:
    try:
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("task contains a non-finite or non-JSON value") from error
