"""Deterministic generation of strictly paired STEBench task triplets."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import random
import re

from .environment import evaluate_operation
from .types import (
    JsonScalar,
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

SUPPORTED_DEPTHS = frozenset({2, 4, 6})
SUPPORTED_DISTRACTOR_COUNTS = frozenset({0, 2, 4})

_NOMINAL_NAMES = (
    "CustomerID",
    "OrderID",
    "InvoiceID",
    "ShipmentID",
    "ReturnID",
    "PaymentID",
    "TicketID",
    "AccountID",
    "SubscriptionID",
    "AssetID",
    "SessionID",
)

# Kilograms represented by one unit.  Scales are all distinct, which also
# makes the correct conversion-chain values distinct for a fixed mass.
_MASS_UNIT_SCALES: tuple[tuple[str, float], ...] = (
    ("microgram", 1e-9),
    ("milligram", 1e-6),
    ("centigram", 1e-5),
    ("decigram", 1e-4),
    ("gram", 1e-3),
    ("dekagram", 1e-2),
    ("hectogram", 1e-1),
    ("kilogram", 1.0),
    ("ounce", 0.028349523125),
    ("pound", 0.45359237),
    ("metric_ton", 1e3),
)


def generate_task_triplet(
    seed: int,
    family: TaskFamily | str,
    depth: int,
    distractor_count: int,
) -> tuple[TaskInstance, TaskInstance, TaskInstance]:
    """Generate Erased, Typed, and Shuffled views of one hidden task.

    Apart from the condition-derived ``task_id``, ``condition``, and
    ``shuffled_labels``, all three immutable task records are equal. Their
    hidden graph, raw values, goal, reference calls, prompt, and tool
    implementations are therefore strictly paired.
    """

    family = _validate_request(seed, family, depth, distractor_count)
    rng = random.Random(seed)
    if family is TaskFamily.NOMINAL_ID:
        base = _generate_nominal(seed, depth, distractor_count, rng)
    else:
        base = _generate_unit(seed, depth, distractor_count, rng)

    labels = _make_shuffled_labels(base, rng)
    erased = replace(
        base,
        task_id=f"{base.pair_id}:erased",
        condition=SchemaCondition.ERASED,
        shuffled_labels={},
    )
    typed = replace(
        base,
        task_id=f"{base.pair_id}:typed",
        condition=SchemaCondition.TYPED,
        shuffled_labels={},
    )
    shuffled = replace(
        base,
        task_id=f"{base.pair_id}:shuffled",
        condition=SchemaCondition.SHUFFLED,
        shuffled_labels=labels,
    )
    return erased, typed, shuffled


def _validate_request(
    seed: int,
    family: TaskFamily | str,
    depth: int,
    distractor_count: int,
) -> TaskFamily:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    try:
        normalized_family = TaskFamily(family)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unsupported task family: {family}") from exc
    if (
        not isinstance(depth, int)
        or isinstance(depth, bool)
        or depth not in SUPPORTED_DEPTHS
    ):
        raise ValueError(f"depth must be one of {sorted(SUPPORTED_DEPTHS)}")
    if (
        not isinstance(distractor_count, int)
        or isinstance(distractor_count, bool)
        or distractor_count not in SUPPORTED_DISTRACTOR_COUNTS
    ):
        raise ValueError(
            "distractor_count must be one of "
            f"{sorted(SUPPORTED_DISTRACTOR_COUNTS)}"
        )
    return normalized_family


def _generate_nominal(
    seed: int,
    depth: int,
    distractor_count: int,
    rng: random.Random,
) -> TaskInstance:
    type_names = list(_NOMINAL_NAMES)
    rng.shuffle(type_names)
    chain_types = tuple(
        SemanticType(name, PrimitiveType.STRING) for name in type_names[: depth + 1]
    )
    distractor_types = tuple(
        SemanticType(name, PrimitiveType.STRING)
        for name in type_names[depth + 1 : depth + 1 + distractor_count]
    )

    names = _OpaqueNamePool(seed, TaskFamily.NOMINAL_ID)
    used_raw: set[JsonScalar] = set()
    initial_records: list[ValueRecord] = []
    start_value = _fresh_identifier(rng, used_raw)
    start_name = names.value()
    initial_records.append(
        ValueRecord(start_name, start_value, chain_types[0], "initial")
    )
    for semantic_type in distractor_types:
        initial_records.append(
            ValueRecord(
                names.value(),
                _fresh_identifier(rng, used_raw),
                semantic_type,
                "initial",
            )
        )

    relevant_tools: list[ToolSpec] = []
    calls: list[ToolCall] = []
    chain_values: list[JsonScalar] = [start_value]
    current: JsonScalar = start_value
    for index in range(depth):
        salt_attempt = 0
        while True:
            salt = f"nominal:{seed}:{index + 1}:{salt_attempt}"
            tool = ToolSpec(
                name=names.tool(),
                description="Transform a reference value.",
                parameters=(
                    ParameterSpec(
                        "value",
                        chain_types[index],
                        "A reference value.",
                    ),
                ),
                output_name=names.value(),
                output_type=chain_types[index + 1],
                operation="derive_identifier",
                operation_args={"salt": salt},
            )
            call = ToolCall(tool.name, {"value": current})
            output = evaluate_operation(tool, call.arguments)
            if output not in used_raw:
                break
            salt_attempt += 1
        used_raw.add(output)
        relevant_tools.append(tool)
        calls.append(call)
        chain_values.append(output)
        current = output

    branch_tools: list[ToolSpec] = []
    branch_source_indexes: list[int] = []
    potential_raw = set(used_raw)
    for branch_index, output_type in enumerate(distractor_types):
        source_index = rng.randrange(depth)
        salt_attempt = 0
        while True:
            tool = ToolSpec(
                name=names.tool(),
                description="Transform a reference value.",
                parameters=(
                    ParameterSpec("value", chain_types[source_index], "A reference value."),
                ),
                output_name=names.value(),
                output_type=output_type,
                operation="derive_identifier",
                operation_args={
                    "salt": f"nominal-side:{seed}:{branch_index}:{salt_attempt}"
                },
            )
            branch_output = evaluate_operation(
                tool, {"value": chain_values[source_index]}
            )
            if branch_output not in potential_raw:
                break
            salt_attempt += 1
        potential_raw.add(branch_output)
        branch_tools.append(tool)
        branch_source_indexes.append(source_index)

    public_tools = _randomize_public_tools(relevant_tools, branch_tools, rng)
    pair_id = _pair_id(seed, TaskFamily.NOMINAL_ID, depth, distractor_count)
    return TaskInstance(
        pair_id=pair_id,
        task_id=f"{pair_id}:base",
        family=TaskFamily.NOMINAL_ID,
        condition=SchemaCondition.ERASED,
        depth=depth,
        distractor_count=distractor_count,
        seed=seed,
        prompt=(
            "Use the available tools and ledger values to produce the requested "
            f"value {relevant_tools[-1].output_name}."
        ),
        tools=tuple(public_tools),
        initial_values=tuple(initial_records),
        reference_calls=tuple(calls),
        target_name=relevant_tools[-1].output_name,
        target_type=chain_types[-1],
        target_value=current,
        metadata=_metadata(
            initial_records,
            chain_types,
            distractor_types,
            relevant_tools,
            branch_tools,
            branch_source_indexes,
            public_tools,
        ),
    )


def _generate_unit(
    seed: int,
    depth: int,
    distractor_count: int,
    rng: random.Random,
) -> TaskInstance:
    unit_scales = list(_MASS_UNIT_SCALES)
    rng.shuffle(unit_scales)
    selected = unit_scales[: depth + 1 + distractor_count]
    chain_units = selected[: depth + 1]
    distractor_units = selected[depth + 1 :]

    chain_types = tuple(_mass_type(unit) for unit, _ in chain_units)
    distractor_types = tuple(_mass_type(unit) for unit, _ in distractor_units)
    names = _OpaqueNamePool(seed, TaskFamily.UNIT)
    used_raw: set[JsonScalar] = set()
    start_value = _fresh_number(rng, used_raw)
    start_name = names.value()
    initial_records: list[ValueRecord] = [
        ValueRecord(start_name, start_value, chain_types[0], "initial")
    ]
    for semantic_type in distractor_types:
        initial_records.append(
            ValueRecord(
                names.value(),
                _fresh_number(rng, used_raw),
                semantic_type,
                "initial",
            )
        )

    relevant_tools: list[ToolSpec] = []
    calls: list[ToolCall] = []
    chain_values: list[JsonScalar] = [start_value]
    current: JsonScalar = start_value
    for index in range(depth):
        source_unit, source_scale = chain_units[index]
        target_unit, target_scale = chain_units[index + 1]
        factor = source_scale / target_scale
        tool = ToolSpec(
            name=names.tool(),
            description="Convert a measurement.",
            parameters=(
                ParameterSpec(
                    "value",
                    chain_types[index],
                    "A measurement.",
                ),
            ),
            output_name=names.value(),
            output_type=chain_types[index + 1],
            operation="scale",
            operation_args={"factor": factor, "precision": 12},
        )
        call = ToolCall(tool.name, {"value": current})
        output = evaluate_operation(tool, call.arguments)
        if output in used_raw:
            raise RuntimeError(
                f"conversion produced duplicate raw value: {source_unit} to {target_unit}"
        )
        used_raw.add(output)
        relevant_tools.append(tool)
        calls.append(call)
        chain_values.append(output)
        current = output

    branch_tools: list[ToolSpec] = []
    branch_source_indexes: list[int] = []
    potential_raw = set(used_raw)
    for output_type, (_, target_scale) in zip(distractor_types, distractor_units):
        source_index = rng.randrange(depth)
        _, source_scale = chain_units[source_index]
        tool = ToolSpec(
            name=names.tool(),
            description="Convert a measurement.",
            parameters=(
                ParameterSpec("value", chain_types[source_index], "A measurement."),
            ),
            output_name=names.value(),
            output_type=output_type,
            operation="scale",
            operation_args={
                "factor": source_scale / target_scale,
                "precision": 12,
            },
        )
        branch_output = evaluate_operation(
            tool, {"value": chain_values[source_index]}
        )
        if branch_output in potential_raw:
            raise RuntimeError("connected conversion produced a duplicate raw value")
        potential_raw.add(branch_output)
        branch_tools.append(tool)
        branch_source_indexes.append(source_index)

    public_tools = _randomize_public_tools(relevant_tools, branch_tools, rng)
    pair_id = _pair_id(seed, TaskFamily.UNIT, depth, distractor_count)
    return TaskInstance(
        pair_id=pair_id,
        task_id=f"{pair_id}:base",
        family=TaskFamily.UNIT,
        condition=SchemaCondition.ERASED,
        depth=depth,
        distractor_count=distractor_count,
        seed=seed,
        prompt=(
            "Use the available tools and ledger values to produce the requested "
            f"value {relevant_tools[-1].output_name}."
        ),
        tools=tuple(public_tools),
        initial_values=tuple(initial_records),
        reference_calls=tuple(calls),
        target_name=relevant_tools[-1].output_name,
        target_type=chain_types[-1],
        target_value=current,
        metadata=_metadata(
            initial_records,
            chain_types,
            distractor_types,
            relevant_tools,
            branch_tools,
            branch_source_indexes,
            public_tools,
        ),
    )


def _metadata(
    initial_records: list[ValueRecord],
    chain_types: tuple[SemanticType, ...],
    distractor_types: tuple[SemanticType, ...],
    relevant_tools: list[ToolSpec],
    branch_tools: list[ToolSpec],
    branch_source_indexes: list[int],
    public_tools: list[ToolSpec],
) -> dict[str, object]:
    relevant_edges = [
        [
            initial_records[0].name if index == 0 else relevant_tools[index - 1].name,
            tool.name,
        ]
        for index, tool in enumerate(relevant_tools)
    ]
    branch_edges = [
        [
            (
                initial_records[0].name
                if source_index == 0
                else relevant_tools[source_index - 1].name
            ),
            tool.name,
        ]
        for tool, source_index in zip(branch_tools, branch_source_indexes)
    ]
    return {
        "graph": {
            "nodes": [
                *(record.name for record in initial_records),
                *(tool.name for tool in relevant_tools),
                *(tool.name for tool in branch_tools),
            ],
            "edges": [
                *(
                    {"source": source, "target": target, "role": "relevant"}
                    for source, target in relevant_edges
                ),
                *(
                    {"source": source, "target": target, "role": "branch"}
                    for source, target in branch_edges
                ),
            ],
            "relevant_edges": relevant_edges,
            "branch_edges": branch_edges,
        },
        "chain_semantic_types": [item.name for item in chain_types],
        "distractor_semantic_types": [item.name for item in distractor_types],
        "raw_value_policy": "active-ledger-unique",
        "public_tool_order": [tool.name for tool in public_tools],
        "reference_order_visible_alignment": [
            tool.name
            for tool in public_tools
            if tool.name in {item.name for item in relevant_tools}
        ]
        == [tool.name for tool in relevant_tools],
    }


def _randomize_public_tools(
    relevant_tools: list[ToolSpec],
    branch_tools: list[ToolSpec],
    rng: random.Random,
) -> list[ToolSpec]:
    """Apply a seed-deterministic uniform shuffle to the public interface."""

    public_tools = [*relevant_tools, *branch_tools]
    rng.shuffle(public_tools)
    return public_tools


class _OpaqueNamePool:
    """Create deterministic names whose lexical form carries no graph role."""

    def __init__(self, seed: int, family: TaskFamily) -> None:
        self._namespace = f"opaque-v1|{seed}|{family.value}"
        self._counter = 0

    def tool(self) -> str:
        return self._next("tool")

    def value(self) -> str:
        return self._next("value")

    def _next(self, prefix: str) -> str:
        payload = f"{self._namespace}|{self._counter}".encode()
        self._counter += 1
        return f"{prefix}_{hashlib.sha256(payload).hexdigest()[:12]}"


def _make_shuffled_labels(
    task: TaskInstance,
    rng: random.Random,
) -> dict[str, str]:
    types: dict[str, SemanticType] = {}
    for record in task.initial_values:
        types[record.semantic_type.name] = record.semantic_type
    for tool in task.tools:
        types[tool.output_type.name] = tool.output_type
        for parameter in tool.parameters:
            types[parameter.semantic_type.name] = parameter.semantic_type

    # Each current family has one primitive and, for units, one dimension.  We
    # nevertheless group explicitly so future extensions cannot cross-shuffle
    # labels between incompatible primitive types or dimensions.
    # Producer-label inventory is controlled as well as primitive/dimension.
    # Mapping only among types that occur equally often on public producers
    # preserves the exact label multiset while corrupting every true edge.
    producer_counts = {name: 0 for name in types}
    for record in task.initial_values:
        producer_counts[record.semantic_type.name] += 1
    for tool in task.tools:
        producer_counts[tool.output_type.name] += 1

    groups: dict[tuple[PrimitiveType, str | None, int], list[str]] = {}
    for name, semantic_type in types.items():
        key = (
            semantic_type.primitive,
            semantic_type.dimension,
            producer_counts[name],
        )
        groups.setdefault(key, []).append(name)

    shuffled: dict[str, str] = {}
    for names in groups.values():
        names.sort()
        if len(names) < 2:
            raise ValueError("shuffled control requires at least two semantic types")
        offset = rng.randrange(1, len(names))
        for index, name in enumerate(names):
            shuffled[name] = names[(index + offset) % len(names)]
    return shuffled


def _fresh_identifier(rng: random.Random, used: set[JsonScalar]) -> str:
    while True:
        value = f"{rng.randrange(1_000_000_000_000):012d}"
        if value not in used:
            used.add(value)
            return value


def _fresh_number(rng: random.Random, used: set[JsonScalar]) -> float:
    while True:
        value = round(rng.uniform(10_000.0, 900_000.0), 6)
        if value not in used:
            used.add(value)
            return value


def _mass_type(unit: str) -> SemanticType:
    if not re.fullmatch(r"[a-z_]+", unit):
        raise ValueError(f"invalid unit name: {unit}")
    return SemanticType(
        name=f"Mass[{unit}]",
        primitive=PrimitiveType.NUMBER,
        dimension="mass",
        unit=unit,
    )


def _pair_id(
    seed: int,
    family: TaskFamily,
    depth: int,
    distractor_count: int,
) -> str:
    payload = f"v1|{seed}|{family.value}|{depth}|{distractor_count}".encode()
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return f"ste-{family.value}-d{depth}-x{distractor_count}-{digest}"
