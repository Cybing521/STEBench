"""External-validity split: public-schema-derived chains (protocol section 4).

Chains are authored in ``configs/external_chains.json`` from pinned public
BFCL tool definitions.  This module deterministically expands each chain spec
into the same strictly paired Erased/Typed/Shuffled ``TaskInstance`` views the
core generator produces, so the environment, runner, policies, and metrics
apply unchanged.  Unlike the core generator, tool and value names are the
naturalistic public names and every semantic label is unseen by the core
label inventory.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from .dataset import pair_payload_hash
from .environment import evaluate_operation, execute_reference_trace
from .generator import (
    _NOMINAL_NAMES,
    _fresh_identifier,
    _fresh_number,
    _make_shuffled_labels,
)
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

EXTERNAL_SPLIT = "external"
_NOMINAL_RAW_PATTERN = re.compile(r"\d{12}")
_REQUIRED_CHAIN_FIELDS = (
    "chain_id",
    "family",
    "seed",
    "source",
    "semantic_type_mapping",
    "adaptation_notes",
    "same_primitive_reason",
    "simulator_operation",
    "start",
    "chain_tools",
    "distractors",
)
_REQUIRED_SOURCE_FIELDS = ("registry", "file", "original_tools", "original_fields")


def load_external_config(path: str | Path) -> dict[str, Any]:
    """Load and structurally validate ``configs/external_chains.json``."""

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid external chain config JSON: {error.msg}") from error
    if not isinstance(payload, dict):
        raise ValueError("external chain config must be a JSON object")
    if payload.get("schema_version") != 1:
        raise ValueError("external chain config schema_version must be 1")
    registry = payload.get("source_registry")
    if not isinstance(registry, dict) or not registry:
        raise ValueError("external chain config requires a source_registry")
    for name, entry in registry.items():
        for key in ("url", "commit", "license"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise ValueError(f"source_registry[{name}] is missing {key}")
    chains = payload.get("chains")
    if not isinstance(chains, list) or not chains:
        raise ValueError("external chain config requires a non-empty chains list")
    if payload.get("chain_count") != len(chains):
        raise ValueError("chain_count disagrees with the chains list")

    seed_start = payload.get("seed_start")
    if not isinstance(seed_start, int) or isinstance(seed_start, bool):
        raise ValueError("seed_start must be an integer")
    seen_ids: set[str] = set()
    for index, chain in enumerate(chains):
        for field in _REQUIRED_CHAIN_FIELDS:
            if field not in chain:
                raise ValueError(f"chain {index} is missing required field {field!r}")
            if chain[field] in ("", None) and field != "distractors":
                raise ValueError(f"chain {index} has an empty {field!r}")
        source = chain["source"]
        for field in _REQUIRED_SOURCE_FIELDS:
            if not source.get(field):
                raise ValueError(
                    f"chain {chain['chain_id']} source is missing {field!r}"
                )
        if source["registry"] not in registry:
            raise ValueError(
                f"chain {chain['chain_id']} cites unknown registry {source['registry']!r}"
            )
        if chain["chain_id"] in seen_ids:
            raise ValueError(f"duplicate chain_id {chain['chain_id']!r}")
        seen_ids.add(chain["chain_id"])
        if chain["seed"] != seed_start + index:
            raise ValueError(
                f"chain {chain['chain_id']} seed must be {seed_start + index}"
            )
        if len(chain["distractors"]) < 2:
            raise ValueError(
                f"chain {chain['chain_id']} needs at least two distractors for the "
                "shuffled control"
            )
    return payload


def build_external_tasks(config: Mapping[str, Any]) -> tuple[TaskInstance, ...]:
    """Expand every chain spec into its three strictly paired views."""

    tasks: list[TaskInstance] = []
    for chain in config["chains"]:
        tasks.extend(_build_chain_triplet(chain))
    return tuple(tasks)


def _semantic_type(chain: Mapping[str, Any], label: str) -> SemanticType:
    if chain["family"] == TaskFamily.NOMINAL_ID.value:
        return SemanticType(label, PrimitiveType.STRING)
    dimension = chain["dimension"]
    return SemanticType(
        name=f"{dimension.capitalize()}[{label}]",
        primitive=PrimitiveType.NUMBER,
        dimension=dimension,
        unit=label,
    )


def _build_chain_triplet(
    chain: Mapping[str, Any],
) -> tuple[TaskInstance, TaskInstance, TaskInstance]:
    family = TaskFamily(chain["family"])
    seed = chain["seed"]
    chain_id = chain["chain_id"]
    chain_tools_spec = chain["chain_tools"]
    distractors = chain["distractors"]
    depth = len(chain_tools_spec)
    if chain.get("depth") != depth:
        raise ValueError(f"chain {chain_id} depth disagrees with chain_tools")

    chain_labels = [chain["start"]["label"]] + [
        item["output_label"] for item in chain_tools_spec
    ]
    for index, item in enumerate(chain_tools_spec):
        if item["input_label"] != chain_labels[index]:
            raise ValueError(
                f"chain {chain_id} tool {item['name']} input label breaks the chain"
            )
    distractor_labels = [item["label"] for item in distractors]
    if len(set(distractor_labels)) != len(distractor_labels):
        raise ValueError(f"chain {chain_id} distractor labels must be distinct")
    if set(distractor_labels) & set(chain_labels):
        raise ValueError(
            f"chain {chain_id} distractor labels must not appear on the chain"
        )

    rng = random.Random(seed)
    used_raw: set[JsonScalar] = set()

    def fresh(rng_: random.Random) -> JsonScalar:
        if family is TaskFamily.NOMINAL_ID:
            return _fresh_identifier(rng_, used_raw)
        return _fresh_number(rng_, used_raw)

    initial_records = [
        ValueRecord(
            chain["start"]["value_name"],
            fresh(rng),
            _semantic_type(chain, chain["start"]["label"]),
            "initial",
        )
    ]
    for item in distractors:
        initial_records.append(
            ValueRecord(
                item["initial_name"],
                fresh(rng),
                _semantic_type(chain, item["label"]),
                "initial",
            )
        )

    unit_scales = chain.get("unit_scales", {})

    def scale_factor(source_label: str, target_label: str) -> float:
        try:
            return unit_scales[source_label] / unit_scales[target_label]
        except KeyError as error:
            raise ValueError(
                f"chain {chain_id} is missing a unit scale for {error.args[0]!r}"
            ) from error

    def make_tool(
        name: str,
        param: str,
        input_label: str,
        output_name: str,
        output_label: str,
        salt_namespace: str,
        input_value: JsonScalar,
        raw_pool: set[JsonScalar],
    ) -> tuple[ToolSpec, JsonScalar]:
        parameters = (
            ParameterSpec(param, _semantic_type(chain, input_label), "See tool description."),
        )
        output_type = _semantic_type(chain, output_label)
        if family is TaskFamily.NOMINAL_ID:
            attempt = 0
            while True:
                tool = ToolSpec(
                    name=name,
                    description=f"Adapted from the public {name.split('__')[0]} signature.",
                    parameters=parameters,
                    output_name=output_name,
                    output_type=output_type,
                    operation="derive_identifier",
                    operation_args={"salt": f"{salt_namespace}:{attempt}"},
                )
                output = evaluate_operation(tool, {param: input_value})
                if output not in raw_pool:
                    return tool, output
                attempt += 1
        tool = ToolSpec(
            name=name,
            description=f"Adapted from the public {name.split('__')[0]} signature.",
            parameters=parameters,
            output_name=output_name,
            output_type=output_type,
            operation="scale",
            operation_args={
                "factor": scale_factor(input_label, output_label),
                "precision": 12,
            },
        )
        output = evaluate_operation(tool, {param: input_value})
        if output in raw_pool:
            raise ValueError(
                f"chain {chain_id} produced a duplicate raw value at {name}"
            )
        return tool, output

    relevant_tools: list[ToolSpec] = []
    calls: list[ToolCall] = []
    chain_values: list[JsonScalar] = [initial_records[0].value]
    current = initial_records[0].value
    for index, item in enumerate(chain_tools_spec):
        tool, output = make_tool(
            item["name"],
            item["param"],
            item["input_label"],
            item["output_name"],
            item["output_label"],
            f"ext|{chain_id}|chain|{index}",
            current,
            used_raw,
        )
        used_raw.add(output)
        relevant_tools.append(tool)
        calls.append(ToolCall(tool.name, {item["param"]: current}))
        chain_values.append(output)
        current = output

    branch_tools: list[ToolSpec] = []
    branch_source_indexes: list[int] = []
    potential_raw = set(used_raw)
    for branch_index, item in enumerate(distractors):
        source_index = rng.randrange(depth)
        tool, output = make_tool(
            item["branch_tool"],
            item["branch_param"],
            chain_labels[source_index],
            item["branch_output_name"],
            item["label"],
            f"ext|{chain_id}|branch|{branch_index}",
            chain_values[source_index],
            potential_raw,
        )
        potential_raw.add(output)
        branch_tools.append(tool)
        branch_source_indexes.append(source_index)

    public_tools = [*relevant_tools, *branch_tools]
    rng.shuffle(public_tools)

    _check_unique(
        chain_id,
        "tool name",
        [tool.name for tool in public_tools],
    )
    _check_unique(
        chain_id,
        "value name",
        [record.name for record in initial_records]
        + [tool.output_name for tool in public_tools],
    )

    pair_digest = hashlib.sha256(
        f"ext-v1|{chain_id}|{seed}|{family.value}|{depth}|{len(distractors)}".encode()
    ).hexdigest()[:16]
    pair_id = f"ext-{family.value}-d{depth}-x{len(distractors)}-{pair_digest}"

    base = TaskInstance(
        pair_id=pair_id,
        task_id=f"{pair_id}:base",
        family=family,
        condition=SchemaCondition.ERASED,
        depth=depth,
        distractor_count=len(distractors),
        seed=seed,
        prompt=(
            "Use the available tools and ledger values to produce the requested "
            f"value {relevant_tools[-1].output_name}."
        ),
        tools=tuple(public_tools),
        initial_values=tuple(initial_records),
        reference_calls=tuple(calls),
        target_name=relevant_tools[-1].output_name,
        target_type=_semantic_type(chain, chain_labels[-1]),
        target_value=current,
        metadata={
            "external_chain": {
                "chain_id": chain_id,
                "source": dict(chain["source"]),
                "semantic_type_mapping": dict(chain["semantic_type_mapping"]),
                "adaptation_notes": chain["adaptation_notes"],
                "same_primitive_reason": chain["same_primitive_reason"],
                "simulator_operation": chain["simulator_operation"],
                "unit_scales": dict(unit_scales),
            },
            "graph": {
                "relevant_edges": [
                    [
                        initial_records[0].name if index == 0 else relevant_tools[index - 1].name,
                        tool.name,
                    ]
                    for index, tool in enumerate(relevant_tools)
                ],
                "branch_edges": [
                    [
                        (
                            initial_records[0].name
                            if source_index == 0
                            else relevant_tools[source_index - 1].name
                        ),
                        tool.name,
                    ]
                    for tool, source_index in zip(branch_tools, branch_source_indexes)
                ],
            },
            "chain_semantic_types": [
                _semantic_type(chain, label).name for label in chain_labels
            ],
            "distractor_semantic_types": [
                _semantic_type(chain, label).name for label in distractor_labels
            ],
            "raw_value_policy": "active-ledger-unique",
            "public_tool_order": [tool.name for tool in public_tools],
        },
    )
    labels = _make_shuffled_labels(base, rng)
    erased = replace(
        base,
        task_id=f"{pair_id}:erased",
        condition=SchemaCondition.ERASED,
        shuffled_labels={},
    )
    typed = replace(
        base,
        task_id=f"{pair_id}:typed",
        condition=SchemaCondition.TYPED,
        shuffled_labels={},
    )
    shuffled = replace(
        base,
        task_id=f"{pair_id}:shuffled",
        condition=SchemaCondition.SHUFFLED,
        shuffled_labels=labels,
    )
    return erased, typed, shuffled


def _check_unique(chain_id: str, kind: str, names: Iterable[str]) -> None:
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError(f"chain {chain_id} contains a duplicate {kind}")


def validate_external_split(
    tasks: Iterable[TaskInstance],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate structure, pairing, provenance, oracle traces, and controls."""

    records = tuple(tasks)
    chains = {chain["chain_id"]: chain for chain in config["chains"]}
    expected = len(chains) * len(SchemaCondition)
    if len(records) != expected:
        raise ValueError(
            f"external split requires {expected} instances, got {len(records)}"
        )

    grouped: dict[str, list[TaskInstance]] = {}
    task_ids: set[str] = set()
    for task in records:
        if task.task_id in task_ids:
            raise ValueError(f"duplicate task_id: {task.task_id}")
        task_ids.add(task.task_id)
        grouped.setdefault(task.pair_id, []).append(task)
    if len(grouped) != len(chains):
        raise ValueError(
            f"external split requires {len(chains)} pairs, got {len(grouped)}"
        )

    core_labels = set(_NOMINAL_NAMES)
    oracle_failures: list[str] = []
    for pair_id, views in grouped.items():
        if {view.condition for view in views} != set(SchemaCondition):
            raise ValueError(f"pair {pair_id} does not contain exactly one of each view")
        hashes = {pair_payload_hash(view) for view in views}
        if len(hashes) != 1:
            raise ValueError(f"pair {pair_id} differs beyond condition labels")
        typed_view = next(
            view for view in views if view.condition is SchemaCondition.TYPED
        )
        chain_meta = typed_view.metadata.get("external_chain", {})
        chain_id = chain_meta.get("chain_id")
        if chain_id not in chains:
            raise ValueError(f"pair {pair_id} cites unknown chain {chain_id!r}")
        if typed_view.seed != chains[chain_id]["seed"]:
            raise ValueError(f"pair {pair_id} seed disagrees with chain {chain_id}")

        trace = execute_reference_trace(typed_view)
        if not (trace.completed and trace.target_matched):
            oracle_failures.append(pair_id)

        for label in (
            typed_view.metadata["chain_semantic_types"]
            + typed_view.metadata["distractor_semantic_types"]
        ):
            if label in core_labels or label.startswith("Mass["):
                raise ValueError(
                    f"pair {pair_id} reuses core-benchmark label {label!r}"
                )
        if typed_view.family is TaskFamily.NOMINAL_ID:
            for record in typed_view.initial_values:
                if not _NOMINAL_RAW_PATTERN.fullmatch(str(record.value)):
                    raise ValueError(
                        f"pair {pair_id} initial value {record.name} breaks the "
                        "uniform lexical format control"
                    )

    if oracle_failures:
        raise ValueError(
            "reference trace failed for pairs: " + ", ".join(sorted(oracle_failures))
        )

    families = sorted({task.family.value for task in records})
    return {
        "split": EXTERNAL_SPLIT,
        "base_task_count": len(grouped),
        "instance_count": len(records),
        "families": families,
        "condition_counts": {
            condition.value: sum(
                task.condition is condition for task in records
            )
            for condition in SchemaCondition
        },
        "seed_min": min(task.seed for task in records),
        "seed_max": max(task.seed for task in records),
        "oracle_reference_traces": "all-completed",
    }


def audit_external_split(
    tasks: Iterable[TaskInstance],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Emit the per-chain audit record required by protocol section 4."""

    summary = validate_external_split(tasks, config)
    audit_chains = []
    for chain in config["chains"]:
        audit_chains.append(
            {
                "chain_id": chain["chain_id"],
                "source_url": config["source_registry"][chain["source"]["registry"]]["url"],
                "license": config["source_registry"][chain["source"]["registry"]]["license"],
                "source_file": chain["source"]["file"],
                "original_tools": chain["source"]["original_tools"],
                "original_fields": chain["source"]["original_fields"],
                "adapted_tools": chain["source"].get("adapted_tools", {}),
                "parameter_adaptations": chain["source"].get("parameter_adaptations", []),
                "retyped_fields": chain["source"].get("retyped_fields", []),
                "semantic_type_mapping": chain["semantic_type_mapping"],
                "simulator_operation": chain["simulator_operation"],
                "same_primitive_reason": chain["same_primitive_reason"],
                "adaptation_notes": chain["adaptation_notes"],
                "automated_checks": {
                    "paired_views_equal": True,
                    "typed_reference_trace_completed": True,
                    "labels_unseen_by_core": True,
                    "raw_value_policy": "active-ledger-unique",
                },
                "independent_review": chain.get("independent_review"),
            }
        )
    return {
        "protocol_section": "research_protocol.md#external-validation",
        "summary": summary,
        "chains": audit_chains,
    }
