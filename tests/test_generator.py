from dataclasses import fields
import json
import re

import pytest

from stebench.environment import ExecutionEnvironment
from stebench.generator import generate_task_triplet
from stebench.types import SchemaCondition, TaskFamily, ToolCall


@pytest.mark.parametrize("family", list(TaskFamily))
@pytest.mark.parametrize("depth", [2, 4, 6])
@pytest.mark.parametrize("distractor_count", [0, 2, 4])
def test_supported_matrix_generates_executable_tasks(
    family: TaskFamily,
    depth: int,
    distractor_count: int,
) -> None:
    erased, typed, shuffled = generate_task_triplet(
        seed=20260715,
        family=family,
        depth=depth,
        distractor_count=distractor_count,
    )

    assert [item.condition for item in (erased, typed, shuffled)] == [
        SchemaCondition.ERASED,
        SchemaCondition.TYPED,
        SchemaCondition.SHUFFLED,
    ]
    assert len({item.task_id for item in (erased, typed, shuffled)}) == 3
    assert all(
        item.task_id.startswith(f"{item.pair_id}:")
        for item in (erased, typed, shuffled)
    )
    assert len(erased.reference_calls) == depth
    assert len(erased.tools) == depth + distractor_count
    assert len(erased.initial_values) == distractor_count + 1
    trace = ExecutionEnvironment(erased).execute_reference_trace()
    assert trace.completed
    assert trace.target_matched


def test_generation_is_deterministic() -> None:
    first = generate_task_triplet(17, "nominal_id", 6, 4)
    second = generate_task_triplet(17, "nominal_id", 6, 4)

    assert first == second
    assert first != generate_task_triplet(18, "nominal_id", 6, 4)


@pytest.mark.parametrize("family", list(TaskFamily))
def test_public_names_are_opaque_and_do_not_encode_graph_roles(
    family: TaskFamily,
) -> None:
    task = generate_task_triplet(53, family, 6, 4)[0]
    tool_names = [tool.name for tool in task.tools]
    value_names = [record.name for record in task.initial_values] + [
        tool.output_name for tool in task.tools
    ]
    banned_roles = re.compile(
        r"stage|start|distractor|branch|main|source|target|step|final|chain",
        re.IGNORECASE,
    )

    assert all(re.fullmatch(r"tool_[0-9a-f]{12}", name) for name in tool_names)
    assert all(re.fullmatch(r"value_[0-9a-f]{12}", name) for name in value_names)
    assert not any(banned_roles.search(name) for name in [*tool_names, *value_names])
    assert len(tool_names) == len(set(tool_names))
    assert len(value_names) == len(set(value_names))
    assert all(
        tuple(parameter.name for parameter in tool.parameters) == ("value",)
        for tool in task.tools
    )


@pytest.mark.parametrize("family", list(TaskFamily))
def test_public_tool_order_is_randomized_without_a_fixed_reverse_rule(
    family: TaskFamily,
) -> None:
    alignments = [
        generate_task_triplet(seed, family, 2, 0)[0].metadata[
            "reference_order_visible_alignment"
        ]
        for seed in range(60)
    ]

    assert any(alignments)
    assert not all(alignments)
    assert 15 <= sum(alignments) <= 45


@pytest.mark.parametrize("family", list(TaskFamily))
def test_triplet_differs_only_in_condition_and_shuffled_labels(
    family: TaskFamily,
) -> None:
    triplet = generate_task_triplet(91, family, 4, 2)
    allowed_differences = {"task_id", "condition", "shuffled_labels"}

    for field in fields(triplet[0]):
        if field.name in allowed_differences:
            continue
        assert getattr(triplet[0], field.name) == getattr(triplet[1], field.name)
        assert getattr(triplet[1], field.name) == getattr(triplet[2], field.name)


def test_conditions_change_only_public_semantic_annotations() -> None:
    erased, typed, shuffled = generate_task_triplet(103, TaskFamily.UNIT, 2, 2)
    erased_schema = erased.public_tool_schemas()[0]
    typed_schema = typed.public_tool_schemas()[0]
    shuffled_schema = shuffled.public_tool_schemas()[0]
    erased_input = erased_schema["inputSchema"]["properties"]
    typed_input = typed_schema["inputSchema"]["properties"]
    shuffled_input = shuffled_schema["inputSchema"]["properties"]
    parameter_name = next(iter(erased_input))
    output_name = next(iter(typed_schema["outputSchema"]["properties"]))

    assert "x-semantic-type" not in erased_input[parameter_name]
    assert "x-unit" not in erased_input[parameter_name]
    assert typed_input[parameter_name]["x-semantic-type"] == (
        shuffled_input[parameter_name]["x-semantic-type"]
    )
    assert typed_input[parameter_name]["x-unit"] == (
        shuffled_input[parameter_name]["x-unit"]
    )
    assert typed_schema["outputSchema"]["properties"][output_name][
        "x-semantic-type"
    ] != shuffled_schema["outputSchema"]["properties"][output_name][
        "x-semantic-type"
    ]
    assert typed_schema["outputSchema"]["properties"][output_name]["x-unit"] != (
        shuffled_schema["outputSchema"]["properties"][output_name]["x-unit"]
    )


@pytest.mark.parametrize("family", list(TaskFamily))
def test_shuffled_control_breaks_every_reference_producer_consumer_label(
    family: TaskFamily,
) -> None:
    _, typed, shuffled = generate_task_triplet(109, family, 6, 4)
    typed_tools = {item["name"]: item for item in typed.public_tool_schemas()}
    shuffled_tools = {item["name"]: item for item in shuffled.public_tool_schemas()}

    for call in shuffled.reference_calls[1:]:
        consumer = shuffled_tools[call.tool_name]
        parameter = next(iter(consumer["inputSchema"]["properties"].values()))
        source_call = shuffled.reference_calls[
            [item.tool_name for item in shuffled.reference_calls].index(call.tool_name) - 1
        ]
        producer = shuffled_tools[source_call.tool_name]
        output = next(iter(producer["outputSchema"]["properties"].values()))
        typed_output = next(
            iter(
                typed_tools[source_call.tool_name]["outputSchema"]["properties"].values()
            )
        )

        assert parameter["x-semantic-type"] == typed_output["x-semantic-type"]
        assert output["x-semantic-type"] != parameter["x-semantic-type"]


@pytest.mark.parametrize("family", list(TaskFamily))
def test_shuffled_labels_are_deranged_within_compatible_group(
    family: TaskFamily,
) -> None:
    _, _, shuffled = generate_task_triplet(123, family, 6, 4)

    assert shuffled.shuffled_labels
    assert all(
        source != target for source, target in shuffled.shuffled_labels.items()
    )
    assert set(shuffled.shuffled_labels) == set(shuffled.shuffled_labels.values())
    if family is TaskFamily.UNIT:
        assert all(
            source.startswith("Mass[") and target.startswith("Mass[")
            for source, target in shuffled.shuffled_labels.items()
        )


def test_nominal_raw_values_have_one_type_neutral_lexical_format() -> None:
    task = generate_task_triplet(77, TaskFamily.NOMINAL_ID, 6, 4)[0]
    environment = ExecutionEnvironment(task)
    trace = environment.execute_reference_trace()

    assert trace.completed
    raw_values = [record.value for record in environment.ledger]
    assert all(isinstance(value, str) for value in raw_values)
    assert all(re.fullmatch(r"\d{12}", value) for value in raw_values)
    assert len(raw_values) == len(set(raw_values))


@pytest.mark.parametrize("family", list(TaskFamily))
def test_raw_values_remain_unique_in_active_reference_ledger(
    family: TaskFamily,
) -> None:
    task = generate_task_triplet(404, family, 6, 4)[0]
    environment = ExecutionEnvironment(task)

    trace = environment.execute_reference_trace()
    keys = [json.dumps(record.value, allow_nan=False) for record in environment.ledger]
    assert trace.completed
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("family", list(TaskFamily))
@pytest.mark.parametrize("distractor_count", [0, 2, 4])
def test_metadata_separates_relevant_and_connected_branch_edges(
    family: TaskFamily,
    distractor_count: int,
) -> None:
    task = generate_task_triplet(421, family, 4, distractor_count)[0]
    graph = task.metadata["graph"]
    assert isinstance(graph, dict)
    relevant_edges = graph["relevant_edges"]
    branch_edges = graph["branch_edges"]
    assert isinstance(relevant_edges, list)
    assert isinstance(branch_edges, list)

    assert len(relevant_edges) == task.depth
    assert len(branch_edges) == distractor_count
    assert [edge[1] for edge in relevant_edges] == [
        call.tool_name for call in task.reference_calls
    ]
    assert {edge["role"] for edge in graph["edges"]} == (
        {"relevant", "branch"} if distractor_count else {"relevant"}
    )


@pytest.mark.parametrize("family", list(TaskFamily))
def test_connected_branch_tools_are_executable_dead_ends(
    family: TaskFamily,
) -> None:
    task = generate_task_triplet(431, family, 6, 4)[0]
    environment = ExecutionEnvironment(task)
    trace = environment.execute_reference_trace()
    assert trace.completed and trace.target_matched

    graph = task.metadata["graph"]
    assert isinstance(graph, dict)
    tool_by_name = {tool.name: tool for tool in task.tools}
    record_by_name = {record.name: record for record in environment.ledger}
    relevant_names = {call.tool_name for call in task.reference_calls}
    branch_targets = {edge[1] for edge in graph["branch_edges"]}
    assert branch_targets.isdisjoint(relevant_names)

    for source_node, branch_name in graph["branch_edges"]:
        if source_node in record_by_name:
            source_record = record_by_name[source_node]
        else:
            source_tool = tool_by_name[source_node]
            source_record = record_by_name[source_tool.output_name]
        branch_tool = tool_by_name[branch_name]
        assert branch_tool.output_type.name in task.metadata[
            "distractor_semantic_types"
        ]
        result = environment.execute_call(
            ToolCall(branch_name, {"value": source_record.value}),
            enforce_semantic=True,
        )
        assert result.executed
        assert result.validation.semantic_valid


@pytest.mark.parametrize(
    ("kwargs", "error_type"),
    [
        ({"seed": 1, "family": "unknown", "depth": 2, "distractor_count": 0}, ValueError),
        ({"seed": 1, "family": "unit", "depth": 3, "distractor_count": 0}, ValueError),
        ({"seed": 1, "family": "unit", "depth": 2, "distractor_count": 1}, ValueError),
        ({"seed": 1, "family": "unit", "depth": 2, "distractor_count": False}, ValueError),
        ({"seed": True, "family": "unit", "depth": 2, "distractor_count": 0}, TypeError),
    ],
)
def test_generation_rejects_unsupported_requests(
    kwargs: dict[str, object],
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        generate_task_triplet(**kwargs)  # type: ignore[arg-type]
