import json
from collections import Counter

import pytest

from stebench.generator import generate_task_triplet
from stebench.prompts import PromptVariant, initial_messages, tool_result_message
from stebench.types import (
    ParameterSpec,
    PrimitiveType,
    SchemaCondition,
    SemanticType,
    TaskFamily,
    TaskInstance,
    ToolSpec,
    ValueRecord,
)


def _task(condition: SchemaCondition) -> TaskInstance:
    customer_id = SemanticType("CustomerID", PrimitiveType.STRING)
    order_id = SemanticType("OrderID", PrimitiveType.STRING)
    value = ValueRecord("input_0", "48392017", customer_id, "initial")
    tool = ToolSpec(
        name="resolve",
        description="Resolve a record.",
        parameters=(ParameterSpec("value", customer_id),),
        output_name="result",
        output_type=order_id,
        operation="derive_identifier",
        operation_args={"salt": "test"},
    )
    labels = (
        {"CustomerID": "OrderID", "OrderID": "CustomerID"}
        if condition is SchemaCondition.SHUFFLED
        else {}
    )
    return TaskInstance(
        pair_id="pair-1",
        task_id=f"pair-1-{condition.value}",
        family=TaskFamily.NOMINAL_ID,
        condition=condition,
        depth=2,
        distractor_count=0,
        seed=1,
        prompt="Resolve the final record.",
        tools=(tool,),
        initial_values=(value,),
        reference_calls=(),
        target_name="result",
        target_type=customer_id,
        target_value="92837465",
        shuffled_labels=labels,
    )


def _without_annotations(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: _without_annotations(item)
            for key, item in value.items()
            if not key.startswith("x-")
        }
    if isinstance(value, list):
        return [_without_annotations(item) for item in value]
    return value


def _normalized_messages(messages: list[dict[str, object]]) -> object:
    normalized: list[dict[str, object]] = []
    for message in messages:
        item = dict(message)
        if item.get("role") == "user" and isinstance(item.get("content"), str):
            item["content"] = json.loads(item["content"])
        normalized.append(item)
    return _without_annotations(normalized)


def test_initial_messages_differ_only_in_semantic_annotations() -> None:
    erased = initial_messages(_task(SchemaCondition.ERASED))
    typed = initial_messages(_task(SchemaCondition.TYPED))
    shuffled = initial_messages(_task(SchemaCondition.SHUFFLED))

    assert _normalized_messages(erased) == _normalized_messages(typed)
    assert _normalized_messages(typed) == _normalized_messages(shuffled)
    assert "CustomerID" not in json.dumps(erased)
    assert "CustomerID" in json.dumps(typed)
    assert json.dumps(typed) != json.dumps(shuffled)


def test_initial_messages_preserve_output_contract_for_openai_tools() -> None:
    payload = json.loads(initial_messages(_task(SchemaCondition.ERASED))[1]["content"])

    assert payload["tool_output_contracts"] == [
        {
            "tool_name": "resolve",
            "output_name": "result",
            "schema": {"type": "string"},
        }
    ]
    assert payload["tool_input_contracts"][0]["tool_name"] == "resolve"
    assert payload["tool_input_contracts"][0]["input_schema"]["properties"] == {
        "value": {
            "type": "string",
            "description": "",
        }
    }


def test_typed_annotations_are_present_in_visible_user_payload() -> None:
    typed = initial_messages(_task(SchemaCondition.TYPED))[1]["content"]
    erased = initial_messages(_task(SchemaCondition.ERASED))[1]["content"]

    assert '"x-semantic-type": "CustomerID"' in typed
    assert "x-semantic-type" not in erased


@pytest.mark.parametrize("family", list(TaskFamily))
def test_initial_value_display_order_has_no_fixed_start_position(
    family: TaskFamily,
) -> None:
    positions: set[int] = set()
    for seed in range(60):
        task = generate_task_triplet(seed, family, 4, 4)[0]
        hidden_start_name = task.initial_values[0].name
        payload = json.loads(initial_messages(task)[1]["content"])
        displayed_names = [item["name"] for item in payload["available_values"]]
        positions.add(displayed_names.index(hidden_start_name))

    assert positions == {0, 1, 2, 3, 4}


@pytest.mark.parametrize("family", list(TaskFamily))
def test_shuffled_producer_labels_preserve_inventory_but_break_start_edge(
    family: TaskFamily,
) -> None:
    _, typed, shuffled = generate_task_triplet(151, family, 6, 4)
    typed_payload = json.loads(initial_messages(typed)[1]["content"])
    shuffled_payload = json.loads(initial_messages(shuffled)[1]["content"])

    def producer_labels(payload: dict[str, object]) -> list[str]:
        values = payload["available_values"]
        outputs = payload["tool_output_contracts"]
        assert isinstance(values, list) and isinstance(outputs, list)
        return [
            item["schema"]["x-semantic-type"]  # type: ignore[index]
            for item in [*values, *outputs]
        ]

    assert Counter(producer_labels(typed_payload)) == Counter(
        producer_labels(shuffled_payload)
    )

    start_name = typed.initial_values[0].name
    typed_start = next(
        item for item in typed_payload["available_values"] if item["name"] == start_name
    )
    shuffled_start = next(
        item
        for item in shuffled_payload["available_values"]
        if item["name"] == start_name
    )
    first_tool_name = typed.reference_calls[0].tool_name
    typed_first_tool = next(tool for tool in typed.tools if tool.name == first_tool_name)
    expected_label = typed_first_tool.parameters[0].semantic_type.name

    assert typed_start["schema"]["x-semantic-type"] == expected_label
    assert shuffled_start["schema"]["x-semantic-type"] != expected_label


def test_restatement_contains_public_values_but_not_hidden_types() -> None:
    record = _task(SchemaCondition.ERASED).initial_values[0]

    message = tool_result_message(
        tool_call_id="call-1",
        tool_name="resolve",
        output_name="result",
        output_value="92837465",
        observed_values=(record,),
        variant=PromptVariant.VARIABLE_RESTATEMENT,
    )

    assert "observed_values" in message["content"]
    assert "CustomerID" not in message["content"]
