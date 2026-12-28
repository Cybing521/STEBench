from dataclasses import replace

import pytest

from stebench.environment import ExecutionEnvironment, execute_reference_trace
from stebench.generator import generate_task_triplet
from stebench.types import TaskFamily, ToolCall, ValueRecord


@pytest.mark.parametrize("family", list(TaskFamily))
def test_reference_trace_is_primitive_and_semantically_valid(
    family: TaskFamily,
) -> None:
    task = generate_task_triplet(11, family, 6, 4)[0]

    trace = execute_reference_trace(task)

    assert trace.completed
    assert trace.target_matched
    assert trace.final_value is not None
    assert trace.final_value.value == task.target_value
    assert all(step.executed for step in trace.steps)
    assert all(step.validation.primitive_valid for step in trace.steps)
    assert all(step.validation.semantic_valid for step in trace.steps)
    assert not any(step.validation.silent_semantic_error for step in trace.steps)


@pytest.mark.parametrize("family", list(TaskFamily))
def test_wrong_domain_value_is_a_silent_semantic_error(
    family: TaskFamily,
) -> None:
    task = generate_task_triplet(22, family, 2, 2)[0]
    distractor = task.initial_values[1]
    parameter_name = task.tools[0].parameters[0].name
    faulty_call = ToolCall(
        task.tools[0].name,
        {parameter_name: distractor.value},
    )
    environment = ExecutionEnvironment(task)

    validation = environment.validate_call(faulty_call)
    primitive_only_result = environment.execute_call(faulty_call)

    assert validation.primitive_valid
    assert not validation.semantic_valid
    assert validation.silent_semantic_error
    assert "expected semantic type" in validation.errors[0]
    assert primitive_only_result.executed
    assert primitive_only_result.output is not None


@pytest.mark.parametrize("family", list(TaskFamily))
def test_semantic_guard_blocks_same_fault_injection(family: TaskFamily) -> None:
    task = generate_task_triplet(29, family, 2, 2)[0]
    distractor = task.initial_values[1]
    parameter_name = task.tools[0].parameters[0].name
    call = ToolCall(task.tools[0].name, {parameter_name: distractor.value})
    environment = ExecutionEnvironment(task)

    result = environment.execute_call(call, enforce_semantic=True)

    assert result.validation.primitive_valid
    assert result.validation.silent_semantic_error
    assert not result.executed
    assert result.output is None
    assert result.error == "semantic validation failed"
    assert len(environment.ledger) == len(task.initial_values)


@pytest.mark.parametrize(
    ("family", "wrong_value"),
    [(TaskFamily.NOMINAL_ID, 1234), (TaskFamily.UNIT, "000000001234")],
)
def test_wrong_primitive_is_not_a_silent_semantic_error(
    family: TaskFamily,
    wrong_value: object,
) -> None:
    task = generate_task_triplet(31, family, 2, 0)[0]
    parameter_name = task.tools[0].parameters[0].name
    call = ToolCall(task.tools[0].name, {parameter_name: wrong_value})  # type: ignore[dict-item]
    environment = ExecutionEnvironment(task)

    result = environment.execute_call(call)

    assert not result.validation.primitive_valid
    assert not result.validation.semantic_valid
    assert not result.validation.silent_semantic_error
    assert not result.executed


@pytest.mark.parametrize(
    ("family", "untracked_value"),
    [(TaskFamily.NOMINAL_ID, "999999999999"), (TaskFamily.UNIT, 9_999_999.125)],
)
def test_untracked_literal_is_primitive_valid_but_semantically_invalid(
    family: TaskFamily,
    untracked_value: object,
) -> None:
    task = generate_task_triplet(37, family, 2, 0)[0]
    parameter_name = task.tools[0].parameters[0].name
    call = ToolCall(
        task.tools[0].name,
        {parameter_name: untracked_value},  # type: ignore[dict-item]
    )
    environment = ExecutionEnvironment(task)

    validation = environment.validate_call(call)

    assert validation.primitive_valid
    assert not validation.semantic_valid
    assert validation.silent_semantic_error
    assert validation.errors == (
        f"argument {parameter_name} uses an untracked value",
    )


def test_missing_and_extra_arguments_fail_primitive_validation() -> None:
    task = generate_task_triplet(41, TaskFamily.NOMINAL_ID, 2, 0)[0]
    environment = ExecutionEnvironment(task)

    missing = environment.validate_call(ToolCall(task.tools[0].name, {}))
    extra = environment.validate_call(
        ToolCall(
            task.tools[0].name,
            {
                task.tools[0].parameters[0].name: task.initial_values[0].value,
                "unexpected": "000000000000",
            },
        )
    )

    assert not missing.primitive_valid
    assert "missing argument" in missing.errors[0]
    assert not extra.primitive_valid
    assert any("unexpected argument" in item for item in extra.errors)


def test_unknown_tool_fails_primitive_validation() -> None:
    task = generate_task_triplet(43, TaskFamily.UNIT, 2, 0)[0]
    environment = ExecutionEnvironment(task)

    validation = environment.validate_call(ToolCall("not_a_tool", {}))

    assert not validation.primitive_valid
    assert validation.errors == ("unknown tool: not_a_tool",)


def test_duplicate_raw_initial_values_are_rejected() -> None:
    task = generate_task_triplet(47, TaskFamily.NOMINAL_ID, 2, 2)[0]
    first, second, *rest = task.initial_values
    duplicate = ValueRecord(
        name=second.name,
        value=first.value,
        semantic_type=second.semantic_type,
        source=second.source,
    )
    invalid_task = replace(task, initial_values=(first, duplicate, *rest))

    with pytest.raises(ValueError, match="raw value is not unique"):
        ExecutionEnvironment(invalid_task)

