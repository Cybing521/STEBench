"""Deterministic executable environment for STEBench task instances.

The environment deliberately separates JSON/primitive validity from hidden
semantic validity.  A primitive-only executor may therefore run a call that is
well formed but binds a value from the wrong semantic domain; such a call is
reported as a silent semantic error.  Passing ``enforce_semantic=True`` turns
the same environment into a semantic guard that blocks the call.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from typing import Mapping

from .types import (
    JsonScalar,
    PrimitiveType,
    TaskInstance,
    ToolCall,
    ToolSpec,
    ValueRecord,
)


@dataclass(frozen=True, slots=True)
class CallValidation:
    """Independent primitive and semantic validation results for one call."""

    primitive_valid: bool
    semantic_valid: bool
    silent_semantic_error: bool
    errors: tuple[str, ...] = ()
    argument_sources: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Outcome of validating and, when allowed, executing one tool call."""

    call: ToolCall
    validation: CallValidation
    executed: bool
    output: ValueRecord | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class TraceResult:
    """Outcome of executing a task's complete reference trace."""

    steps: tuple[ExecutionResult, ...]
    completed: bool
    target_matched: bool
    final_value: ValueRecord | None


class ExecutionEnvironment:
    """Execute tools against an active, provenance-carrying value ledger."""

    def __init__(self, task: TaskInstance) -> None:
        self.task = task
        self._tools = _index_tools(task.tools)
        self._values_by_name: dict[str, ValueRecord] = {}
        self._values_by_raw: dict[str, ValueRecord] = {}
        self._history: list[ExecutionResult] = []
        for record in task.initial_values:
            self._register(record)

    @property
    def ledger(self) -> tuple[ValueRecord, ...]:
        """Return active values in deterministic insertion order."""

        return tuple(self._values_by_name.values())

    @property
    def history(self) -> tuple[ExecutionResult, ...]:
        return tuple(self._history)

    def find_value(self, raw_value: JsonScalar) -> ValueRecord | None:
        """Resolve a raw argument to its unique active ledger record."""

        return self._values_by_raw.get(_raw_key(raw_value))

    def validate_call(self, call: ToolCall) -> CallValidation:
        """Validate a call without mutating the environment."""

        tool = self._tools.get(call.tool_name)
        if tool is None:
            return CallValidation(
                primitive_valid=False,
                semantic_valid=False,
                silent_semantic_error=False,
                errors=(f"unknown tool: {call.tool_name}",),
            )

        expected_names = tuple(parameter.name for parameter in tool.parameters)
        expected_set = set(expected_names)
        actual_set = set(call.arguments)
        primitive_errors: list[str] = []
        for missing in sorted(expected_set - actual_set):
            primitive_errors.append(f"missing argument: {missing}")
        for unexpected in sorted(actual_set - expected_set):
            primitive_errors.append(f"unexpected argument: {unexpected}")

        for parameter in tool.parameters:
            if parameter.name not in call.arguments:
                continue
            value = call.arguments[parameter.name]
            if not _matches_primitive(value, parameter.semantic_type.primitive):
                primitive_errors.append(
                    f"argument {parameter.name} expected primitive "
                    f"{parameter.semantic_type.primitive.value}"
                )

        if primitive_errors:
            return CallValidation(
                primitive_valid=False,
                semantic_valid=False,
                silent_semantic_error=False,
                errors=tuple(primitive_errors),
            )

        semantic_errors: list[str] = []
        sources: list[tuple[str, str]] = []
        for parameter in tool.parameters:
            raw_value = call.arguments[parameter.name]
            record = self.find_value(raw_value)
            if record is None:
                semantic_errors.append(
                    f"argument {parameter.name} uses an untracked value"
                )
                continue
            sources.append((parameter.name, record.name))
            if not parameter.semantic_type.accepts(record.semantic_type):
                semantic_errors.append(
                    f"argument {parameter.name} expected semantic type "
                    f"{parameter.semantic_type.name}, got {record.semantic_type.name}"
                )

        semantic_valid = not semantic_errors
        return CallValidation(
            primitive_valid=True,
            semantic_valid=semantic_valid,
            silent_semantic_error=not semantic_valid,
            errors=tuple(semantic_errors),
            argument_sources=tuple(sources),
        )

    def execute_call(
        self,
        call: ToolCall,
        *,
        enforce_semantic: bool = False,
    ) -> ExecutionResult:
        """Validate and execute a call under primitive-only or semantic policy."""

        validation = self.validate_call(call)
        if not validation.primitive_valid:
            result = ExecutionResult(
                call=call,
                validation=validation,
                executed=False,
                error="primitive validation failed",
            )
            self._history.append(result)
            return result
        if enforce_semantic and not validation.semantic_valid:
            result = ExecutionResult(
                call=call,
                validation=validation,
                executed=False,
                error="semantic validation failed",
            )
            self._history.append(result)
            return result

        tool = self._tools[call.tool_name]
        try:
            raw_output = evaluate_operation(tool, call.arguments)
        except (TypeError, ValueError, InvalidOperation) as exc:
            result = ExecutionResult(
                call=call,
                validation=validation,
                executed=False,
                error=f"operation failed: {exc}",
            )
            self._history.append(result)
            return result

        if not _matches_primitive(raw_output, tool.output_type.primitive):
            result = ExecutionResult(
                call=call,
                validation=validation,
                executed=False,
                error="operation returned the wrong primitive type",
            )
            self._history.append(result)
            return result

        output_name = self._next_output_name(tool.output_name)
        output = ValueRecord(
            name=output_name,
            value=raw_output,
            semantic_type=tool.output_type,
            source=f"tool:{tool.name}",
        )
        try:
            self._register(output)
        except ValueError as exc:
            result = ExecutionResult(
                call=call,
                validation=validation,
                executed=False,
                error=f"ledger registration failed: {exc}",
            )
            self._history.append(result)
            return result

        result = ExecutionResult(
            call=call,
            validation=validation,
            executed=True,
            output=output,
        )
        self._history.append(result)
        return result

    def execute_reference_trace(self) -> TraceResult:
        """Execute the declared reference trace with semantic checks enabled."""

        steps: list[ExecutionResult] = []
        for call in self.task.reference_calls:
            step = self.execute_call(call, enforce_semantic=True)
            steps.append(step)
            if not step.executed:
                break

        final_value = self._values_by_name.get(self.task.target_name)
        target_matched = (
            final_value is not None
            and final_value.value == self.task.target_value
            and final_value.semantic_type == self.task.target_type
        )
        completed = len(steps) == len(self.task.reference_calls) and all(
            step.executed and step.validation.semantic_valid for step in steps
        )
        return TraceResult(
            steps=tuple(steps),
            completed=completed,
            target_matched=target_matched,
            final_value=final_value,
        )

    def _register(self, record: ValueRecord) -> None:
        if record.name in self._values_by_name:
            raise ValueError(f"duplicate ledger name: {record.name}")
        key = _raw_key(record.value)
        if key in self._values_by_raw:
            previous = self._values_by_raw[key]
            raise ValueError(
                f"raw value is not unique: {record.name} conflicts with {previous.name}"
            )
        self._values_by_name[record.name] = record
        self._values_by_raw[key] = record

    def _next_output_name(self, base_name: str) -> str:
        if base_name not in self._values_by_name:
            return base_name
        suffix = 2
        while f"{base_name}__{suffix}" in self._values_by_name:
            suffix += 1
        return f"{base_name}__{suffix}"


def execute_reference_trace(task: TaskInstance) -> TraceResult:
    """Convenience wrapper for executing a reference trace in a fresh ledger."""

    return ExecutionEnvironment(task).execute_reference_trace()


def evaluate_operation(
    tool: ToolSpec,
    arguments: Mapping[str, JsonScalar],
) -> JsonScalar:
    """Evaluate one of the small, auditable benchmark operations."""

    ordered_inputs = [arguments[parameter.name] for parameter in tool.parameters]
    if tool.operation == "identity":
        if len(ordered_inputs) != 1:
            raise ValueError("identity expects exactly one input")
        return ordered_inputs[0]

    if tool.operation == "derive_identifier":
        if len(ordered_inputs) != 1 or not isinstance(ordered_inputs[0], str):
            raise TypeError("derive_identifier expects one string input")
        salt = tool.operation_args.get("salt")
        if not isinstance(salt, str):
            raise TypeError("derive_identifier requires a string salt")
        payload = f"{salt}|{ordered_inputs[0]}".encode("utf-8")
        number = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        return f"{number % 1_000_000_000_000:012d}"

    if tool.operation == "scale":
        if len(ordered_inputs) != 1 or not _is_number(ordered_inputs[0]):
            raise TypeError("scale expects one numeric input")
        factor = tool.operation_args.get("factor")
        precision = tool.operation_args.get("precision", 12)
        if not _is_number(factor):
            raise TypeError("scale requires a numeric factor")
        if not isinstance(precision, int) or isinstance(precision, bool):
            raise TypeError("scale precision must be an integer")
        value = Decimal(str(ordered_inputs[0])) * Decimal(str(factor))
        result = round(float(value), precision)
        if not math.isfinite(result):
            raise ValueError("scale produced a non-finite number")
        return result

    raise ValueError(f"unsupported operation: {tool.operation}")


def _index_tools(tools: tuple[ToolSpec, ...]) -> dict[str, ToolSpec]:
    indexed: dict[str, ToolSpec] = {}
    for tool in tools:
        if tool.name in indexed:
            raise ValueError(f"duplicate tool name: {tool.name}")
        indexed[tool.name] = tool
    return indexed


def _matches_primitive(value: JsonScalar, primitive: PrimitiveType) -> bool:
    if primitive is PrimitiveType.STRING:
        return isinstance(value, str)
    if primitive is PrimitiveType.NUMBER:
        return _is_number(value)
    if primitive is PrimitiveType.INTEGER:
        return isinstance(value, int) and not isinstance(value, bool)
    if primitive is PrimitiveType.BOOLEAN:
        return isinstance(value, bool)
    return False


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _raw_key(value: JsonScalar) -> str:
    """Use JSON's lexical form so every active raw scalar has one owner."""

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite numbers are not JSON scalars")
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


# Readable alias for callers that prefer a benchmark-specific class name.
STEBenchEnvironment = ExecutionEnvironment

