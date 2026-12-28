"""Runtime semantic-type ledger and type-guided recovery policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .environment import ExecutionEnvironment, ExecutionResult
from .policies import (
    DecisionKind,
    PolicyDecision,
    PolicyFeedback,
    PrimitivePolicy,
    resolve_bindings,
)
from .types import JsonScalar, SemanticType, ToolCall, ToolSpec, ValueRecord


class RuntimeLedger:
    """Append-only registry of values observed during a tool-use trajectory."""

    def __init__(self, records: Iterable[ValueRecord] = ()) -> None:
        self._records: dict[str, ValueRecord] = {}
        for record in records:
            self.register(record)

    def register(self, record: ValueRecord) -> None:
        if record.name in self._records:
            raise ValueError(f"value record '{record.name}' is already registered")
        self._records[record.name] = record

    def register_many(self, records: Iterable[ValueRecord]) -> None:
        for record in records:
            self.register(record)

    def get(self, name: str) -> ValueRecord:
        return self._records[name]

    def maybe_get(self, name: str) -> ValueRecord | None:
        return self._records.get(name)

    def records(self) -> tuple[ValueRecord, ...]:
        return tuple(self._records.values())

    def find_by_value(self, value: JsonScalar) -> tuple[ValueRecord, ...]:
        return tuple(
            record
            for record in self._records.values()
            if type(record.value) is type(value) and record.value == value
        )

    def candidates(self, semantic_type: SemanticType) -> tuple[ValueRecord, ...]:
        return tuple(
            record
            for record in self._records.values()
            if semantic_type.accepts(record.semantic_type)
        )

    def available_name(self, base: str) -> str:
        if base not in self._records:
            return base
        suffix = 1
        while f"{base}_{suffix}" in self._records:
            suffix += 1
        return f"{base}_{suffix}"


@dataclass(frozen=True, slots=True)
class PlannedCall:
    """A tool call whose arguments are ledger-record references."""

    tool_name: str
    bindings: tuple[tuple[str, str], ...]
    output_record_name: str | None = None

    def materialize(self, ledger: RuntimeLedger) -> ToolCall:
        arguments = {
            parameter: ledger.get(record_name).value
            for parameter, record_name in self.bindings
        }
        return ToolCall(self.tool_name, arguments)


@dataclass(frozen=True, slots=True)
class RecoveryPlan:
    """An ordered sequence of explicit conversion and/or final tool calls."""

    steps: tuple[PlannedCall, ...]


@dataclass(frozen=True, slots=True)
class RecoveryExecution:
    """Auditable result of executing a recovery plan with semantic checks on."""

    steps: tuple[ExecutionResult, ...]
    completed: bool
    final_output: ValueRecord | None


class TypedLedger:
    """Accept sound bindings and construct deterministic recovery plans."""

    def __init__(
        self,
        conversion_tools: Iterable[ToolSpec] = (),
        *,
        enable_conversion: bool = True,
        enable_repair: bool = True,
    ) -> None:
        self._conversion_tools = tuple(conversion_tools)
        self._enable_conversion = enable_conversion
        self._enable_repair = enable_repair

    def evaluate(
        self,
        tool: ToolSpec,
        call: ToolCall,
        ledger: RuntimeLedger,
        bindings: Mapping[str, str] | None = None,
    ) -> PolicyDecision:
        primitive_decision = PrimitivePolicy().evaluate(tool, call)
        if not primitive_decision.accepted:
            return primitive_decision

        resolved, resolution_feedback = resolve_bindings(
            tool, call, ledger, bindings
        )
        if resolution_feedback:
            return PolicyDecision(
                DecisionKind.REJECT,
                bindings=tuple(resolved.items()),
                feedback=resolution_feedback,
            )

        repaired = dict(resolved)
        conversion_steps: list[PlannedCall] = []
        recovery_feedback: list[PolicyFeedback] = []
        rejection_feedback: list[PolicyFeedback] = []

        for index, parameter in enumerate(tool.parameters):
            record = ledger.get(resolved[parameter.name])
            expected = parameter.semantic_type
            if expected.accepts(record.semantic_type):
                continue

            exact_candidates = ledger.candidates(expected)
            if len(exact_candidates) == 1:
                candidate = exact_candidates[0]
                repaired[parameter.name] = candidate.name
                recovery_feedback.append(
                    PolicyFeedback(
                        code="safe_rebind",
                        parameter=parameter.name,
                        expected_type=expected,
                        observed_type=record.semantic_type,
                        candidates=(candidate.name,),
                        message=(
                            f"Rebind '{parameter.name}' from '{record.name}' to the "
                            f"unique observed {expected.name} value '{candidate.name}'."
                        ),
                    )
                )
                continue
            if len(exact_candidates) > 1:
                names = tuple(candidate.name for candidate in exact_candidates)
                rejection_feedback.append(
                    PolicyFeedback(
                        code="ambiguous_semantic_candidates",
                        parameter=parameter.name,
                        expected_type=expected,
                        observed_type=record.semantic_type,
                        candidates=names,
                        message=(
                            f"Multiple {expected.name} values could repair "
                            f"'{parameter.name}' ({', '.join(names)}); refusing to guess."
                        ),
                    )
                )
                continue

            if not self._enable_conversion:
                rejection_feedback.append(
                    PolicyFeedback(
                        code="no_semantic_recovery",
                        parameter=parameter.name,
                        expected_type=expected,
                        observed_type=record.semantic_type,
                        message=(
                            f"No observed {expected.name} value can repair parameter "
                            f"'{parameter.name}' (conversion disabled)."
                        ),
                    )
                )
                continue

            converters = self._matching_converters(record.semantic_type, expected)
            if len(converters) == 1:
                converter = converters[0]
                output_record = ledger.available_name(
                    f"__typedledger_{tool.name}_{parameter.name}_{index}"
                )
                conversion_steps.append(
                    PlannedCall(
                        converter.name,
                        ((converter.parameters[0].name, record.name),),
                        output_record_name=output_record,
                    )
                )
                repaired[parameter.name] = output_record
                recovery_feedback.append(
                    PolicyFeedback(
                        code="explicit_unit_conversion",
                        parameter=parameter.name,
                        expected_type=expected,
                        observed_type=record.semantic_type,
                        candidates=(converter.name,),
                        message=(
                            f"Convert '{record.name}' from {record.semantic_type.name} "
                            f"to {expected.name} with '{converter.name}' before retrying."
                        ),
                    )
                )
                continue
            if len(converters) > 1:
                names = tuple(converter.name for converter in converters)
                rejection_feedback.append(
                    PolicyFeedback(
                        code="ambiguous_conversion_path",
                        parameter=parameter.name,
                        expected_type=expected,
                        observed_type=record.semantic_type,
                        candidates=names,
                        message=(
                            f"Multiple explicit conversions can produce {expected.name} "
                            f"({', '.join(names)}); refusing to guess."
                        ),
                    )
                )
                continue

            rejection_feedback.append(
                PolicyFeedback(
                    code="no_semantic_recovery",
                    parameter=parameter.name,
                    expected_type=expected,
                    observed_type=record.semantic_type,
                    message=(
                        f"No observed {expected.name} value or registered explicit "
                        f"conversion can repair parameter '{parameter.name}'."
                    ),
                )
            )

        if rejection_feedback:
            return PolicyDecision(
                DecisionKind.REJECT,
                bindings=tuple(resolved.items()),
                feedback=tuple(rejection_feedback),
            )
        if recovery_feedback:
            if not self._enable_repair:
                return PolicyDecision(
                    DecisionKind.REJECT,
                    bindings=tuple(resolved.items()),
                    feedback=tuple(recovery_feedback),
                )
            final_step = PlannedCall(tool.name, tuple(repaired.items()))
            return PolicyDecision(
                DecisionKind.RECOVER,
                bindings=tuple(resolved.items()),
                feedback=tuple(recovery_feedback),
                recovery_plan=RecoveryPlan(tuple(conversion_steps) + (final_step,)),
            )
        return PolicyDecision(
            DecisionKind.ACCEPT,
            call=call,
            bindings=tuple(resolved.items()),
        )

    def _matching_converters(
        self, source: SemanticType, target: SemanticType
    ) -> tuple[ToolSpec, ...]:
        if (
            source.unit is None
            or target.unit is None
            or source.unit == target.unit
            or not target.is_convertible_from(source)
        ):
            return ()
        return tuple(
            tool
            for tool in self._conversion_tools
            if len(tool.parameters) == 1
            and tool.parameters[0].semantic_type.accepts(source)
            and target.accepts(tool.output_type)
        )


def execute_recovery_plan(
    plan: RecoveryPlan,
    environment: ExecutionEnvironment,
    ledger: RuntimeLedger,
) -> RecoveryExecution:
    """Execute conversions and the repaired call through the real environment."""

    results: list[ExecutionResult] = []
    final_output: ValueRecord | None = None
    for planned in plan.steps:
        result = environment.execute_call(
            planned.materialize(ledger),
            enforce_semantic=True,
        )
        results.append(result)
        if not result.executed or result.output is None:
            return RecoveryExecution(tuple(results), False, None)
        runtime_record = result.output
        if planned.output_record_name is not None:
            runtime_record = ValueRecord(
                planned.output_record_name,
                result.output.value,
                result.output.semantic_type,
                result.output.source,
            )
        ledger.register(runtime_record)
        final_output = result.output
    return RecoveryExecution(tuple(results), bool(results), final_output)


def accepted_calls_are_semantically_sound(
    tool: ToolSpec,
    decision: PolicyDecision,
    ledger: RuntimeLedger,
) -> bool:
    """Check the guard-soundness invariant for an accepted decision."""

    if not decision.accepted:
        return True
    if decision.call is None:
        return False
    primitive = PrimitivePolicy().evaluate(tool, decision.call)
    if not primitive.accepted:
        return False
    bindings = decision.binding_map
    if set(bindings) != {parameter.name for parameter in tool.parameters}:
        return False
    for parameter in tool.parameters:
        record = ledger.maybe_get(bindings[parameter.name])
        if record is None:
            return False
        if not parameter.semantic_type.accepts(record.semantic_type):
            return False
        if (
            type(record.value) is not type(decision.call.arguments[parameter.name])
            or record.value != decision.call.arguments[parameter.name]
        ):
            return False
    return True
