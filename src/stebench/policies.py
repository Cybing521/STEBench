"""Validation policies used as TypedLedger baselines."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
from typing import TYPE_CHECKING, Mapping

from .types import ParameterSpec, PrimitiveType, SemanticType, ToolCall, ToolSpec

if TYPE_CHECKING:
    from .typed_ledger import RecoveryPlan, RuntimeLedger


class DecisionKind(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"
    RECOVER = "recover"


@dataclass(frozen=True, slots=True)
class PolicyFeedback:
    """Machine-readable feedback with a human-readable explanation."""

    code: str
    message: str
    parameter: str | None = None
    expected_type: SemanticType | None = None
    observed_type: SemanticType | None = None
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    kind: DecisionKind
    call: ToolCall | None = None
    bindings: tuple[tuple[str, str], ...] = ()
    feedback: tuple[PolicyFeedback, ...] = ()
    recovery_plan: RecoveryPlan | None = None

    @property
    def accepted(self) -> bool:
        return self.kind is DecisionKind.ACCEPT

    @property
    def binding_map(self) -> dict[str, str]:
        return dict(self.bindings)


class PrimitivePolicy:
    """Accept calls based only on tool shape and JSON primitive types."""

    def evaluate(self, tool: ToolSpec, call: ToolCall) -> PolicyDecision:
        feedback = _primitive_feedback(tool, call)
        if feedback:
            return PolicyDecision(DecisionKind.REJECT, feedback=feedback)
        return PolicyDecision(DecisionKind.ACCEPT, call=call)


class RejectOnlyGuard:
    """Reject semantic mismatches without attempting to repair the call."""

    def evaluate(
        self,
        tool: ToolSpec,
        call: ToolCall,
        ledger: RuntimeLedger,
        bindings: Mapping[str, str] | None = None,
    ) -> PolicyDecision:
        primitive_feedback = _primitive_feedback(tool, call)
        if primitive_feedback:
            return PolicyDecision(DecisionKind.REJECT, feedback=primitive_feedback)

        resolved, resolution_feedback = resolve_bindings(
            tool, call, ledger, bindings
        )
        if resolution_feedback:
            return PolicyDecision(
                DecisionKind.REJECT,
                bindings=tuple(resolved.items()),
                feedback=resolution_feedback,
            )

        semantic_feedback: list[PolicyFeedback] = []
        for parameter in tool.parameters:
            record = ledger.get(resolved[parameter.name])
            if not parameter.semantic_type.accepts(record.semantic_type):
                semantic_feedback.append(
                    PolicyFeedback(
                        code="semantic_type_mismatch",
                        parameter=parameter.name,
                        expected_type=parameter.semantic_type,
                        observed_type=record.semantic_type,
                        message=(
                            f"Parameter '{parameter.name}' expects semantic type "
                            f"{parameter.semantic_type.name}, but value '{record.name}' "
                            f"has type {record.semantic_type.name}."
                        ),
                    )
                )
        if semantic_feedback:
            return PolicyDecision(
                DecisionKind.REJECT,
                bindings=tuple(resolved.items()),
                feedback=tuple(semantic_feedback),
            )
        return PolicyDecision(
            DecisionKind.ACCEPT,
            call=call,
            bindings=tuple(resolved.items()),
        )


def resolve_bindings(
    tool: ToolSpec,
    call: ToolCall,
    ledger: RuntimeLedger,
    bindings: Mapping[str, str] | None,
) -> tuple[dict[str, str], tuple[PolicyFeedback, ...]]:
    """Resolve argument provenance, refusing raw-value ambiguity."""

    supplied = bindings or {}
    unknown_parameters = sorted(set(supplied) - {p.name for p in tool.parameters})
    feedback: list[PolicyFeedback] = []
    for name in unknown_parameters:
        feedback.append(
            PolicyFeedback(
                code="unknown_binding",
                parameter=name,
                message=f"Binding was supplied for unknown parameter '{name}'.",
            )
        )

    resolved: dict[str, str] = {}
    for parameter in tool.parameters:
        value = call.arguments[parameter.name]
        record_name = supplied.get(parameter.name)
        if record_name is not None:
            record = ledger.maybe_get(record_name)
            if record is None:
                feedback.append(
                    PolicyFeedback(
                        code="unknown_value_record",
                        parameter=parameter.name,
                        message=(
                            f"Binding for '{parameter.name}' references unknown value "
                            f"record '{record_name}'."
                        ),
                    )
                )
                continue
            if not _same_scalar(record.value, value):
                feedback.append(
                    PolicyFeedback(
                        code="binding_value_mismatch",
                        parameter=parameter.name,
                        observed_type=record.semantic_type,
                        candidates=(record.name,),
                        message=(
                            f"Binding '{record.name}' does not contain the value supplied "
                            f"for parameter '{parameter.name}'."
                        ),
                    )
                )
                continue
            resolved[parameter.name] = record.name
            continue

        matches = ledger.find_by_value(value)
        if not matches:
            feedback.append(
                PolicyFeedback(
                    code="untracked_value",
                    parameter=parameter.name,
                    message=(
                        f"No observed value record contains the argument for "
                        f"parameter '{parameter.name}'."
                    ),
                )
            )
        elif len(matches) > 1:
            names = tuple(record.name for record in matches)
            feedback.append(
                PolicyFeedback(
                    code="ambiguous_value_provenance",
                    parameter=parameter.name,
                    candidates=names,
                    message=(
                        f"Argument for '{parameter.name}' matches multiple value "
                        f"records ({', '.join(names)}); explicit provenance is required."
                    ),
                )
            )
        else:
            resolved[parameter.name] = matches[0].name

    return resolved, tuple(feedback)


def _primitive_feedback(
    tool: ToolSpec, call: ToolCall
) -> tuple[PolicyFeedback, ...]:
    if call.tool_name != tool.name:
        return (
            PolicyFeedback(
                code="wrong_tool",
                message=(
                    f"Call targets tool '{call.tool_name}', but policy was asked to "
                    f"validate '{tool.name}'."
                ),
            ),
        )

    expected_names = {parameter.name for parameter in tool.parameters}
    supplied_names = set(call.arguments)
    feedback: list[PolicyFeedback] = []
    for name in sorted(expected_names - supplied_names):
        feedback.append(
            PolicyFeedback(
                code="missing_argument",
                parameter=name,
                message=f"Required argument '{name}' is missing.",
            )
        )
    for name in sorted(supplied_names - expected_names):
        feedback.append(
            PolicyFeedback(
                code="unexpected_argument",
                parameter=name,
                message=f"Unexpected argument '{name}' was supplied.",
            )
        )
    for parameter in tool.parameters:
        if parameter.name not in call.arguments:
            continue
        value = call.arguments[parameter.name]
        if not _matches_primitive(value, parameter):
            feedback.append(
                PolicyFeedback(
                    code="primitive_type_mismatch",
                    parameter=parameter.name,
                    expected_type=parameter.semantic_type,
                    message=(
                        f"Argument '{parameter.name}' must be a JSON "
                        f"{parameter.semantic_type.primitive.value}."
                    ),
                )
            )
    return tuple(feedback)


def _matches_primitive(value: object, parameter: ParameterSpec) -> bool:
    primitive = parameter.semantic_type.primitive
    if primitive is PrimitiveType.STRING:
        return isinstance(value, str)
    if primitive is PrimitiveType.BOOLEAN:
        return isinstance(value, bool)
    if primitive is PrimitiveType.INTEGER:
        return isinstance(value, int) and not isinstance(value, bool)
    if primitive is PrimitiveType.NUMBER:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    return False


def _same_scalar(left: object, right: object) -> bool:
    return type(left) is type(right) and left == right
