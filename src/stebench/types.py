"""Shared immutable data structures for benchmark generation and execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

JsonScalar = str | int | float | bool | None


class PrimitiveType(StrEnum):
    STRING = "string"
    NUMBER = "number"
    INTEGER = "integer"
    BOOLEAN = "boolean"


class SchemaCondition(StrEnum):
    ERASED = "erased"
    TYPED = "typed"
    SHUFFLED = "shuffled"


class TaskFamily(StrEnum):
    NOMINAL_ID = "nominal_id"
    UNIT = "unit"


@dataclass(frozen=True, slots=True)
class SemanticType:
    """A nominal domain type, optionally carrying a physical dimension and unit."""

    name: str
    primitive: PrimitiveType
    dimension: str | None = None
    unit: str | None = None

    def accepts(self, other: "SemanticType") -> bool:
        return self == other

    def is_convertible_from(self, other: "SemanticType") -> bool:
        return (
            self.dimension is not None
            and self.dimension == other.dimension
            and self.primitive == other.primitive
        )


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    name: str
    semantic_type: SemanticType
    description: str = ""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: tuple[ParameterSpec, ...]
    output_name: str
    output_type: SemanticType
    operation: str
    operation_args: dict[str, JsonScalar] = field(default_factory=dict)

    def public_schema(
        self,
        condition: SchemaCondition,
        shuffled_labels: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        properties: dict[str, Any] = {}
        required: list[str] = []
        # The shuffled control corrupts producer provenance labels while keeping
        # consumer contracts correct. Applying one global permutation to both
        # sides would preserve every equality edge and be mere alpha-renaming.
        parameter_condition = (
            SchemaCondition.TYPED
            if condition is SchemaCondition.SHUFFLED
            else condition
        )
        for parameter in self.parameters:
            item: dict[str, Any] = {
                "type": parameter.semantic_type.primitive.value,
                "description": parameter.description,
            }
            item.update(
                public_semantic_annotations(
                    parameter.semantic_type, parameter_condition, None
                )
            )
            properties[parameter.name] = item
            required.append(parameter.name)

        output: dict[str, Any] = {
            "type": self.output_type.primitive.value,
        }
        output.update(
            public_semantic_annotations(
                self.output_type, condition, shuffled_labels
            )
        )
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            "outputSchema": {
                "type": "object",
                "properties": {self.output_name: output},
                "required": [self.output_name],
                "additionalProperties": False,
            },
        }


def public_semantic_annotations(
    semantic_type: SemanticType,
    condition: SchemaCondition,
    shuffled_labels: dict[str, str] | None,
) -> dict[str, str]:
    """Return the condition-visible annotations for one semantic type.

    Tool schemas, initial ledger values, and output contracts must all use this
    one serializer.  Otherwise a shuffled control can accidentally retain the
    gold unit or nominal label through a secondary interface channel.
    """

    if condition is SchemaCondition.ERASED:
        return {}
    label = semantic_type.name
    if condition is SchemaCondition.SHUFFLED:
        if shuffled_labels is None or label not in shuffled_labels:
            raise ValueError(f"missing shuffled label for semantic type {label}")
        label = shuffled_labels[label]
    annotations = {"x-semantic-type": label}
    if semantic_type.dimension is not None:
        annotations["x-dimension"] = semantic_type.dimension
    if semantic_type.unit is not None:
        unit = semantic_type.unit
        if condition is SchemaCondition.SHUFFLED:
            # Unit-family labels use the form Dimension[unit]. Deriving x-unit
            # from the shuffled label prevents the control schema from leaking
            # the correct unit through a second annotation channel.
            unit = _unit_from_label(label)
        annotations["x-unit"] = unit
    return annotations


def _unit_from_label(label: str) -> str:
    if "[" in label and label.endswith("]"):
        return label.rsplit("[", 1)[1][:-1]
    return label


@dataclass(frozen=True, slots=True)
class ValueRecord:
    name: str
    value: JsonScalar
    semantic_type: SemanticType
    source: str


@dataclass(frozen=True, slots=True)
class ToolCall:
    tool_name: str
    arguments: dict[str, JsonScalar]


@dataclass(frozen=True, slots=True)
class TaskInstance:
    pair_id: str
    task_id: str
    family: TaskFamily
    condition: SchemaCondition
    depth: int
    distractor_count: int
    seed: int
    prompt: str
    tools: tuple[ToolSpec, ...]
    initial_values: tuple[ValueRecord, ...]
    reference_calls: tuple[ToolCall, ...]
    target_name: str
    target_type: SemanticType
    target_value: JsonScalar
    shuffled_labels: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def public_tool_schemas(self) -> list[dict[str, Any]]:
        labels = self.shuffled_labels if self.condition is SchemaCondition.SHUFFLED else None
        return [tool.public_schema(self.condition, labels) for tool in self.tools]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
