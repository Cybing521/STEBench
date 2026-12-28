"""Serializable run records and evidence-safe benchmark aggregation."""

from __future__ import annotations

import json
import ipaddress
import math
import re
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from statistics import fmean
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

from .types import SchemaCondition, TaskFamily


class EvidenceKind(StrEnum):
    """Whether a run is scientific model evidence or an infrastructure check."""

    MODEL_EVALUATION = "model_evaluation"
    INFRASTRUCTURE_VALIDATION = "infrastructure_validation"


class RunnerKind(StrEnum):
    """The actor that produced a task trajectory."""

    MODEL = "model"
    ORACLE = "oracle"
    FAULT_INJECTION = "fault_injection"


@dataclass(frozen=True, slots=True)
class CallRecord:
    """One chronological tool-call attempt in a task trajectory.

    ``depth`` is the DAG depth of the attempted call. It defaults to the
    chronological ``step_index`` for simple linear trajectories.
    ``propagated_from_step`` identifies the original erroneous call whose value
    reached this later call; it is used to count downstream propagation events.
    """

    step_index: int
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: Any = None
    depth: int | None = None
    primitive_valid: bool = False
    malformed: bool = False
    executed: bool = False
    execution_success: bool = False
    semantic_error: bool = False
    silent_error: bool = False
    rejected: bool = False
    oracle_valid: bool | None = None
    recovery_attempted: bool = False
    recovery_success: bool = False
    propagated_from_step: int | None = None
    latency_ms: float | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.step_index < 1:
            raise ValueError("step_index must be at least 1")
        if not self.tool_name:
            raise ValueError("tool_name must not be empty")
        if self.depth is not None and self.depth < 1:
            raise ValueError("depth must be at least 1 when provided")
        if self.execution_success and not self.executed:
            raise ValueError("execution_success requires executed=True")
        if self.executed and not self.primitive_valid:
            raise ValueError("executed=True requires primitive_valid=True")
        if self.malformed and self.primitive_valid:
            raise ValueError("a malformed call cannot be primitive-valid")
        if self.semantic_error and not self.primitive_valid:
            raise ValueError("semantic_error requires primitive_valid=True")
        if self.rejected and self.executed:
            raise ValueError("a rejected call cannot also be executed")
        if self.silent_error and not (
            self.semantic_error
            and self.executed
            and self.execution_success
            and not self.rejected
        ):
            raise ValueError(
                "silent_error requires an executed, successful, unrejected semantic_error"
            )
        if self.semantic_error and self.oracle_valid is True:
            raise ValueError("a semantic_error cannot be oracle_valid")
        if self.oracle_valid is True and not self.primitive_valid:
            raise ValueError("oracle_valid=True requires primitive_valid=True")
        if self.recovery_success and not self.recovery_attempted:
            raise ValueError("recovery_success requires recovery_attempted=True")
        if self.propagated_from_step is not None and not (
            1 <= self.propagated_from_step < self.step_index
        ):
            raise ValueError("propagated_from_step must identify an earlier step")
        _validate_optional_nonnegative_number(self.latency_ms, "latency_ms")
        _validate_json_object(self.arguments, "arguments")
        _validate_json_value(self.raw_arguments, "raw_arguments")

    @property
    def effective_depth(self) -> int:
        return self.depth if self.depth is not None else self.step_index

    @property
    def false_rejection(self) -> bool:
        return self.rejected and self.oracle_valid is True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CallRecord":
        return cls(**dict(data))


@dataclass(frozen=True, slots=True)
class RunRecord:
    """The complete, JSONL-serializable result of one benchmark task."""

    run_id: str
    task_id: str
    pair_id: str
    condition: SchemaCondition
    family: TaskFamily
    runner_kind: RunnerKind
    evidence_kind: EvidenceKind
    success: bool
    model_id: str | None = None
    method: str = ""
    depth: int = 0
    distractor_count: int = 0
    seed: int = 0
    calls: tuple[CallRecord, ...] = ()
    elapsed_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "condition", SchemaCondition(self.condition))
        object.__setattr__(self, "family", TaskFamily(self.family))
        object.__setattr__(self, "runner_kind", RunnerKind(self.runner_kind))
        object.__setattr__(self, "evidence_kind", EvidenceKind(self.evidence_kind))
        object.__setattr__(self, "calls", tuple(self.calls))

        for name, value in (
            ("run_id", self.run_id),
            ("task_id", self.task_id),
            ("pair_id", self.pair_id),
        ):
            if not value:
                raise ValueError(f"{name} must not be empty")
        if self.runner_kind in {RunnerKind.ORACLE, RunnerKind.FAULT_INJECTION} and (
            self.evidence_kind is not EvidenceKind.INFRASTRUCTURE_VALIDATION
        ):
            raise ValueError(
                "oracle and fault_injection runs must use "
                "evidence_kind=infrastructure_validation"
            )
        if (
            self.evidence_kind is EvidenceKind.MODEL_EVALUATION
            and self.runner_kind is not RunnerKind.MODEL
        ):
            raise ValueError("model_evaluation evidence must use runner_kind=model")
        if self.evidence_kind is EvidenceKind.MODEL_EVALUATION and not self.model_id:
            raise ValueError("model_evaluation evidence requires a nonempty model_id")
        if self.depth < 0:
            raise ValueError("depth must be nonnegative")
        if self.distractor_count < 0:
            raise ValueError("distractor_count must be nonnegative")
        indices = [call.step_index for call in self.calls]
        if indices != sorted(indices) or len(indices) != len(set(indices)):
            raise ValueError("calls must have unique, increasing step_index values")
        _validate_optional_nonnegative_number(self.elapsed_ms, "elapsed_ms")
        _validate_optional_nonnegative_integer(self.prompt_tokens, "prompt_tokens")
        _validate_optional_nonnegative_integer(
            self.completion_tokens, "completion_tokens"
        )
        _validate_json_object(self.metadata, "metadata")

    @property
    def first_error_depth(self) -> int | None:
        erroneous_calls = [call for call in self.calls if call.semantic_error]
        if not erroneous_calls:
            return None
        first = min(erroneous_calls, key=lambda call: call.step_index)
        return first.effective_depth

    @property
    def propagation_length(self) -> int:
        erroneous_calls = [call for call in self.calls if call.semantic_error]
        if not erroneous_calls:
            return 0
        first_step = min(call.step_index for call in erroneous_calls)
        return sum(
            call.propagated_from_step == first_step
            for call in self.calls
            if call.step_index > first_step
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "pair_id": self.pair_id,
            "condition": self.condition.value,
            "family": self.family.value,
            "runner_kind": self.runner_kind.value,
            "evidence_kind": self.evidence_kind.value,
            "success": self.success,
            "model_id": self.model_id,
            "method": self.method,
            "depth": self.depth,
            "distractor_count": self.distractor_count,
            "seed": self.seed,
            "calls": [call.to_dict() for call in self.calls],
            "elapsed_ms": self.elapsed_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "error": self.error,
            "metadata": self.metadata,
        }

    def to_json_line(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunRecord":
        payload = dict(data)
        payload["condition"] = SchemaCondition(payload["condition"])
        payload["family"] = TaskFamily(payload["family"])
        payload["runner_kind"] = RunnerKind(payload["runner_kind"])
        payload["evidence_kind"] = EvidenceKind(payload["evidence_kind"])
        payload["calls"] = tuple(
            CallRecord.from_dict(item) for item in payload.get("calls", ())
        )
        return cls(**payload)

    @classmethod
    def from_json_line(cls, line: str) -> "RunRecord":
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid RunRecord JSON: {error.msg}") from error
        if not isinstance(payload, dict):
            raise ValueError("RunRecord JSON must be an object")
        return cls.from_dict(payload)


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Aggregate outcomes with explicit numerators and denominators."""

    evidence_kind: EvidenceKind
    input_run_count: int
    excluded_run_count: int
    run_count: int
    call_count: int
    primitive_valid_call_count: int
    primitive_valid_call_rate: float | None
    malformed_call_count: int
    malformed_call_rate: float | None
    end_to_end_success_count: int
    end_to_end_success_rate: float | None
    run_semantic_error_count: int
    run_semantic_error_rate: float | None
    call_semantic_error_count: int
    call_semantic_error_rate: float | None
    run_silent_error_count: int
    run_silent_error_rate: float | None
    call_silent_error_count: int
    call_silent_error_rate: float | None
    first_error_depth_count: int
    mean_first_error_depth: float | None
    propagation_length_count: int
    mean_propagation_length: float | None
    recovery_attempt_count: int
    recovery_success_count: int
    recovery_success_rate: float | None
    rejection_count: int
    oracle_valid_call_count: int
    false_rejection_count: int
    false_rejection_rate: float | None
    mean_calls_per_run: float | None
    run_latency_count: int
    total_run_latency_ms: float
    mean_run_latency_ms: float | None
    call_latency_count: int
    total_call_latency_ms: float
    mean_call_latency_ms: float | None
    token_usage_run_count: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    mean_total_tokens_per_run: float | None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["evidence_kind"] = self.evidence_kind.value
        return result


def aggregate_metrics(
    records: Iterable[RunRecord],
    *,
    evidence_kind: EvidenceKind = EvidenceKind.MODEL_EVALUATION,
) -> AggregateMetrics:
    """Aggregate one evidence class, excluding other records transparently.

    Model evaluation is the default so deterministic oracle and fault-injection
    records cannot silently enter a scientific result table.
    """

    all_records = tuple(records)
    selected_kind = EvidenceKind(evidence_kind)
    selected = tuple(
        record for record in all_records if record.evidence_kind is selected_kind
    )
    if selected_kind is EvidenceKind.MODEL_EVALUATION:
        for record in selected:
            validate_scientific_record(record)
    calls = tuple(call for record in selected for call in record.calls)
    primitive_valid_calls = tuple(call for call in calls if call.primitive_valid)
    malformed_calls = tuple(call for call in calls if call.malformed)

    successful_runs = sum(record.success for record in selected)
    semantic_calls = sum(call.semantic_error for call in primitive_valid_calls)
    silent_calls = sum(call.silent_error for call in primitive_valid_calls)
    semantic_runs = sum(any(call.semantic_error for call in record.calls) for record in selected)
    silent_runs = sum(any(call.silent_error for call in record.calls) for record in selected)

    first_depths = tuple(
        depth
        for record in selected
        if (depth := record.first_error_depth) is not None
    )
    propagation_lengths = tuple(
        record.propagation_length
        for record in selected
        if record.first_error_depth is not None
    )
    recovery_calls = tuple(call for call in calls if call.recovery_attempted)
    recovery_successes = sum(call.recovery_success for call in recovery_calls)
    oracle_valid_calls = tuple(call for call in calls if call.oracle_valid is True)
    false_rejections = sum(call.false_rejection for call in oracle_valid_calls)
    rejected_calls = sum(call.rejected for call in calls)

    run_latencies = tuple(
        record.elapsed_ms for record in selected if record.elapsed_ms is not None
    )
    call_latencies = tuple(
        call.latency_ms for call in calls if call.latency_ms is not None
    )
    complete_token_records = tuple(
        record
        for record in selected
        if record.prompt_tokens is not None and record.completion_tokens is not None
    )
    total_prompt_tokens = sum(
        record.prompt_tokens or 0 for record in complete_token_records
    )
    total_completion_tokens = sum(
        record.completion_tokens or 0 for record in complete_token_records
    )
    total_tokens = total_prompt_tokens + total_completion_tokens

    return AggregateMetrics(
        evidence_kind=selected_kind,
        input_run_count=len(all_records),
        excluded_run_count=len(all_records) - len(selected),
        run_count=len(selected),
        call_count=len(calls),
        primitive_valid_call_count=len(primitive_valid_calls),
        primitive_valid_call_rate=_rate(len(primitive_valid_calls), len(calls)),
        malformed_call_count=len(malformed_calls),
        malformed_call_rate=_rate(len(malformed_calls), len(calls)),
        end_to_end_success_count=successful_runs,
        end_to_end_success_rate=_rate(successful_runs, len(selected)),
        run_semantic_error_count=semantic_runs,
        run_semantic_error_rate=_rate(semantic_runs, len(selected)),
        call_semantic_error_count=semantic_calls,
        call_semantic_error_rate=_rate(semantic_calls, len(primitive_valid_calls)),
        run_silent_error_count=silent_runs,
        run_silent_error_rate=_rate(silent_runs, len(selected)),
        call_silent_error_count=silent_calls,
        call_silent_error_rate=_rate(silent_calls, len(primitive_valid_calls)),
        first_error_depth_count=len(first_depths),
        mean_first_error_depth=_mean(first_depths),
        propagation_length_count=len(propagation_lengths),
        mean_propagation_length=_mean(propagation_lengths),
        recovery_attempt_count=len(recovery_calls),
        recovery_success_count=recovery_successes,
        recovery_success_rate=_rate(recovery_successes, len(recovery_calls)),
        rejection_count=rejected_calls,
        oracle_valid_call_count=len(oracle_valid_calls),
        false_rejection_count=false_rejections,
        false_rejection_rate=_rate(false_rejections, len(oracle_valid_calls)),
        mean_calls_per_run=_rate(len(calls), len(selected)),
        run_latency_count=len(run_latencies),
        total_run_latency_ms=sum(run_latencies),
        mean_run_latency_ms=_mean(run_latencies),
        call_latency_count=len(call_latencies),
        total_call_latency_ms=sum(call_latencies),
        mean_call_latency_ms=_mean(call_latencies),
        token_usage_run_count=len(complete_token_records),
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        total_tokens=total_tokens,
        mean_total_tokens_per_run=_rate(total_tokens, len(complete_token_records)),
    )


def validate_scientific_record(
    record: RunRecord,
    *,
    reserved_seed_bounds: tuple[int, int] | None = None,
) -> None:
    """Fail closed when a model record lacks preregistered provenance evidence."""

    if record.evidence_kind is not EvidenceKind.MODEL_EVALUATION:
        raise ValueError("scientific evidence validation requires model_evaluation")
    if (
        record.runner_kind is not RunnerKind.MODEL
        or not isinstance(record.model_id, str)
        or not record.model_id.strip()
    ):
        raise ValueError("scientific evidence requires a declared model runner")
    if reserved_seed_bounds is not None:
        first, last = reserved_seed_bounds
        if first <= record.seed <= last:
            raise ValueError(
                f"model_evaluation seed {record.seed} is reserved for infrastructure"
            )

    required_text = (
        "source_revision",
        "model_revision",
        "model_family",
        "runtime_policy_version",
        "endpoint_url",
        "prompt_variant",
    )
    for key in required_text:
        value = record.metadata.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"model_evaluation metadata requires nonempty {key}")

    endpoint = urlsplit(record.metadata["endpoint_url"])
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
        raise ValueError("model_evaluation endpoint_url must be an http(s) URL")
    hostname = endpoint.hostname.lower()
    try:
        loopback = hostname == "localhost" or ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        loopback = hostname == "localhost"
    if not loopback:
        raise ValueError("model_evaluation endpoint_url must use a loopback host")

    for key in (
        "source_revision",
        "model_registry_hash",
        "model_config_hash",
        "inference_config_hash",
        "chat_template_hash",
        "quantization_hash",
        "serving_config_hash",
        "benchmark_config_hash",
        "dataset_hash",
        "task_hash",
        "pair_task_hash",
        "prompt_hash",
    ):
        value = record.metadata.get(key)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"model_evaluation metadata {key} must be SHA-256 hex")

    parameter_count = record.metadata.get("parameter_count_b")
    if (
        isinstance(parameter_count, bool)
        or not isinstance(parameter_count, (int, float))
        or not math.isfinite(parameter_count)
        or parameter_count <= 0
    ):
        raise ValueError("model_evaluation metadata requires positive parameter_count_b")

    request_hashes = record.metadata.get("request_hashes")
    if not isinstance(request_hashes, list) or not request_hashes:
        raise ValueError("model_evaluation metadata requires request_hashes")
    if any(
        not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
        for value in request_hashes
    ):
        raise ValueError("every request_hash must be SHA-256 hex")

    transcript = record.metadata.get("transcript")
    if not isinstance(transcript, list) or not transcript:
        raise ValueError("model_evaluation metadata requires a raw transcript")
    for index, turn in enumerate(transcript, start=1):
        if not isinstance(turn, dict):
            raise ValueError(f"transcript turn {index} must be an object")
        if not isinstance(turn.get("raw_message"), dict):
            raise ValueError(f"transcript turn {index} lacks raw_message")
        if not isinstance(turn.get("raw_response"), dict):
            raise ValueError(f"transcript turn {index} lacks raw_response")
        if not isinstance(turn.get("parsed_tool_calls"), list):
            raise ValueError(f"transcript turn {index} lacks parsed_tool_calls")
        raw_calls = turn["raw_message"].get("tool_calls", [])
        if not raw_calls and isinstance(turn["raw_message"].get("function_call"), dict):
            raw_calls = [turn["raw_message"]["function_call"]]
        if not isinstance(raw_calls, list):
            raise ValueError(f"transcript turn {index} raw tool_calls must be a list")
        if len(raw_calls) != len(turn["parsed_tool_calls"]):
            raise ValueError(
                f"transcript turn {index} raw and parsed tool-call counts differ"
            )
        for call_index, call in enumerate(turn["parsed_tool_calls"], start=1):
            if not isinstance(call, dict):
                raise ValueError(
                    f"transcript turn {index} parsed call {call_index} must be an object"
                )
            if "raw_arguments" not in call:
                raise ValueError(
                    f"transcript turn {index} parsed call {call_index} lacks raw_arguments"
                )
            required_call_fields = (
                "call_id",
                "name",
                "arguments",
                "parse_error",
            )
            if any(field not in call for field in required_call_fields):
                raise ValueError(
                    f"transcript turn {index} parsed call {call_index} is incomplete"
                )
            if not isinstance(call["name"], str):
                raise ValueError(
                    f"transcript turn {index} parsed call {call_index} name must be text"
                )
            if call["arguments"] is not None and not isinstance(call["arguments"], dict):
                raise ValueError(
                    f"transcript turn {index} parsed call {call_index} arguments must be an object or null"
                )

    if len(request_hashes) != len(transcript):
        raise ValueError("request_hashes and transcript turns must have equal length")
    response_count = record.metadata.get("model_response_count")
    if (
        isinstance(response_count, bool)
        or not isinstance(response_count, int)
        or response_count != len(transcript)
    ):
        raise ValueError("model_response_count must equal transcript length")
    if record.metadata.get("transcript_schema_version") != 1:
        raise ValueError("transcript_schema_version must be 1")


def _rate(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _mean(values: tuple[int | float, ...]) -> float | None:
    return fmean(values) if values else None


def _validate_optional_nonnegative_number(value: float | None, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number or None")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _validate_optional_nonnegative_integer(value: int | None, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer or None")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


def _validate_json_object(value: Mapping[str, Any], name: str) -> None:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dict")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain only finite JSON values") from error


def _validate_json_value(value: Any, name: str) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain only finite JSON values") from error
