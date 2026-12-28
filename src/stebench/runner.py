"""Evidence-safe benchmark runners, JSONL I/O, summaries, and pilot gate."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable, Mapping, Protocol, Sequence

from .dataset import (
    benchmark_config_hash,
    canonical_sha256,
    dataset_payload_hash,
    generate_split,
    infrastructure_seed_bounds,
    pair_payload_hash,
    task_payload_hash,
)
from .environment import ExecutionEnvironment, ExecutionResult
from .metrics import (
    CallRecord,
    EvidenceKind,
    RunRecord,
    RunnerKind,
    aggregate_metrics,
    validate_scientific_record,
)
from .model_client import (
    ChatCompletion,
    ModelClientError,
    ParsedToolCall,
    build_chat_completion_payload,
)
from .model_registry import (
    LockedModel,
    LockedModelRegistry,
    normalize_endpoint_url,
)
from .policies import DecisionKind, PrimitivePolicy, RejectOnlyGuard
from .prompts import PromptVariant, initial_messages, tool_result_message
from .typed_ledger import RuntimeLedger, TypedLedger
from .types import (
    SchemaCondition,
    TaskFamily,
    TaskInstance,
    ToolCall,
    ToolSpec,
    ValueRecord,
)


class RuntimePolicy(StrEnum):
    PRIMITIVE = "primitive"
    REJECT_ONLY = "reject_only"
    TYPED_LEDGER = "typed_ledger"
    TYPED_LEDGER_NO_CONV = "typed_ledger_no_conv"
    TYPED_LEDGER_NO_REPAIR = "typed_ledger_no_repair"


RUNTIME_POLICY_VERSION = "v1"


class GateStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    INSUFFICIENT = "INSUFFICIENT"


class CompletionClient(Protocol):
    model: str
    endpoint: str

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] = (),
        temperature: float = 0.0,
        max_tokens: int | None = None,
        seed: int | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
    ) -> ChatCompletion: ...


@dataclass(frozen=True, slots=True)
class PilotGateResult:
    status: GateStatus
    criteria: dict[str, Any]
    model_effects: dict[str, Any]
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        payload["diagnostics"] = list(self.diagnostics)
        return payload


class ModelRunner:
    """Run one real local model trajectory through the executable environment."""

    def __init__(
        self,
        client: CompletionClient,
        *,
        policy: RuntimePolicy | str,
        benchmark_config: Mapping[str, Any],
        locked_model: LockedModel,
        model_registry_hash: str,
        dataset_hash: str,
        prompt_variant: PromptVariant = PromptVariant.BASE,
    ) -> None:
        self.client = client
        self.policy = RuntimePolicy(policy)
        self.config = benchmark_config
        self.prompt_variant = PromptVariant(prompt_variant)
        self.locked_model = locked_model
        _require_sha256(model_registry_hash, "model_registry_hash")
        _require_sha256(dataset_hash, "dataset_hash")
        _require_sha256(locked_model.config_hash, "locked model config_hash")
        self.model_registry_hash = model_registry_hash
        self.dataset_hash = dataset_hash
        self.max_tool_turns = int(benchmark_config["max_tool_turns"])
        self.temperature = float(benchmark_config["decoding"]["temperature"])
        trajectories = int(benchmark_config["decoding"]["trajectories_per_task"])
        if self.max_tool_turns < 1:
            raise ValueError("max_tool_turns must be positive")
        if trajectories != 1:
            raise ValueError("model_evaluation requires one trajectory per task")
        if not getattr(client, "model", None):
            raise ValueError("model client must declare a nonempty model identifier")
        if not getattr(client, "endpoint", None):
            raise ValueError("model client must expose its local endpoint URL")
        if client.model != locked_model.model_id:
            raise ValueError("model client identifier disagrees with locked model config")
        if normalize_endpoint_url(client.endpoint) != normalize_endpoint_url(
            locked_model.endpoint_url
        ):
            raise ValueError("model client endpoint disagrees with locked model config")
        self.benchmark_config_hash = benchmark_config_hash(benchmark_config)
        self.inference_config_hash = _stable_hash(
            {
                "model_registry_hash": model_registry_hash,
                "model_config_hash": locked_model.config_hash,
                "temperature": self.temperature,
                "max_tool_turns": self.max_tool_turns,
                "trajectories_per_task": trajectories,
                "prompt_variant": self.prompt_variant.value,
            }
        )

    def run(self, task: TaskInstance) -> RunRecord:
        """Execute a task; an unreachable model raises without fabricating a run."""

        _require_model_evaluation_seed(task, self.config)
        messages = initial_messages(task)
        prompt_hash = hashlib.sha256(
            json.dumps(
                messages,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        environment = ExecutionEnvironment(task)
        ledger = RuntimeLedger(task.initial_values)
        self._set_active_tools(task.tools)
        tools_by_name = {tool.name: tool for tool in task.tools}
        public_tools = task.public_tool_schemas()
        transcript: list[dict[str, Any]] = []
        request_hashes: list[str] = []
        calls: list[CallRecord] = []
        tainted_outputs: dict[str, int] = {}
        prompt_usage: list[int | None] = []
        completion_usage: list[int | None] = []
        error: str | None = None
        started = time.perf_counter()

        for _ in range(self.max_tool_turns):
            request_hashes.append(
                _stable_hash(
                    build_chat_completion_payload(
                        self.client.model,
                        messages,
                        tools=public_tools,
                        temperature=self.temperature,
                        seed=task.seed,
                        tool_choice="auto",
                    )
                )
            )
            try:
                completion = self.client.complete(
                    messages,
                    tools=public_tools,
                    temperature=self.temperature,
                    seed=task.seed,
                    tool_choice="auto",
                )
            except ModelClientError as client_error:
                if not transcript:
                    raise
                request_hashes.pop()
                error = f"model endpoint failed after a partial trajectory: {client_error}"
                break

            raw_message = dict(completion.raw_message)
            messages.append(raw_message)
            transcript.append(_transcript_entry(completion))
            prompt_usage.append(completion.prompt_tokens)
            completion_usage.append(completion.completion_tokens)

            if not completion.tool_calls:
                if not _target_matched(environment, task):
                    error = "model stopped before producing the requested target"
                break
            if len(completion.tool_calls) != 1:
                for parsed in completion.tool_calls:
                    call_id = parsed.call_id or f"multiple_{len(calls) + 1}"
                    validation = None
                    if parsed.valid and parsed.arguments is not None:
                        tool = tools_by_name.get(parsed.name)
                        if tool is not None:
                            validation = environment.validate_call(
                                ToolCall(parsed.name, parsed.arguments)
                            )
                    calls.append(
                        CallRecord(
                            step_index=len(calls) + 1,
                            tool_name=parsed.name or "<missing-tool-name>",
                            arguments=parsed.arguments or {},
                            raw_arguments=parsed.raw_arguments,
                            primitive_valid=(
                                validation.primitive_valid
                                if validation is not None
                                else False
                            ),
                            malformed=not parsed.valid,
                            semantic_error=(
                                validation is not None
                                and validation.primitive_valid
                                and not validation.semantic_valid
                            ),
                            rejected=True,
                            oracle_valid=(
                                validation.semantic_valid
                                if validation is not None
                                and validation.primitive_valid
                                else None
                            ),
                            latency_ms=completion.latency_ms,
                            error="multiple tool calls in one assistant turn",
                        )
                    )
                    messages.append(
                        _error_tool_message(
                            call_id,
                            parsed.name,
                            "multiple_tool_calls",
                            "Call exactly one tool per assistant turn.",
                        )
                    )
                continue

            parsed = completion.tool_calls[0]
            call_id = parsed.call_id or f"call_{len(calls) + 1}"
            if not parsed.valid:
                calls.append(
                    CallRecord(
                        step_index=len(calls) + 1,
                        tool_name=parsed.name or "<missing-tool-name>",
                        arguments={},
                        raw_arguments=parsed.raw_arguments,
                        malformed=True,
                        rejected=True,
                        latency_ms=completion.latency_ms,
                        error=parsed.parse_error or "malformed tool arguments",
                    )
                )
                messages.append(
                    _error_tool_message(
                        call_id,
                        parsed.name,
                        "malformed_arguments",
                        parsed.parse_error or "Tool arguments must be a JSON object.",
                    )
                )
                continue

            assert parsed.arguments is not None
            call = ToolCall(parsed.name, parsed.arguments)
            tool = tools_by_name.get(call.tool_name)
            if tool is None:
                calls.append(
                    CallRecord(
                        step_index=len(calls) + 1,
                        tool_name=call.tool_name,
                        arguments=dict(call.arguments),
                        raw_arguments=parsed.raw_arguments,
                        rejected=True,
                        latency_ms=completion.latency_ms,
                        error=f"unknown tool: {call.tool_name}",
                    )
                )
                messages.append(
                    _error_tool_message(
                        call_id,
                        call.tool_name,
                        "unknown_tool",
                        f"Unknown tool: {call.tool_name}",
                    )
                )
                continue

            decision = self._evaluate(tool, call, ledger)
            if decision.kind is DecisionKind.REJECT:
                validation = environment.validate_call(call)
                feedback = [
                    _feedback_to_dict(
                        item,
                        expose_semantic=self.policy not in (
                            RuntimePolicy.PRIMITIVE,
                        ),
                    )
                    for item in decision.feedback
                ]
                calls.append(
                    CallRecord(
                        step_index=len(calls) + 1,
                        tool_name=call.tool_name,
                        arguments=dict(call.arguments),
                        raw_arguments=parsed.raw_arguments,
                        depth=_tool_depth(task, call.tool_name),
                        primitive_valid=validation.primitive_valid,
                        semantic_error=(
                            validation.primitive_valid and not validation.semantic_valid
                        ),
                        rejected=True,
                        oracle_valid=(
                            validation.semantic_valid
                            if validation.primitive_valid
                            else None
                        ),
                        latency_ms=completion.latency_ms,
                        error="; ".join(item["message"] for item in feedback),
                    )
                )
                messages.append(
                    _error_tool_message(
                        call_id,
                        call.tool_name,
                        "policy_rejection",
                        "Tool call rejected by the runtime policy.",
                        feedback=feedback,
                    )
                )
                continue

            if decision.kind is DecisionKind.RECOVER:
                output, recovery_records = self._execute_recovery(
                    task,
                    call,
                    parsed,
                    decision,
                    environment,
                    ledger,
                    calls,
                    tainted_outputs,
                    completion.latency_ms,
                )
                calls.extend(recovery_records)
                if output is None:
                    messages.append(
                        _error_tool_message(
                            call_id,
                            call.tool_name,
                            "recovery_failed",
                            "TypedLedger could not execute its recovery plan.",
                            feedback=[
                                _feedback_to_dict(item) for item in decision.feedback
                            ],
                        )
                    )
                else:
                    messages.append(
                        _success_tool_message(
                            call_id,
                            call.tool_name,
                            output,
                            environment.ledger,
                            self.prompt_variant,
                            recovery=[
                                _feedback_to_dict(item) for item in decision.feedback
                            ],
                        )
                    )
                if _target_matched(environment, task):
                    break
                continue

            result = environment.execute_call(
                call,
                enforce_semantic=self.policy is not RuntimePolicy.PRIMITIVE,
            )
            record = _execution_call_record(
                task,
                result,
                step_index=len(calls) + 1,
                raw_arguments=parsed.raw_arguments,
                latency_ms=completion.latency_ms,
                tainted_outputs=tainted_outputs,
            )
            calls.append(record)
            if result.output is not None:
                ledger.register(result.output)
                messages.append(
                    _success_tool_message(
                        call_id,
                        call.tool_name,
                        result.output,
                        environment.ledger,
                        self.prompt_variant,
                    )
                )
            else:
                messages.append(
                    _error_tool_message(
                        call_id,
                        call.tool_name,
                        "execution_failed",
                        result.error or "Tool execution failed.",
                    )
                )
            if _target_matched(environment, task):
                break
        else:
            error = f"maximum tool turns exceeded ({self.max_tool_turns})"

        elapsed_ms = (time.perf_counter() - started) * 1_000.0
        success = _target_matched(environment, task)
        if success:
            error = None
        return RunRecord(
            run_id=f"model-{uuid.uuid4().hex}",
            task_id=task.task_id,
            pair_id=task.pair_id,
            condition=task.condition,
            family=task.family,
            runner_kind=RunnerKind.MODEL,
            evidence_kind=EvidenceKind.MODEL_EVALUATION,
            success=success,
            model_id=self.client.model,
            method=self.policy.value,
            depth=task.depth,
            distractor_count=task.distractor_count,
            seed=task.seed,
            calls=tuple(calls),
            elapsed_ms=elapsed_ms,
            prompt_tokens=_complete_usage_total(prompt_usage),
            completion_tokens=_complete_usage_total(completion_usage),
            error=error,
            metadata={
                "transcript": transcript,
                "source_revision": source_bundle_hash(),
                "model_revision": self.locked_model.model_revision,
                "model_family": self.locked_model.model_family,
                "parameter_count_b": self.locked_model.parameter_count_b,
                "model_registry_hash": self.model_registry_hash,
                "model_config_hash": self.locked_model.config_hash,
                "inference_config_hash": self.inference_config_hash,
                "chat_template_hash": self.locked_model.chat_template_hash,
                "quantization_hash": _stable_hash(self.locked_model.quantization),
                "serving_config_hash": _stable_hash(self.locked_model.serving),
                "benchmark_config_hash": self.benchmark_config_hash,
                "dataset_hash": self.dataset_hash,
                "task_hash": task_payload_hash(task),
                "pair_task_hash": pair_payload_hash(task),
                "prompt_hash": prompt_hash,
                "prompt_variant": self.prompt_variant.value,
                "runtime_policy_version": RUNTIME_POLICY_VERSION,
                "endpoint_url": self.client.endpoint,
                "request_hashes": request_hashes,
                "model_response_count": len(transcript),
                "transcript_schema_version": 1,
                "final_ledger": [
                    {
                        "name": item.name,
                        "value": item.value,
                        "semantic_type": item.semantic_type.name,
                        "source": item.source,
                    }
                    for item in environment.ledger
                ],
            },
        )

    def _evaluate(
        self, tool: ToolSpec, call: ToolCall, ledger: RuntimeLedger
    ):
        if self.policy is RuntimePolicy.PRIMITIVE:
            return PrimitivePolicy().evaluate(tool, call)
        if self.policy is RuntimePolicy.REJECT_ONLY:
            return RejectOnlyGuard().evaluate(tool, call, ledger)
        if self.policy is RuntimePolicy.TYPED_LEDGER_NO_CONV:
            return TypedLedger(
                self._conversion_tools(), enable_conversion=False
            ).evaluate(tool, call, ledger)
        if self.policy is RuntimePolicy.TYPED_LEDGER_NO_REPAIR:
            return TypedLedger(
                self._conversion_tools(), enable_repair=False
            ).evaluate(tool, call, ledger)
        return TypedLedger(self._conversion_tools()).evaluate(tool, call, ledger)

    def _conversion_tools(self) -> tuple[ToolSpec, ...]:
        # Assigned per task in ``_execute_recovery``; kept for a simple policy API.
        return getattr(self, "_active_tools", ())

    def _execute_recovery(
        self,
        task: TaskInstance,
        original_call: ToolCall,
        parsed: ParsedToolCall,
        decision,
        environment: ExecutionEnvironment,
        ledger: RuntimeLedger,
        prior_calls: list[CallRecord],
        tainted_outputs: dict[str, int],
        model_latency_ms: float,
    ) -> tuple[ValueRecord | None, list[CallRecord]]:
        validation = environment.validate_call(original_call)
        plan = decision.recovery_plan
        if plan is None:
            raise RuntimeError("recover decision is missing a recovery plan")
        generated: list[CallRecord] = []
        output: ValueRecord | None = None
        plan_success = True
        plan_records: list[CallRecord] = []
        for planned in plan.steps:
            materialized = planned.materialize(ledger)
            started = time.perf_counter()
            result = environment.execute_call(materialized, enforce_semantic=True)
            latency_ms = (time.perf_counter() - started) * 1_000.0
            record = _execution_call_record(
                task,
                result,
                step_index=len(prior_calls) + 2 + len(plan_records),
                raw_arguments=materialized.arguments,
                latency_ms=latency_ms,
                tainted_outputs=tainted_outputs,
            )
            plan_records.append(replace(record, oracle_valid=None))
            if result.output is None:
                plan_success = False
                break
            runtime_record = result.output
            if planned.output_record_name is not None:
                runtime_record = ValueRecord(
                    planned.output_record_name,
                    result.output.value,
                    result.output.semantic_type,
                    result.output.source,
                )
            ledger.register(runtime_record)
            output = result.output

        generated.append(
            CallRecord(
                step_index=len(prior_calls) + 1,
                tool_name=original_call.tool_name,
                arguments=dict(original_call.arguments),
                raw_arguments=parsed.raw_arguments,
                depth=_tool_depth(task, original_call.tool_name),
                primitive_valid=validation.primitive_valid,
                semantic_error=(
                    validation.primitive_valid and not validation.semantic_valid
                ),
                rejected=True,
                oracle_valid=(
                    validation.semantic_valid if validation.primitive_valid else None
                ),
                recovery_attempted=True,
                recovery_success=plan_success,
                latency_ms=model_latency_ms,
                error=None if plan_success else "TypedLedger recovery plan failed",
            )
        )
        generated.extend(plan_records)
        return (output if plan_success else None), generated

    def _set_active_tools(self, tools: tuple[ToolSpec, ...]) -> None:
        self._active_tools = tools


class OracleReplay:
    """Deterministic reference replay, always infrastructure-only evidence."""

    def run(self, task: TaskInstance) -> RunRecord:
        environment = ExecutionEnvironment(task)
        calls: list[CallRecord] = []
        tainted: dict[str, int] = {}
        started = time.perf_counter()
        for call in task.reference_calls:
            result = environment.execute_call(call, enforce_semantic=True)
            calls.append(
                _execution_call_record(
                    task,
                    result,
                    step_index=len(calls) + 1,
                    raw_arguments=call.arguments,
                    latency_ms=0.0,
                    tainted_outputs=tainted,
                )
            )
            if not result.executed:
                break
        success = _target_matched(environment, task)
        return RunRecord(
            run_id=f"oracle-{task.task_id}",
            task_id=task.task_id,
            pair_id=task.pair_id,
            condition=task.condition,
            family=task.family,
            runner_kind=RunnerKind.ORACLE,
            evidence_kind=EvidenceKind.INFRASTRUCTURE_VALIDATION,
            success=success,
            method="oracle_replay",
            depth=task.depth,
            distractor_count=task.distractor_count,
            seed=task.seed,
            calls=tuple(calls),
            elapsed_ms=(time.perf_counter() - started) * 1_000.0,
            error=None if success else "reference trace failed",
        )


class FaultInjection:
    """Deterministic same-primitive fault probe, infrastructure-only evidence."""

    def run(self, task: TaskInstance) -> RunRecord:
        if len(task.tools) < 2:
            raise ValueError("fault injection requires a task of depth at least 2")
        environment = ExecutionEnvironment(task)
        source = task.initial_values[0]
        second_reference = task.reference_calls[1]
        tool = next(
            item for item in task.tools if item.name == second_reference.tool_name
        )
        parameter = tool.parameters[0]
        call = ToolCall(tool.name, {parameter.name: source.value})
        started = time.perf_counter()
        result = environment.execute_call(call, enforce_semantic=False)
        record = _execution_call_record(
            task,
            result,
            step_index=1,
            raw_arguments=call.arguments,
            latency_ms=0.0,
            tainted_outputs={},
        )
        detected = record.silent_error
        return RunRecord(
            run_id=f"fault-{task.task_id}",
            task_id=task.task_id,
            pair_id=task.pair_id,
            condition=task.condition,
            family=task.family,
            runner_kind=RunnerKind.FAULT_INJECTION,
            evidence_kind=EvidenceKind.INFRASTRUCTURE_VALIDATION,
            success=detected,
            method="fault_injection",
            depth=task.depth,
            distractor_count=task.distractor_count,
            seed=task.seed,
            calls=(record,),
            elapsed_ms=(time.perf_counter() - started) * 1_000.0,
            error=None if detected else "fault was not detected as a silent semantic error",
        )


def read_run_records(path: str | Path) -> tuple[RunRecord, ...]:
    records: list[RunRecord] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                records.append(RunRecord.from_json_line(line))
            except ValueError as error:
                raise ValueError(f"invalid run JSONL at line {line_number}: {error}") from error
    return tuple(records)


def summarize_records(
    records: Iterable[RunRecord],
    *,
    evidence_kind: EvidenceKind = EvidenceKind.MODEL_EVALUATION,
    benchmark_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate records without allowing reserved seeds into model evidence."""

    all_records = tuple(records)
    selected = tuple(
        record for record in all_records if record.evidence_kind is EvidenceKind(evidence_kind)
    )
    excluded_reserved = 0
    if EvidenceKind(evidence_kind) is EvidenceKind.MODEL_EVALUATION and benchmark_config:
        first, last = infrastructure_seed_bounds(benchmark_config)
        excluded_reserved = sum(first <= record.seed <= last for record in selected)
        selected = tuple(record for record in selected if not first <= record.seed <= last)

    groups: dict[tuple[str, str, str], list[RunRecord]] = defaultdict(list)
    for record in selected:
        groups[(record.model_id or "", record.method, record.condition.value)].append(record)
    return {
        "evidence_kind": EvidenceKind(evidence_kind).value,
        "input_record_count": len(all_records),
        "reserved_seed_records_excluded": excluded_reserved,
        "aggregate": aggregate_metrics(
            selected, evidence_kind=EvidenceKind(evidence_kind)
        ).to_dict(),
        "groups": [
            {
                "model_id": key[0] or None,
                "method": key[1],
                "condition": key[2],
                "metrics": aggregate_metrics(
                    group, evidence_kind=EvidenceKind(evidence_kind)
                ).to_dict(),
            }
            for key, group in sorted(groups.items())
        ],
    }


def evaluate_pilot_gate(
    records: Iterable[RunRecord],
    config: Mapping[str, Any],
    model_registry: LockedModelRegistry,
) -> PilotGateResult:
    """Evaluate preregistered thresholds from complete, real model RunRecords."""

    all_records = tuple(records)
    selected = tuple(
        record
        for record in all_records
        if record.runner_kind is RunnerKind.MODEL
        and record.evidence_kind is EvidenceKind.MODEL_EVALUATION
    )
    diagnostics: list[str] = []
    registry_by_model = {model.model_id: model for model in model_registry.models}
    if len(registry_by_model) != len(model_registry.models):
        diagnostics.append("locked model registry contains duplicate model identifiers")
    first, last = infrastructure_seed_bounds(config)
    for record in selected:
        try:
            validate_scientific_record(
                record, reserved_seed_bounds=(first, last)
            )
        except ValueError as error:
            diagnostics.append(f"run {record.run_id}: {error}")
    if len({record.run_id for record in selected}) != len(selected):
        diagnostics.append("duplicate run_id values are present")

    expected_tasks = generate_split(config, "pilot")
    expected_by_task_id = {task.task_id: task for task in expected_tasks}
    expected_dataset_hash = dataset_payload_hash(expected_tasks)
    expected_benchmark_hash = benchmark_config_hash(config)
    expected_source_hash = source_bundle_hash()
    for record in selected:
        expected_task = expected_by_task_id.get(record.task_id)
        if expected_task is None:
            diagnostics.append(f"run {record.run_id} is not in the locked pilot dataset")
            continue
        expected_identity = (
            expected_task.pair_id,
            expected_task.condition,
            expected_task.family,
            expected_task.depth,
            expected_task.distractor_count,
            expected_task.seed,
        )
        observed_identity = (
            record.pair_id,
            record.condition,
            record.family,
            record.depth,
            record.distractor_count,
            record.seed,
        )
        if observed_identity != expected_identity:
            diagnostics.append(f"run {record.run_id} changes locked task identity")
        if record.metadata.get("task_hash") != task_payload_hash(expected_task):
            diagnostics.append(f"run {record.run_id} changes the locked task payload")
        if record.metadata.get("pair_task_hash") != pair_payload_hash(expected_task):
            diagnostics.append(f"run {record.run_id} changes the locked pair payload")
        if record.metadata.get("dataset_hash") != expected_dataset_hash:
            diagnostics.append(f"run {record.run_id} is not linked to the locked pilot dataset")
        if record.metadata.get("benchmark_config_hash") != expected_benchmark_hash:
            diagnostics.append(f"run {record.run_id} is not linked to the locked benchmark config")
        if record.metadata.get("source_revision") != expected_source_hash:
            diagnostics.append(f"run {record.run_id} is not linked to this source bundle")
        if record.metadata.get("runtime_policy_version") != RUNTIME_POLICY_VERSION:
            diagnostics.append(f"run {record.run_id} uses an unknown runtime policy version")
        if record.metadata.get("prompt_variant") != PromptVariant.BASE.value:
            diagnostics.append(f"run {record.run_id} is not a base-prompt pilot record")
        if record.metadata.get("prompt_hash") != _stable_hash(
            initial_messages(expected_task)
        ):
            diagnostics.append(f"run {record.run_id} changes the locked initial prompt")

        locked_model = registry_by_model.get(record.model_id or "")
        if locked_model is None:
            diagnostics.append(
                f"run {record.run_id} model_id is absent from the locked registry"
            )
            continue
        expected_metadata = {
            "model_registry_hash": model_registry.registry_hash,
            "model_revision": locked_model.model_revision,
            "model_family": locked_model.model_family,
            "parameter_count_b": locked_model.parameter_count_b,
            "model_config_hash": locked_model.config_hash,
            "chat_template_hash": locked_model.chat_template_hash,
            "quantization_hash": canonical_sha256(locked_model.quantization),
            "serving_config_hash": canonical_sha256(locked_model.serving),
        }
        for key, expected_value in expected_metadata.items():
            if record.metadata.get(key) != expected_value:
                diagnostics.append(
                    f"run {record.run_id} {key} disagrees with the locked registry"
                )
        if normalize_endpoint_url(str(record.metadata.get("endpoint_url", ""))) != (
            normalize_endpoint_url(locked_model.endpoint_url)
        ):
            diagnostics.append(
                f"run {record.run_id} endpoint_url disagrees with the locked registry"
            )
        expected_inference_hash = _stable_hash(
            {
                "model_registry_hash": model_registry.registry_hash,
                "model_config_hash": locked_model.config_hash,
                "temperature": float(config["decoding"]["temperature"]),
                "max_tool_turns": int(config["max_tool_turns"]),
                "trajectories_per_task": int(
                    config["decoding"]["trajectories_per_task"]
                ),
                "prompt_variant": PromptVariant.BASE.value,
            }
        )
        if record.metadata.get("inference_config_hash") != expected_inference_hash:
            diagnostics.append(
                f"run {record.run_id} inference_config_hash disagrees with the locked registry"
            )

    for metadata_key in (
        "source_revision",
        "model_registry_hash",
        "runtime_policy_version",
        "benchmark_config_hash",
        "dataset_hash",
    ):
        if len({record.metadata.get(metadata_key) for record in selected}) > 1:
            diagnostics.append(f"locked pilot changes {metadata_key} across models")

    gate = config["go_no_go"]
    minimum_models = int(gate["minimum_models_reproducing_effect"])
    model_protocol = config["model_protocol"]
    required_model_count = int(model_protocol["required_model_count"])
    minimum_parameter_count = float(model_protocol["minimum_parameter_count_b"])
    maximum_parameter_count = float(model_protocol["maximum_parameter_count_b"])
    pilot_config = config["pilot"]
    expected_pairs = int(pilot_config["base_task_count"])
    pilot_start = int(pilot_config["seed_start"])
    expected_pilot_seeds = set(range(pilot_start, pilot_start + expected_pairs))
    seeds_per_cell = int(pilot_config["seeds_per_cell"])
    expected_cells = {
        (TaskFamily(family), int(depth), int(distractor))
        for family in config["families"]
        for depth in config["depths"]
        for distractor in pilot_config["distractor_counts"]
    }
    models = sorted({record.model_id for record in selected if record.model_id})
    if len(models) != required_model_count:
        diagnostics.append(
            f"need exactly {required_model_count} locked models, found {len(models)}"
        )
    if set(models) != set(registry_by_model):
        diagnostics.append("pilot model identifiers do not match the locked registry")
    if len(model_registry.models) != required_model_count:
        diagnostics.append(
            f"locked registry must contain exactly {required_model_count} models"
        )
    if minimum_models > required_model_count:
        diagnostics.append("effect reproduction count exceeds required model count")
    model_families: list[str] = []
    for model in models:
        model_records = [record for record in selected if record.model_id == model]
        families = {record.metadata.get("model_family") for record in model_records}
        sizes = {record.metadata.get("parameter_count_b") for record in model_records}
        if len(families) != 1:
            diagnostics.append(f"{model} changes model_family within the locked pilot")
        else:
            family = next(iter(families))
            if isinstance(family, str):
                model_families.append(family)
        if len(sizes) != 1:
            diagnostics.append(f"{model} changes parameter_count_b within the locked pilot")
        else:
            size = next(iter(sizes))
            if (
                isinstance(size, bool)
                or not isinstance(size, (int, float))
                or not minimum_parameter_count <= float(size) <= maximum_parameter_count
            ):
                diagnostics.append(
                    f"{model} is outside the locked "
                    f"{minimum_parameter_count:g}B-{maximum_parameter_count:g}B range"
                )
    if model_protocol.get("require_distinct_families") is not True:
        diagnostics.append("model protocol must require distinct families")
    elif len(model_families) != len(set(model_families)):
        diagnostics.append("locked pilot models do not come from distinct families")

    required_groups: dict[str, dict[tuple[str, SchemaCondition], list[RunRecord]]] = {}
    required = (
        (RuntimePolicy.PRIMITIVE.value, SchemaCondition.ERASED),
        (RuntimePolicy.PRIMITIVE.value, SchemaCondition.TYPED),
        (RuntimePolicy.PRIMITIVE.value, SchemaCondition.SHUFFLED),
        (RuntimePolicy.REJECT_ONLY.value, SchemaCondition.ERASED),
        (RuntimePolicy.TYPED_LEDGER.value, SchemaCondition.ERASED),
    )
    for model in models:
        model_records = [record for record in selected if record.model_id == model]
        for metadata_key in (
            "model_revision",
            "endpoint_url",
            "model_family",
            "parameter_count_b",
            "model_registry_hash",
            "model_config_hash",
            "inference_config_hash",
            "prompt_variant",
        ):
            if len({record.metadata.get(metadata_key) for record in model_records}) != 1:
                diagnostics.append(
                    f"{model} changes {metadata_key} within the locked pilot"
                )
        model_groups: dict[tuple[str, SchemaCondition], list[RunRecord]] = {}
        for method, condition in required:
            group = [
                record
                for record in selected
                if record.model_id == model
                and record.method == method
                and record.condition is condition
            ]
            model_groups[(method, condition)] = group
            if len(
                {record.metadata.get("model_config_hash") for record in group}
            ) > 1:
                diagnostics.append(
                    f"{model} {method}/{condition.value} changes model configuration"
                )
            if len(
                {record.metadata.get("inference_config_hash") for record in group}
            ) > 1:
                diagnostics.append(
                    f"{model} {method}/{condition.value} changes inference configuration"
                )
            pair_ids = [record.pair_id for record in group]
            if len(group) != expected_pairs or len(set(pair_ids)) != expected_pairs:
                diagnostics.append(
                    f"{model} {method}/{condition.value} requires exactly "
                    f"{expected_pairs} unique pilot pairs, found {len(set(pair_ids))}"
                )
            if {record.seed for record in group} != expected_pilot_seeds:
                diagnostics.append(
                    f"{model} {method}/{condition.value} does not use the locked "
                    "pilot seed allocation"
                )
            cell_counts: dict[tuple[TaskFamily, int, int], int] = defaultdict(int)
            for record in group:
                cell_counts[
                    (record.family, record.depth, record.distractor_count)
                ] += 1
            if set(cell_counts) != expected_cells or any(
                count != seeds_per_cell for count in cell_counts.values()
            ):
                diagnostics.append(
                    f"{model} {method}/{condition.value} does not match the locked "
                    "pilot factorial cells"
                )
        required_groups[model] = model_groups

        pair_sets = [
            {record.pair_id for record in model_groups[key]} for key in required
        ]
        if pair_sets and any(pair_set != pair_sets[0] for pair_set in pair_sets[1:]):
            diagnostics.append(f"{model} required pilot groups are not pair-aligned")
        if pair_sets and pair_sets[0]:
            reference_identity = {
                record.pair_id: _paired_task_identity(record)
                for record in model_groups[required[0]]
            }
            for method, condition in required[1:]:
                group_identity = {
                    record.pair_id: _paired_task_identity(record)
                    for record in model_groups[(method, condition)]
                }
                for pair_id in sorted(set(reference_identity) & set(group_identity)):
                    if group_identity[pair_id] != reference_identity[pair_id]:
                        diagnostics.append(
                            f"{model} pair {pair_id} changes task identity in "
                            f"{method}/{condition.value}"
                        )
        locked_model_hashes = {
            record.metadata.get("model_config_hash")
            for key in required
            for record in model_groups[key]
        }
        if len(locked_model_hashes) != 1:
            diagnostics.append(
                f"{model} changes locked model configuration across pilot groups"
            )
        inference_hashes = {
            record.metadata.get("inference_config_hash")
            for key in required
            for record in model_groups[key]
        }
        if len(inference_hashes) != 1:
            diagnostics.append(
                f"{model} changes inference configuration across policies or views"
            )
        erased_group = model_groups[
            (RuntimePolicy.PRIMITIVE.value, SchemaCondition.ERASED)
        ]
        typed_group = model_groups[
            (RuntimePolicy.PRIMITIVE.value, SchemaCondition.TYPED)
        ]
        if _silent_call_rate(erased_group) is None:
            diagnostics.append(f"{model} erased group has no primitive-valid calls")
        if _silent_call_rate(typed_group) is None:
            diagnostics.append(f"{model} typed group has no primitive-valid calls")
        for field, expected_levels in (
            ("depth", {int(value) for value in config["depths"]}),
            (
                "distractor_count",
                {int(value) for value in pilot_config["distractor_counts"]},
            ),
        ):
            rates = _factor_error_rates(erased_group, field)
            if set(rates) != expected_levels:
                diagnostics.append(
                    f"{model} erased group lacks primitive-valid calls for every {field} level"
                )

    if diagnostics:
        return PilotGateResult(
            status=GateStatus.INSUFFICIENT,
            criteria={},
            model_effects={},
            diagnostics=tuple(dict.fromkeys(diagnostics)),
        )

    erasure_threshold = float(gate["minimum_erasure_silent_error_delta_pp"])
    recovery_threshold = float(gate["minimum_typedledger_success_delta_pp"])
    false_rejection_limit = float(
        gate["maximum_typedledger_false_rejection_percent"]
    )
    model_effects: dict[str, Any] = {}
    recovery_differences: list[float] = []
    typed_calls: list[CallRecord] = []
    erasure_reproducing = 0
    complexity_reproducing = 0

    for model in models:
        groups = required_groups[model]
        erased = groups[(RuntimePolicy.PRIMITIVE.value, SchemaCondition.ERASED)]
        typed = groups[(RuntimePolicy.PRIMITIVE.value, SchemaCondition.TYPED)]
        rejected = groups[(RuntimePolicy.REJECT_ONLY.value, SchemaCondition.ERASED)]
        recovered = groups[(RuntimePolicy.TYPED_LEDGER.value, SchemaCondition.ERASED)]
        erased_by_pair = {record.pair_id: record for record in erased}
        typed_by_pair = {record.pair_id: record for record in typed}
        rejected_by_pair = {record.pair_id: record for record in rejected}
        recovered_by_pair = {record.pair_id: record for record in recovered}

        erased_silent_rate = _silent_call_rate(erased)
        typed_silent_rate = _silent_call_rate(typed)
        assert erased_silent_rate is not None and typed_silent_rate is not None
        erasure_delta = 100.0 * (erased_silent_rate - typed_silent_rate)
        recovery_delta = 100.0 * fmean(
            float(recovered_by_pair[pair_id].success)
            - float(rejected_by_pair[pair_id].success)
            for pair_id in sorted(recovered_by_pair)
        )
        recovery_differences.append(recovery_delta)
        typed_calls.extend(call for record in recovered for call in record.calls)

        depth_rates = _factor_error_rates(erased, "depth")
        distractor_rates = _factor_error_rates(erased, "distractor_count")
        complexity_increase = (
            len(depth_rates) >= 2
            and depth_rates[max(depth_rates)] > depth_rates[min(depth_rates)]
        ) or (
            len(distractor_rates) >= 2
            and distractor_rates[max(distractor_rates)]
            > distractor_rates[min(distractor_rates)]
        )
        if erasure_delta >= erasure_threshold:
            erasure_reproducing += 1
        if complexity_increase:
            complexity_reproducing += 1
        model_effects[model] = {
            "erasure_silent_call_rate_delta_pp": erasure_delta,
            "typedledger_success_delta_pp": recovery_delta,
            "complexity_error_increase": complexity_increase,
            "depth_semantic_error_rates": depth_rates,
            "distractor_semantic_error_rates": distractor_rates,
        }

    recovery_delta_pp = fmean(recovery_differences)
    oracle_valid_calls = [call for call in typed_calls if call.oracle_valid is True]
    if not oracle_valid_calls:
        return PilotGateResult(
            status=GateStatus.INSUFFICIENT,
            criteria={},
            model_effects=model_effects,
            diagnostics=(
                "TypedLedger records contain no oracle-valid calls for false-rejection estimation",
            ),
        )
    false_rejection_percent = (
        100.0 * sum(call.false_rejection for call in oracle_valid_calls)
        / len(oracle_valid_calls)
        if oracle_valid_calls
        else 0.0
    )
    criteria = {
        "erasure_effect": {
            "passed": erasure_reproducing >= minimum_models,
            "models_meeting_threshold": erasure_reproducing,
            "minimum_models": minimum_models,
            "threshold_pp": erasure_threshold,
        },
        "complexity_effect": {
            "passed": complexity_reproducing >= minimum_models,
            "models_with_increase": complexity_reproducing,
            "minimum_models": minimum_models,
        },
        "typedledger_success": {
            "passed": recovery_delta_pp >= recovery_threshold,
            "observed_delta_pp": recovery_delta_pp,
            "threshold_pp": recovery_threshold,
        },
        "typedledger_false_rejection": {
            "passed": false_rejection_percent <= false_rejection_limit,
            "observed_percent": false_rejection_percent,
            "maximum_percent": false_rejection_limit,
            "oracle_valid_call_count": len(oracle_valid_calls),
        },
    }
    passed = all(item["passed"] for item in criteria.values())
    return PilotGateResult(
        status=GateStatus.PASS if passed else GateStatus.FAIL,
        criteria=criteria,
        model_effects=model_effects,
    )


def _require_model_evaluation_seed(
    task: TaskInstance, config: Mapping[str, Any]
) -> None:
    first, last = infrastructure_seed_bounds(config)
    if first <= task.seed <= last:
        raise ValueError(
            f"seed {task.seed} is reserved for infrastructure_validation and "
            "cannot produce model_evaluation evidence"
        )


def _transcript_entry(completion: ChatCompletion) -> dict[str, Any]:
    return {
        "raw_message": completion.raw_message,
        "raw_response": completion.raw_response,
        "parsed_tool_calls": [
            {
                "call_id": call.call_id,
                "name": call.name,
                "arguments": call.arguments,
                "raw_arguments": call.raw_arguments,
                "parse_error": call.parse_error,
            }
            for call in completion.tool_calls
        ],
        "response_id": completion.response_id,
        "finish_reason": completion.finish_reason,
        "model": completion.model,
        "usage": {
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
            "total_tokens": completion.total_tokens,
        },
        "latency_ms": completion.latency_ms,
    }


def _execution_call_record(
    task: TaskInstance,
    result: ExecutionResult,
    *,
    step_index: int,
    raw_arguments: Any,
    latency_ms: float,
    tainted_outputs: dict[str, int],
) -> CallRecord:
    validation = result.validation
    propagated = _consumed_taint(result.call.arguments, tainted_outputs)
    semantic_error = validation.primitive_valid and not validation.semantic_valid
    root_error = propagated if propagated is not None else (
        step_index if semantic_error else None
    )
    if result.output is not None and root_error is not None:
        tainted_outputs[_raw_key(result.output.value)] = root_error
    return CallRecord(
        step_index=step_index,
        tool_name=result.call.tool_name,
        arguments=dict(result.call.arguments),
        raw_arguments=raw_arguments,
        depth=_tool_depth(task, result.call.tool_name),
        primitive_valid=validation.primitive_valid,
        executed=result.executed,
        execution_success=result.executed and result.output is not None,
        semantic_error=semantic_error,
        silent_error=(
            semantic_error and result.executed and result.output is not None
        ),
        rejected=not result.executed and result.error == "semantic validation failed",
        oracle_valid=(validation.semantic_valid if validation.primitive_valid else None),
        propagated_from_step=propagated,
        latency_ms=latency_ms,
        error=result.error,
    )


def _consumed_taint(
    arguments: Mapping[str, Any], tainted_outputs: Mapping[str, int]
) -> int | None:
    origins = [
        tainted_outputs[key]
        for value in arguments.values()
        if (key := _raw_key(value)) in tainted_outputs
    ]
    return min(origins) if origins else None


def _raw_key(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _tool_depth(task: TaskInstance, tool_name: str) -> int | None:
    for index, call in enumerate(task.reference_calls, start=1):
        if call.tool_name == tool_name:
            return index
    graph = task.metadata.get("graph", {})
    raw_edges = graph.get("edges", []) if isinstance(graph, dict) else []
    depths: dict[str, int] = {}
    pending: list[tuple[str, str]] = []
    for edge in raw_edges:
        if isinstance(edge, dict):
            source, target = edge.get("source"), edge.get("target")
        elif isinstance(edge, list) and len(edge) == 2:
            source, target = edge
        else:
            continue
        if isinstance(source, str) and isinstance(target, str):
            pending.append((source, target))
    while pending:
        progressed = False
        for source, target in pending[:]:
            if source not in {tool.name for tool in task.tools}:
                depths[target] = 1
            elif source in depths:
                depths[target] = depths[source] + 1
            else:
                continue
            pending.remove((source, target))
            progressed = True
        if not progressed:
            break
    if tool_name in depths:
        return depths[tool_name]
    return None


def _target_matched(environment: ExecutionEnvironment, task: TaskInstance) -> bool:
    return any(
        type(record.value) is type(task.target_value)
        and record.value == task.target_value
        and record.semantic_type == task.target_type
        for record in environment.ledger
    )


def _success_tool_message(
    call_id: str,
    tool_name: str,
    output: ValueRecord,
    observed_values: Iterable[ValueRecord],
    variant: PromptVariant,
    *,
    recovery: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    message = tool_result_message(
        tool_call_id=call_id,
        tool_name=tool_name,
        output_name=output.name,
        output_value=output.value,
        observed_values=observed_values,
        variant=variant,
    )
    if recovery:
        payload = json.loads(message["content"])
        payload["typedledger_recovery"] = recovery
        message["content"] = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, allow_nan=False
        )
    return message


def _error_tool_message(
    call_id: str,
    tool_name: str,
    code: str,
    message: str,
    *,
    feedback: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tool": tool_name,
        "error": {"code": code, "message": message},
    }
    if feedback:
        payload["feedback"] = feedback
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(
            payload, ensure_ascii=False, sort_keys=True, allow_nan=False
        ),
    }


def _feedback_to_dict(item, *, expose_semantic: bool = True) -> dict[str, Any]:
    return {
        "code": item.code,
        "message": item.message,
        "parameter": item.parameter,
        "expected_type": (
            item.expected_type.name if expose_semantic and item.expected_type else None
        ),
        "observed_type": (
            item.observed_type.name if expose_semantic and item.observed_type else None
        ),
        "candidates": list(item.candidates),
    }


def _complete_usage_total(values: list[int | None]) -> int | None:
    if not values or any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def _has_silent_error(record: RunRecord) -> bool:
    return any(call.silent_error for call in record.calls)


def _has_semantic_error(record: RunRecord) -> bool:
    return any(call.semantic_error for call in record.calls)


def _paired_task_identity(
    record: RunRecord,
) -> tuple[int, TaskFamily, int, int, Any]:
    """Return the condition-independent fields defining one generated task pair."""

    return (
        record.seed,
        record.family,
        record.depth,
        record.distractor_count,
        record.metadata.get("pair_task_hash"),
    )


def _silent_call_rate(records: Iterable[RunRecord]) -> float | None:
    calls = [
        call
        for record in records
        for call in record.calls
        if call.primitive_valid
    ]
    if not calls:
        return None
    return fmean(float(call.silent_error) for call in calls)


def _factor_error_rates(
    records: Iterable[RunRecord], field: str
) -> dict[int, float]:
    groups: dict[int, list[RunRecord]] = defaultdict(list)
    for record in records:
        groups[int(getattr(record, field))].append(record)
    rates: dict[int, float] = {}
    for level, group in sorted(groups.items()):
        calls = [
            call
            for record in group
            for call in record.calls
            if call.primitive_valid
        ]
        if calls:
            rates[level] = fmean(float(call.semantic_error) for call in calls)
    return rates


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(value: Any, name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be SHA-256 hex")


def source_bundle_hash() -> str:
    """Fingerprint the executable and preregistered protocol bundle."""

    digest = hashlib.sha256()
    runtime_root = Path(__file__).resolve().parent
    project_root = _find_project_root()
    labelled_paths = [
        (f"runtime/stebench/{path.name}", path)
        for path in runtime_root.glob("*.py")
    ]
    labelled_paths.extend(
        (
            relative,
            project_root / relative,
        )
        for relative in (
            "configs/benchmark.json",
            "docs/prompt_protocol.md",
            "docs/research_protocol.md",
            "pyproject.toml",
            "uv.lock",
        )
    )
    existing = sorted(
        (label, path) for label, path in labelled_paths if path.is_file()
    )
    if not existing:
        raise ValueError("scientific source/protocol bundle is unavailable")
    for label, path in existing:
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _find_project_root() -> Path:
    candidates = [Path.cwd().resolve(), *Path.cwd().resolve().parents]
    source_path = Path(__file__).resolve()
    candidates.extend([source_path.parent, *source_path.parents])
    for candidate in candidates:
        if (
            (candidate / "pyproject.toml").is_file()
            and (candidate / "configs" / "benchmark.json").is_file()
            and (candidate / "docs" / "research_protocol.md").is_file()
        ):
            return candidate
    raise ValueError(
        "run model_evaluation from a project checkout containing configs and docs"
    )
