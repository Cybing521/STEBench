import hashlib
import json

import pytest

from stebench.dataset import (
    benchmark_config_hash,
    canonical_sha256,
    dataset_payload_hash,
    generate_split,
    pair_payload_hash,
    task_payload_hash,
)
from stebench.environment import evaluate_operation
from stebench.generator import generate_task_triplet
from stebench.metrics import (
    CallRecord,
    EvidenceKind,
    RunRecord,
    RunnerKind,
    validate_scientific_record,
)
from stebench.model_client import (
    ChatCompletion,
    ModelConnectionError,
    ParsedToolCall,
)
from stebench.model_registry import LockedModel, LockedModelRegistry
from stebench.prompts import PromptVariant, initial_messages
from stebench.runner import (
    FaultInjection,
    GateStatus,
    ModelRunner,
    OracleReplay,
    RuntimePolicy,
    evaluate_pilot_gate,
    source_bundle_hash,
    summarize_records,
)
from stebench.types import SchemaCondition, TaskFamily, TaskInstance


def _config() -> dict:
    return {
        "infrastructure_seed_range": [0, 59],
        "max_tool_turns": 10,
        "decoding": {"temperature": 0.0, "trajectories_per_task": 1},
    }


def _model_runner(client, task, policy: RuntimePolicy) -> ModelRunner:
    return ModelRunner(
        client,
        policy=policy,
        benchmark_config=_config(),
        locked_model=LockedModel(
            key="test-model",
            model_id=client.model,
            model_family="test-family",
            parameter_count_b=8.0,
            model_revision="test-revision",
            endpoint_url=client.endpoint,
            chat_template_source="test-template",
            chat_template_hash="b" * 64,
            quantization={
                "method": "test",
                "bits": 4,
                "artifact": "test.gguf",
                "artifact_revision": "test-artifact-revision",
            },
            serving={
                "engine": "test-server",
                "version": "1",
                "launch_args": [],
            },
            config_hash="c" * 64,
        ),
        model_registry_hash="d" * 64,
        dataset_hash=dataset_payload_hash([task]),
    )


def _completion(call_id: str, name: str, arguments: dict, turn: int) -> ChatCompletion:
    raw_arguments = json.dumps(arguments)
    raw_message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": raw_arguments},
            }
        ],
    }
    raw_response = {
        "id": f"response-{turn}",
        "model": "local/test-model",
        "choices": [{"message": raw_message, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    return ChatCompletion(
        content=None,
        tool_calls=(
            ParsedToolCall(call_id, name, arguments, raw_arguments, None),
        ),
        finish_reason="tool_calls",
        response_id=f"response-{turn}",
        model="local/test-model",
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        latency_ms=float(turn),
        raw_message=raw_message,
        raw_response=raw_response,
    )


def _stop_completion(turn: int) -> ChatCompletion:
    raw_message = {"role": "assistant", "content": "done"}
    return ChatCompletion(
        content="done",
        tool_calls=(),
        finish_reason="stop",
        response_id=f"response-{turn}",
        model="local/test-model",
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        latency_ms=float(turn),
        raw_message=raw_message,
        raw_response={
            "id": f"response-{turn}",
            "choices": [{"message": raw_message, "finish_reason": "stop"}],
        },
    )


class _ScriptedClient:
    model = "local/test-model"
    endpoint = "http://127.0.0.1:8000/v1/chat/completions"

    def __init__(self, responses: list[ChatCompletion]) -> None:
        self.responses = responses
        self.requests: list[list[dict]] = []

    def complete(self, messages, **kwargs):
        self.requests.append([dict(item) for item in messages])
        return self.responses.pop(0)


class _OfflineClient:
    model = "local/offline"
    endpoint = "http://127.0.0.1:8000/v1/chat/completions"

    def complete(self, messages, **kwargs):
        raise ModelConnectionError("offline")


def test_real_model_loop_appends_assistant_before_tool_result_and_keeps_raw() -> None:
    task = generate_task_triplet(1000, TaskFamily.NOMINAL_ID, 2, 0)[0]
    client = _ScriptedClient(
        [
            _completion("call-1", task.reference_calls[0].tool_name, task.reference_calls[0].arguments, 1),
            _completion("call-2", task.reference_calls[1].tool_name, task.reference_calls[1].arguments, 2),
        ]
    )

    record = _model_runner(client, task, RuntimePolicy.PRIMITIVE).run(task)

    assert record.success
    assert record.runner_kind is RunnerKind.MODEL
    assert record.evidence_kind is EvidenceKind.MODEL_EVALUATION
    assert record.prompt_tokens == 20
    assert record.completion_tokens == 10
    assert len(record.calls) == 2
    assert all(call.executed and call.primitive_valid for call in record.calls)
    assert client.requests[1][-2]["role"] == "assistant"
    assert client.requests[1][-1]["role"] == "tool"
    transcript = record.metadata["transcript"]
    assert transcript[0]["raw_message"] == transcript[0]["raw_response"]["choices"][0]["message"]
    assert transcript[0]["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    assert record.metadata["source_revision"] != hashlib.sha256().hexdigest()
    validate_scientific_record(record, reserved_seed_bounds=(0, 59))


def test_typedledger_recovers_wrong_unit_binding_with_explicit_calls() -> None:
    task = generate_task_triplet(1001, TaskFamily.UNIT, 2, 0)[0]
    second_tool = next(
        tool for tool in task.tools if tool.name == task.reference_calls[1].tool_name
    )
    wrong_call = {
        second_tool.parameters[0].name: task.initial_values[0].value
    }
    client = _ScriptedClient(
        [_completion("wrong", second_tool.name, wrong_call, 1)]
    )

    record = _model_runner(client, task, RuntimePolicy.TYPED_LEDGER).run(task)

    assert record.success
    assert len(record.calls) == 3
    assert record.calls[0].rejected
    assert record.calls[0].semantic_error
    assert record.calls[0].recovery_attempted
    assert record.calls[0].recovery_success
    assert all(call.executed for call in record.calls[1:])


def test_malformed_call_is_retained_but_never_executed() -> None:
    task = generate_task_triplet(1002, TaskFamily.NOMINAL_ID, 2, 0)[0]
    raw_message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "bad",
                "type": "function",
                "function": {"name": task.tools[0].name, "arguments": "not-json"},
            }
        ],
    }
    malformed = ChatCompletion(
        content=None,
        tool_calls=(
            ParsedToolCall(
                "bad", task.tools[0].name, None, "not-json", "invalid JSON arguments"
            ),
        ),
        finish_reason="tool_calls",
        response_id="bad-response",
        model="local/test-model",
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        latency_ms=1.0,
        raw_message=raw_message,
        raw_response={"id": "bad-response", "choices": [{"message": raw_message}]},
    )
    client = _ScriptedClient(
        [
            malformed,
            _completion("call-1", task.reference_calls[0].tool_name, task.reference_calls[0].arguments, 2),
            _completion("call-2", task.reference_calls[1].tool_name, task.reference_calls[1].arguments, 3),
        ]
    )

    record = _model_runner(client, task, RuntimePolicy.PRIMITIVE).run(task)

    assert record.success
    assert record.calls[0].malformed
    assert not record.calls[0].primitive_valid
    assert not record.calls[0].executed
    assert record.calls[0].raw_arguments == "not-json"


def test_lineage_marks_downstream_consumption_of_silent_error_output() -> None:
    task = generate_task_triplet(1003, TaskFamily.NOMINAL_ID, 2, 2)[0]
    first_tool = next(
        tool for tool in task.tools if tool.name == task.reference_calls[0].tool_name
    )
    second_tool = next(
        tool for tool in task.tools if tool.name == task.reference_calls[1].tool_name
    )
    wrong_first = {
        first_tool.parameters[0].name: task.initial_values[1].value
    }
    wrong_output = evaluate_operation(first_tool, wrong_first)
    second = {second_tool.parameters[0].name: wrong_output}
    client = _ScriptedClient(
        [
            _completion("wrong-1", first_tool.name, wrong_first, 1),
            _completion("wrong-2", second_tool.name, second, 2),
            _stop_completion(3),
        ]
    )

    record = _model_runner(client, task, RuntimePolicy.PRIMITIVE).run(task)

    assert not record.success
    assert record.calls[0].silent_error
    assert record.calls[1].propagated_from_step == 1
    assert not record.calls[1].semantic_error


def test_reserved_seed_and_unreached_endpoint_never_create_model_result() -> None:
    infrastructure_task = generate_task_triplet(0, TaskFamily.UNIT, 2, 0)[0]
    with pytest.raises(ValueError, match="infrastructure_validation"):
        _model_runner(
            _OfflineClient(), infrastructure_task, RuntimePolicy.PRIMITIVE
        ).run(infrastructure_task)

    pilot_task = generate_task_triplet(1000, TaskFamily.UNIT, 2, 0)[0]
    with pytest.raises(ModelConnectionError):
        _model_runner(_OfflineClient(), pilot_task, RuntimePolicy.PRIMITIVE).run(
            pilot_task
        )


def test_oracle_and_fault_injection_are_infrastructure_only() -> None:
    task = generate_task_triplet(7, TaskFamily.UNIT, 2, 0)[0]

    oracle = OracleReplay().run(task)
    fault = FaultInjection().run(task)

    assert oracle.success
    assert fault.success
    assert oracle.evidence_kind is EvidenceKind.INFRASTRUCTURE_VALIDATION
    assert fault.evidence_kind is EvidenceKind.INFRASTRUCTURE_VALIDATION
    assert oracle.runner_kind is RunnerKind.ORACLE
    assert fault.runner_kind is RunnerKind.FAULT_INJECTION
    assert fault.calls[0].silent_error


def _gate_config() -> dict:
    return {
        "infrastructure_seed_range": [0, 59],
        "families": ["nominal_id"],
        "depths": [2, 6],
        "distractor_counts": [0],
        "conditions": ["erased", "typed", "shuffled"],
        "max_tool_turns": 10,
        "decoding": {"temperature": 0.0, "trajectories_per_task": 1},
        "pilot": {
            "base_task_count": 2,
            "seed_start": 1000,
            "seeds_per_cell": 1,
            "distractor_counts": [0],
        },
        "model_protocol": {
            "required_model_count": 1,
            "minimum_parameter_count_b": 7.0,
            "maximum_parameter_count_b": 20.0,
            "require_distinct_families": True,
        },
        "go_no_go": {
            "minimum_erasure_silent_error_delta_pp": 8.0,
            "minimum_typedledger_success_delta_pp": 10.0,
            "maximum_typedledger_false_rejection_percent": 3.0,
            "minimum_models_reproducing_effect": 1,
        },
    }


def _gate_registry(config: dict) -> LockedModelRegistry:
    count = int(config["model_protocol"]["required_model_count"])
    models = tuple(
        LockedModel(
            key=f"model-{index}",
            model_id=f"model-{chr(96 + index)}",
            model_family=f"family-{chr(96 + index)}",
            parameter_count_b=7.0 + index,
            model_revision=f"test-revision-{index}",
            endpoint_url=(
                f"http://127.0.0.1:{7999 + index}/v1/chat/completions"
            ),
            chat_template_source="test-template",
            chat_template_hash=f"{chr(96 + index)}" * 64,
            quantization={
                "method": "test",
                "bits": 4,
                "artifact": f"test-{index}.gguf",
                "artifact_revision": f"artifact-{index}",
            },
            serving={
                "engine": "test-server",
                "version": "1",
                "launch_args": [f"--port={7999 + index}"],
            },
            config_hash=f"{index}" * 64,
        )
        for index in range(1, count + 1)
    )
    return LockedModelRegistry(
        schema_version=1,
        locked_at_utc="2026-07-15T00:00:00Z",
        models=models,
        registry_hash="e" * 64,
    )


def _scientific_metadata(
    task: TaskInstance,
    config: dict,
    dataset_hash: str,
    registry: LockedModelRegistry,
) -> dict:
    digest = "d" * 64
    model = registry.models[0]
    return {
        "source_revision": source_bundle_hash(),
        "model_revision": model.model_revision,
        "model_family": model.model_family,
        "parameter_count_b": model.parameter_count_b,
        "model_registry_hash": registry.registry_hash,
        "model_config_hash": model.config_hash,
        "inference_config_hash": canonical_sha256(
            {
                "model_registry_hash": registry.registry_hash,
                "model_config_hash": model.config_hash,
                "temperature": float(config["decoding"]["temperature"]),
                "max_tool_turns": int(config["max_tool_turns"]),
                "trajectories_per_task": int(
                    config["decoding"]["trajectories_per_task"]
                ),
                "prompt_variant": PromptVariant.BASE.value,
            }
        ),
        "chat_template_hash": model.chat_template_hash,
        "quantization_hash": canonical_sha256(model.quantization),
        "serving_config_hash": canonical_sha256(model.serving),
        "benchmark_config_hash": benchmark_config_hash(config),
        "dataset_hash": dataset_hash,
        "task_hash": task_payload_hash(task),
        "pair_task_hash": pair_payload_hash(task),
        "prompt_hash": canonical_sha256(initial_messages(task)),
        "prompt_variant": "base",
        "runtime_policy_version": "v1",
        "endpoint_url": model.endpoint_url,
        "request_hashes": [digest],
        "model_response_count": 1,
        "transcript_schema_version": 1,
        "transcript": [
            {
                "raw_message": {"role": "assistant", "content": "done"},
                "raw_response": {"id": "real"},
                "parsed_tool_calls": [],
            }
        ],
    }


def _gate_run(
    task: TaskInstance,
    method: str,
    *,
    success: bool,
    config: dict,
    dataset_hash: str,
    registry: LockedModelRegistry,
    semantic_error: bool = False,
) -> RunRecord:
    call = CallRecord(
        step_index=1,
        tool_name="tool",
        primitive_valid=True,
        executed=True,
        execution_success=True,
        semantic_error=semantic_error,
        silent_error=semantic_error,
        oracle_valid=not semantic_error,
    )
    return RunRecord(
        run_id=f"{task.task_id}-{method}",
        task_id=task.task_id,
        pair_id=task.pair_id,
        condition=task.condition,
        family=task.family,
        runner_kind=RunnerKind.MODEL,
        evidence_kind=EvidenceKind.MODEL_EVALUATION,
        success=success,
        model_id=registry.models[0].model_id,
        method=method,
        depth=task.depth,
        distractor_count=task.distractor_count,
        seed=task.seed,
        calls=(call,),
        metadata=_scientific_metadata(task, config, dataset_hash, registry),
    )


def _passing_gate_records(config: dict | None = None) -> list[RunRecord]:
    config = _gate_config() if config is None else config
    registry = _gate_registry(config)
    tasks = generate_split(config, "pilot")
    dataset_hash = dataset_payload_hash(tasks)
    records: list[RunRecord] = []
    for task in tasks:
        semantic_error = (
            task.condition is SchemaCondition.ERASED and task.depth == 6
        )
        records.append(
            _gate_run(
                task,
                "primitive",
                success=not semantic_error,
                semantic_error=semantic_error,
                config=config,
                dataset_hash=dataset_hash,
                registry=registry,
            )
        )
        if task.condition is SchemaCondition.ERASED:
            records.extend(
                [
                    _gate_run(
                        task,
                        "reject_only",
                        success=False,
                        config=config,
                        dataset_hash=dataset_hash,
                        registry=registry,
                    ),
                    _gate_run(
                        task,
                        "typed_ledger",
                        success=True,
                        config=config,
                        dataset_hash=dataset_hash,
                        registry=registry,
                    ),
                ]
            )
    return records


def test_pilot_gate_computes_pass_and_refuses_incomplete_data() -> None:
    config = _gate_config()
    registry = _gate_registry(config)
    records = _passing_gate_records(config)

    passed = evaluate_pilot_gate(records, config, registry)
    insufficient = evaluate_pilot_gate(records[:-1], config, registry)

    assert passed.status is GateStatus.PASS
    assert passed.criteria["erasure_effect"]["models_meeting_threshold"] == 1
    assert passed.criteria["typedledger_success"]["observed_delta_pp"] == 100.0
    assert insufficient.status is GateStatus.INSUFFICIENT


def test_pilot_gate_rejects_pair_ids_attached_to_different_task_identity() -> None:
    config = _gate_config()
    registry = _gate_registry(config)
    records = _passing_gate_records(config)
    typed = [
        (index, record)
        for index, record in enumerate(records)
        if record.method == "primitive"
        and record.condition is SchemaCondition.TYPED
    ]
    assert len(typed) == 2
    first_index, first = typed[0]
    second_index, second = typed[1]
    records[first_index] = RunRecord.from_dict(
        {**first.to_dict(), "seed": second.seed}
    )
    records[second_index] = RunRecord.from_dict(
        {**second.to_dict(), "seed": first.seed}
    )

    result = evaluate_pilot_gate(records, config, registry)

    assert result.status is GateStatus.INSUFFICIENT
    assert any("changes task identity" in item for item in result.diagnostics)


def test_pilot_gate_uses_call_level_silent_error_rate() -> None:
    config = _gate_config()
    config["go_no_go"]["minimum_erasure_silent_error_delta_pp"] = 20.0
    records = _passing_gate_records(config)
    index, target = next(
        (index, record)
        for index, record in enumerate(records)
        if record.method == "primitive"
        and record.condition is SchemaCondition.ERASED
        and record.depth == 6
    )
    calls = tuple(
        CallRecord(
            step_index=step,
            tool_name="tool",
            primitive_valid=True,
            executed=True,
            execution_success=True,
            semantic_error=step == 1,
            silent_error=step == 1,
            oracle_valid=step != 1,
        )
        for step in range(1, 11)
    )
    records[index] = RunRecord.from_dict(
        {**target.to_dict(), "calls": [call.to_dict() for call in calls]}
    )
    result = evaluate_pilot_gate(records, config, _gate_registry(config))

    assert result.status is GateStatus.FAIL
    observed = result.model_effects["model-a"][
        "erasure_silent_call_rate_delta_pp"
    ]
    assert observed == pytest.approx(100.0 / 11.0)
    assert not result.criteria["erasure_effect"]["passed"]


def test_pilot_gate_requires_declared_model_count_independent_of_effect_threshold() -> None:
    config = _gate_config()
    config["model_protocol"]["required_model_count"] = 3

    result = evaluate_pilot_gate(
        _passing_gate_records(config), config, _gate_registry(config)
    )

    assert result.status is GateStatus.INSUFFICIENT
    assert any("exactly 3 locked models" in item for item in result.diagnostics)


def test_pilot_gate_rejects_task_hash_not_bound_to_generated_payload() -> None:
    config = _gate_config()
    records = _passing_gate_records(config)
    record = records[0]
    records[0] = RunRecord.from_dict(
        {
            **record.to_dict(),
            "metadata": {**record.metadata, "task_hash": "f" * 64},
        }
    )

    result = evaluate_pilot_gate(records, config, _gate_registry(config))

    assert result.status is GateStatus.INSUFFICIENT
    assert any("changes the locked task payload" in item for item in result.diagnostics)


def test_pilot_gate_rejects_self_consistent_but_registry_fabricated_family() -> None:
    config = _gate_config()
    registry = _gate_registry(config)
    records = _passing_gate_records(config)
    first = records[0]
    records[0] = RunRecord.from_dict(
        {
            **first.to_dict(),
            "metadata": {**first.metadata, "model_family": "fabricated-family"},
        }
    )

    result = evaluate_pilot_gate(records, config, registry)

    assert result.status is GateStatus.INSUFFICIENT
    assert any(
        "model_family disagrees with the locked registry" in item
        for item in result.diagnostics
    )


def test_summary_excludes_reserved_model_seed() -> None:
    valid = _passing_gate_records()[0]
    reserved = RunRecord.from_dict({**valid.to_dict(), "run_id": "reserved", "seed": 7})

    summary = summarize_records(
        [valid, reserved],
        benchmark_config=_gate_config(),
    )

    assert summary["reserved_seed_records_excluded"] == 1
    assert summary["aggregate"]["run_count"] == 1
