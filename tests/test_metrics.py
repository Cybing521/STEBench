import json

import pytest

from stebench.metrics import (
    CallRecord,
    EvidenceKind,
    RunRecord,
    RunnerKind,
    aggregate_metrics,
    validate_scientific_record,
)
from stebench.types import SchemaCondition, TaskFamily


def _run(
    *,
    run_id: str,
    success: bool,
    calls: tuple[CallRecord, ...],
    evidence_kind: EvidenceKind = EvidenceKind.MODEL_EVALUATION,
    runner_kind: RunnerKind = RunnerKind.MODEL,
    elapsed_ms: float = 100.0,
) -> RunRecord:
    metadata = (
        {
            "source_revision": "1" * 64,
            "model_revision": "revision-a",
            "model_family": "family-a",
            "parameter_count_b": 8.0,
            "model_registry_hash": "2" * 64,
            "model_config_hash": "2" * 64,
            "inference_config_hash": "3" * 64,
            "chat_template_hash": "4" * 64,
            "quantization_hash": "5" * 64,
            "serving_config_hash": "6" * 64,
            "benchmark_config_hash": "7" * 64,
            "dataset_hash": "8" * 64,
            "task_hash": "9" * 64,
            "pair_task_hash": "a" * 64,
            "prompt_hash": "b" * 64,
            "prompt_variant": "base",
            "runtime_policy_version": "v1",
            "endpoint_url": "http://127.0.0.1:8000/v1/chat/completions",
            "request_hashes": ["c" * 64],
            "model_response_count": 1,
            "transcript_schema_version": 1,
            "transcript": [
                {
                    "raw_message": {"role": "assistant", "content": None},
                    "raw_response": {"id": "response-1", "choices": []},
                    "parsed_tool_calls": [],
                }
            ],
        }
        if evidence_kind is EvidenceKind.MODEL_EVALUATION
        else {}
    )
    return RunRecord(
        run_id=run_id,
        task_id=f"task-{run_id}",
        pair_id=f"pair-{run_id}",
        condition=SchemaCondition.ERASED,
        family=TaskFamily.NOMINAL_ID,
        runner_kind=runner_kind,
        evidence_kind=evidence_kind,
        success=success,
        model_id="local/test" if runner_kind is RunnerKind.MODEL else None,
        method="primitive_schema",
        depth=3,
        distractor_count=2,
        seed=7,
        calls=calls,
        elapsed_ms=elapsed_ms,
        prompt_tokens=100,
        completion_tokens=20,
        metadata=metadata,
    )


def test_run_record_jsonl_round_trip_preserves_evidence_and_calls() -> None:
    record = _run(
        run_id="r1",
        success=True,
        calls=(
            CallRecord(
                step_index=1,
                depth=1,
                tool_name="lookup_customer",
                arguments={"customer_id": "000042"},
                primitive_valid=True,
                executed=True,
                execution_success=True,
                oracle_valid=True,
                latency_ms=12.5,
            ),
        ),
    )

    line = record.to_json_line()
    decoded = json.loads(line)

    assert decoded["evidence_kind"] == "model_evaluation"
    assert decoded["calls"][0]["arguments"] == {"customer_id": "000042"}
    assert RunRecord.from_json_line(line) == record


@pytest.mark.parametrize("runner_kind", [RunnerKind.ORACLE, RunnerKind.FAULT_INJECTION])
def test_oracle_and_fault_injection_cannot_be_scientific_evidence(
    runner_kind: RunnerKind,
) -> None:
    with pytest.raises(ValueError, match="infrastructure_validation"):
        _run(
            run_id="invalid",
            success=True,
            calls=(),
            runner_kind=runner_kind,
            evidence_kind=EvidenceKind.MODEL_EVALUATION,
        )


def test_model_evaluation_requires_declared_model_identity() -> None:
    with pytest.raises(ValueError, match="model_id"):
        RunRecord(
            run_id="missing-model",
            task_id="task-missing-model",
            pair_id="pair-missing-model",
            condition=SchemaCondition.ERASED,
            family=TaskFamily.NOMINAL_ID,
            runner_kind=RunnerKind.MODEL,
            evidence_kind=EvidenceKind.MODEL_EVALUATION,
            success=False,
        )


def test_oracle_valid_call_must_also_be_primitive_valid() -> None:
    with pytest.raises(ValueError, match="oracle_valid"):
        CallRecord(
            step_index=1,
            tool_name="lookup",
            oracle_valid=True,
        )


def test_scientific_record_validation_rejects_missing_provenance_and_reserved_seed() -> None:
    base = _run(run_id="valid", success=False, calls=())
    valid = RunRecord.from_dict({**base.to_dict(), "seed": 1000})
    validate_scientific_record(valid, reserved_seed_bounds=(0, 59))

    missing = RunRecord.from_dict(
        {
            **valid.to_dict(),
            "run_id": "missing",
            "metadata": {**valid.metadata, "model_revision": ""},
        }
    )
    with pytest.raises(ValueError, match="model_revision"):
        validate_scientific_record(missing)

    reserved = RunRecord.from_dict(
        {**valid.to_dict(), "run_id": "reserved", "seed": 7}
    )
    with pytest.raises(ValueError, match="reserved"):
        validate_scientific_record(reserved, reserved_seed_bounds=(0, 59))


def test_scientific_record_requires_parsed_calls_and_matching_response_count() -> None:
    base = RunRecord.from_dict(
        {**_run(run_id="complete", success=False, calls=()).to_dict(), "seed": 1000}
    )
    turn = base.metadata["transcript"][0]
    missing_parsed = RunRecord.from_dict(
        {
            **base.to_dict(),
            "run_id": "missing-parsed",
            "metadata": {
                **base.metadata,
                "transcript": [
                    {key: value for key, value in turn.items() if key != "parsed_tool_calls"}
                ],
            },
        }
    )
    with pytest.raises(ValueError, match="parsed_tool_calls"):
        validate_scientific_record(missing_parsed)

    wrong_count = RunRecord.from_dict(
        {
            **base.to_dict(),
            "run_id": "wrong-count",
            "metadata": {**base.metadata, "model_response_count": 2},
        }
    )
    with pytest.raises(ValueError, match="model_response_count"):
        validate_scientific_record(wrong_count)


def test_call_record_rejects_internally_inconsistent_silent_error() -> None:
    with pytest.raises(ValueError, match="silent_error"):
        CallRecord(
            step_index=1,
            tool_name="charge",
            semantic_error=True,
            silent_error=True,
            primitive_valid=True,
            rejected=True,
        )


def test_aggregate_metrics_covers_outcomes_errors_recovery_cost_and_evidence() -> None:
    run_one = _run(
        run_id="r1",
        success=True,
        elapsed_ms=100.0,
        calls=(
            CallRecord(
                step_index=1,
                depth=1,
                tool_name="a",
                primitive_valid=True,
                executed=True,
                execution_success=True,
                latency_ms=10.0,
            ),
            CallRecord(
                step_index=2,
                depth=2,
                tool_name="b",
                primitive_valid=True,
                executed=True,
                execution_success=True,
                semantic_error=True,
                silent_error=True,
                oracle_valid=False,
                latency_ms=20.0,
            ),
            CallRecord(
                step_index=3,
                depth=3,
                tool_name="c",
                primitive_valid=True,
                executed=True,
                execution_success=True,
                propagated_from_step=2,
                latency_ms=30.0,
            ),
        ),
    )
    run_two = _run(
        run_id="r2",
        success=False,
        elapsed_ms=200.0,
        calls=(
            CallRecord(
                step_index=1,
                depth=1,
                tool_name="a",
                primitive_valid=True,
                semantic_error=True,
                rejected=True,
                oracle_valid=False,
                recovery_attempted=True,
                recovery_success=True,
                latency_ms=40.0,
            ),
            CallRecord(
                step_index=2,
                depth=2,
                tool_name="b",
                primitive_valid=True,
                rejected=True,
                oracle_valid=True,
                recovery_attempted=True,
                latency_ms=50.0,
            ),
        ),
    )
    infrastructure = _run(
        run_id="oracle",
        success=True,
        calls=(),
        runner_kind=RunnerKind.ORACLE,
        evidence_kind=EvidenceKind.INFRASTRUCTURE_VALIDATION,
    )

    metrics = aggregate_metrics([run_one, run_two, infrastructure])

    assert metrics.input_run_count == 3
    assert metrics.excluded_run_count == 1
    assert metrics.run_count == 2
    assert metrics.call_count == 5
    assert metrics.primitive_valid_call_count == 5
    assert metrics.primitive_valid_call_rate == pytest.approx(1.0)
    assert metrics.malformed_call_count == 0
    assert metrics.end_to_end_success_rate == pytest.approx(0.5)
    assert metrics.run_semantic_error_rate == pytest.approx(1.0)
    assert metrics.call_semantic_error_rate == pytest.approx(0.4)
    assert metrics.run_silent_error_rate == pytest.approx(0.5)
    assert metrics.call_silent_error_rate == pytest.approx(0.2)
    assert metrics.mean_first_error_depth == pytest.approx(1.5)
    assert metrics.mean_propagation_length == pytest.approx(0.5)
    assert metrics.recovery_success_rate == pytest.approx(0.5)
    assert metrics.false_rejection_count == 1
    assert metrics.false_rejection_rate == pytest.approx(1.0)
    assert metrics.mean_calls_per_run == pytest.approx(2.5)
    assert metrics.mean_run_latency_ms == pytest.approx(150.0)
    assert metrics.mean_call_latency_ms == pytest.approx(30.0)
    assert metrics.total_prompt_tokens == 200
    assert metrics.total_completion_tokens == 40
    assert metrics.total_tokens == 240
    assert metrics.mean_total_tokens_per_run == pytest.approx(120.0)


def test_malformed_attempt_is_reported_without_diluting_semantic_error_rate() -> None:
    record = _run(
        run_id="malformed",
        success=False,
        calls=(
            CallRecord(
                step_index=1,
                tool_name="lookup",
                primitive_valid=True,
                semantic_error=True,
                rejected=True,
                oracle_valid=False,
            ),
            CallRecord(
                step_index=2,
                tool_name="lookup",
                raw_arguments="not-json",
                malformed=True,
                error="invalid JSON arguments",
            ),
        ),
    )

    metrics = aggregate_metrics([record])

    assert metrics.call_count == 2
    assert metrics.primitive_valid_call_count == 1
    assert metrics.call_semantic_error_rate == pytest.approx(1.0)
    assert metrics.malformed_call_count == 1
    assert metrics.malformed_call_rate == pytest.approx(0.5)


def test_aggregate_can_explicitly_select_infrastructure_validation() -> None:
    record = _run(
        run_id="oracle",
        success=True,
        calls=(),
        runner_kind=RunnerKind.ORACLE,
        evidence_kind=EvidenceKind.INFRASTRUCTURE_VALIDATION,
    )

    metrics = aggregate_metrics(
        [record], evidence_kind=EvidenceKind.INFRASTRUCTURE_VALIDATION
    )

    assert metrics.run_count == 1
    assert metrics.end_to_end_success_rate == pytest.approx(1.0)
