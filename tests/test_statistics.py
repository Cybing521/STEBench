import pytest

from stebench.metrics import EvidenceKind, RunRecord, RunnerKind
from stebench.statistics import (
    align_run_records,
    compare_paired_run_records,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap_ci,
)
from stebench.types import SchemaCondition, TaskFamily


def test_paired_bootstrap_is_reproducible_and_uses_treatment_minus_control() -> None:
    control = [0.0, 0.0, 1.0, 1.0]
    treatment = [1.0, 1.0, 1.0, 1.0]

    first = paired_bootstrap_ci(control, treatment, n_resamples=2_000, seed=73)
    second = paired_bootstrap_ci(control, treatment, n_resamples=2_000, seed=73)

    assert first == second
    assert first.estimate == pytest.approx(0.5)
    assert first.lower <= first.estimate <= first.upper
    assert first.seed == 73


def test_paired_bootstrap_constant_effect_has_degenerate_interval() -> None:
    result = paired_bootstrap_ci([1, 2, 3], [2, 3, 4], seed=1)

    assert result.estimate == pytest.approx(1.0)
    assert result.lower == pytest.approx(1.0)
    assert result.upper == pytest.approx(1.0)


def test_exact_mcnemar_uses_two_sided_binomial_probability() -> None:
    control = [False, False, False, False]
    treatment = [True, True, True, True]

    result = mcnemar_exact(control, treatment)

    assert result.control_failure_treatment_success == 4
    assert result.control_success_treatment_failure == 0
    assert result.discordant_pairs == 4
    assert result.p_value == pytest.approx(0.125)


def test_exact_mcnemar_returns_one_without_discordant_pairs() -> None:
    result = mcnemar_exact([False, True], [False, True])

    assert result.discordant_pairs == 0
    assert result.p_value == pytest.approx(1.0)


@pytest.mark.parametrize(
    "function",
    [
        lambda: paired_bootstrap_ci([0.0], [0.0, 1.0]),
        lambda: mcnemar_exact([True], [True, False]),
    ],
)
def test_paired_statistics_reject_misaligned_inputs(function) -> None:
    with pytest.raises(ValueError, match="same length"):
        function()


def _record(
    run_id: str,
    pair_id: str,
    condition: SchemaCondition,
    success: bool,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        task_id=f"{pair_id}:{condition.value}",
        pair_id=pair_id,
        condition=condition,
        family=TaskFamily.NOMINAL_ID,
        runner_kind=RunnerKind.MODEL,
        evidence_kind=EvidenceKind.MODEL_EVALUATION,
        success=success,
        model_id="model-a",
        depth=2,
        distractor_count=0,
        seed=int(pair_id.removeprefix("pair-")),
        metadata={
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
        },
    )


def test_holm_adjustment_is_monotone_and_preserves_input_labels() -> None:
    results = holm_adjust([("a", 0.01), ("b", 0.04), ("c", 0.03)])

    assert [item.label for item in results] == ["a", "b", "c"]
    assert [item.adjusted_p_value for item in results] == pytest.approx(
        [0.03, 0.06, 0.06]
    )
    assert [item.reject for item in results] == [True, False, False]


def test_record_pairing_aligns_by_model_and_pair_id_not_input_order() -> None:
    control = [
        _record("c1", "pair-1", SchemaCondition.TYPED, True),
        _record("c2", "pair-2", SchemaCondition.TYPED, False),
    ]
    treatment = [
        _record("t2", "pair-2", SchemaCondition.ERASED, True),
        _record("t1", "pair-1", SchemaCondition.ERASED, True),
    ]

    result = compare_paired_run_records(
        control, treatment, outcome="success", n_resamples=200, seed=3
    )

    assert result.n_pairs == 2
    assert result.bootstrap.estimate == pytest.approx(0.5)


def test_record_pairing_rejects_missing_or_duplicate_pairs() -> None:
    control = [_record("c1", "pair-1", SchemaCondition.TYPED, True)]
    with pytest.raises(ValueError, match="keys differ"):
        align_run_records(
            control,
            [_record("t2", "pair-2", SchemaCondition.ERASED, True)],
        )
    with pytest.raises(ValueError, match="duplicate"):
        align_run_records(
            [*control, _record("c1b", "pair-1", SchemaCondition.TYPED, False)],
            [_record("t1", "pair-1", SchemaCondition.ERASED, True)],
        )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("source_revision", "9" * 64),
        ("model_revision", "revision-b"),
        ("model_config_hash", "8" * 64),
        ("inference_config_hash", "d" * 64),
        ("dataset_hash", "e" * 64),
        ("pair_task_hash", "f" * 64),
        ("endpoint_url", "http://127.0.0.1:9000/v1/chat/completions"),
    ],
)
def test_record_pairing_rejects_provenance_changes(
    field: str, replacement: str
) -> None:
    control = _record("c1", "pair-1", SchemaCondition.TYPED, True)
    treatment = _record("t1", "pair-1", SchemaCondition.ERASED, True)
    changed = RunRecord.from_dict(
        {
            **treatment.to_dict(),
            "metadata": {**treatment.metadata, field: replacement},
        }
    )

    with pytest.raises(ValueError, match="provenance"):
        align_run_records([control], [changed])
