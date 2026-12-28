"""Dependency-free paired statistical tests used by STEBench."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import fmean
from typing import Iterable, Literal

from .metrics import EvidenceKind, RunRecord, validate_scientific_record

DEFAULT_RANDOM_SEED = 20260715


@dataclass(frozen=True, slots=True)
class PairedBootstrapResult:
    """Percentile bootstrap interval for treatment minus control."""

    estimate: float
    lower: float
    upper: float
    confidence_level: float
    n_pairs: int
    n_resamples: int
    seed: int


@dataclass(frozen=True, slots=True)
class McNemarExactResult:
    """Two-sided exact McNemar result for paired binary outcomes."""

    n_pairs: int
    control_failure_treatment_success: int
    control_success_treatment_failure: int
    discordant_pairs: int
    p_value: float


@dataclass(frozen=True, slots=True)
class HolmResult:
    """One labelled p-value after Holm family-wise error correction."""

    label: str
    p_value: float
    adjusted_p_value: float
    reject: bool


@dataclass(frozen=True, slots=True)
class RecordPair:
    """One verified pair of run records for a declared comparison."""

    key: tuple[str, str]
    control: RunRecord
    treatment: RunRecord


@dataclass(frozen=True, slots=True)
class PairedRecordResult:
    outcome: str
    n_pairs: int
    bootstrap: PairedBootstrapResult
    mcnemar: McNemarExactResult


def paired_bootstrap_ci(
    control: Iterable[int | float],
    treatment: Iterable[int | float],
    *,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = DEFAULT_RANDOM_SEED,
) -> PairedBootstrapResult:
    """Bootstrap a paired mean difference while preserving pair alignment."""

    control_values, treatment_values = _paired_numeric_values(control, treatment)
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int):
        raise TypeError("n_resamples must be an integer")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    differences = tuple(
        treated - baseline
        for baseline, treated in zip(control_values, treatment_values, strict=True)
    )
    estimate = fmean(differences)
    random_source = random.Random(seed)
    n_pairs = len(differences)
    samples = [
        fmean(differences[random_source.randrange(n_pairs)] for _ in range(n_pairs))
        for _ in range(n_resamples)
    ]
    samples.sort()
    alpha = (1.0 - confidence_level) / 2.0
    return PairedBootstrapResult(
        estimate=estimate,
        lower=_quantile(samples, alpha),
        upper=_quantile(samples, 1.0 - alpha),
        confidence_level=confidence_level,
        n_pairs=n_pairs,
        n_resamples=n_resamples,
        seed=seed,
    )


def mcnemar_exact(
    control: Iterable[bool | int], treatment: Iterable[bool | int]
) -> McNemarExactResult:
    """Compute a two-sided exact McNemar p-value with no approximation."""

    control_values = _binary_values(control, "control")
    treatment_values = _binary_values(treatment, "treatment")
    _validate_pair_lengths(control_values, treatment_values)
    control_failure_treatment_success = sum(
        not baseline and treated
        for baseline, treated in zip(
            control_values, treatment_values, strict=True
        )
    )
    control_success_treatment_failure = sum(
        baseline and not treated
        for baseline, treated in zip(
            control_values, treatment_values, strict=True
        )
    )
    discordant = (
        control_failure_treatment_success + control_success_treatment_failure
    )
    if discordant == 0:
        p_value = 1.0
    else:
        smaller = min(
            control_failure_treatment_success, control_success_treatment_failure
        )
        tail_numerator = sum(math.comb(discordant, k) for k in range(smaller + 1))
        p_value = min(1.0, 2.0 * tail_numerator / (1 << discordant))

    return McNemarExactResult(
        n_pairs=len(control_values),
        control_failure_treatment_success=control_failure_treatment_success,
        control_success_treatment_failure=control_success_treatment_failure,
        discordant_pairs=discordant,
        p_value=p_value,
    )


def holm_adjust(
    p_values: Iterable[tuple[str, float]], *, alpha: float = 0.05
) -> tuple[HolmResult, ...]:
    """Adjust a labelled family of p-values using Holm's step-down method."""

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    entries = tuple(p_values)
    if not entries:
        raise ValueError("p_values must not be empty")
    labels = [label for label, _ in entries]
    if any(not label for label in labels) or len(labels) != len(set(labels)):
        raise ValueError("p-value labels must be nonempty and unique")
    for _, value in entries:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("p-values must be numeric")
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("p-values must be finite and between 0 and 1")

    ordered = sorted(entries, key=lambda item: item[1])
    family_size = len(ordered)
    adjusted_by_label: dict[str, float] = {}
    rejected_by_label: dict[str, bool] = {}
    running_max = 0.0
    continue_rejecting = True
    for rank, (label, value) in enumerate(ordered):
        multiplier = family_size - rank
        running_max = max(running_max, min(1.0, value * multiplier))
        adjusted_by_label[label] = running_max
        reject = continue_rejecting and value <= alpha / multiplier
        rejected_by_label[label] = reject
        if not reject:
            continue_rejecting = False

    return tuple(
        HolmResult(
            label=label,
            p_value=float(value),
            adjusted_p_value=adjusted_by_label[label],
            reject=rejected_by_label[label],
        )
        for label, value in entries
    )


def align_run_records(
    control: Iterable[RunRecord], treatment: Iterable[RunRecord]
) -> tuple[RecordPair, ...]:
    """Align model records by identity, rejecting missing or duplicate pairs."""

    control_index = _record_index(control, "control")
    treatment_index = _record_index(treatment, "treatment")
    if set(control_index) != set(treatment_index):
        missing_treatment = sorted(set(control_index) - set(treatment_index))
        missing_control = sorted(set(treatment_index) - set(control_index))
        raise ValueError(
            "paired record keys differ; "
            f"missing treatment={missing_treatment}, missing control={missing_control}"
        )

    pairs: list[RecordPair] = []
    for key in sorted(control_index):
        baseline = control_index[key]
        treated = treatment_index[key]
        identity_fields = (
            "pair_id",
            "model_id",
            "family",
            "depth",
            "distractor_count",
            "seed",
        )
        if any(
            getattr(baseline, name) != getattr(treated, name)
            for name in identity_fields
        ):
            raise ValueError(f"paired records disagree on task identity for key {key}")
        provenance_fields = (
            "source_revision",
            "model_revision",
            "model_family",
            "parameter_count_b",
            "model_registry_hash",
            "model_config_hash",
            "inference_config_hash",
            "benchmark_config_hash",
            "dataset_hash",
            "pair_task_hash",
            "runtime_policy_version",
            "prompt_variant",
            "endpoint_url",
        )
        if any(
            baseline.metadata.get(name) != treated.metadata.get(name)
            for name in provenance_fields
        ):
            raise ValueError(f"paired records disagree on provenance for key {key}")
        pairs.append(RecordPair(key, baseline, treated))
    return tuple(pairs)


def compare_paired_run_records(
    control: Iterable[RunRecord],
    treatment: Iterable[RunRecord],
    *,
    outcome: Literal["success", "semantic_error", "silent_error"],
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = DEFAULT_RANDOM_SEED,
) -> PairedRecordResult:
    """Compute a paired effect and exact test from identity-checked records."""

    pairs = align_run_records(control, treatment)
    baseline_values = [_binary_outcome(pair.control, outcome) for pair in pairs]
    treatment_values = [_binary_outcome(pair.treatment, outcome) for pair in pairs]
    return PairedRecordResult(
        outcome=outcome,
        n_pairs=len(pairs),
        bootstrap=paired_bootstrap_ci(
            baseline_values,
            treatment_values,
            confidence_level=confidence_level,
            n_resamples=n_resamples,
            seed=seed,
        ),
        mcnemar=mcnemar_exact(baseline_values, treatment_values),
    )


def _record_index(
    records: Iterable[RunRecord], side: str
) -> dict[tuple[str, str], RunRecord]:
    result: dict[tuple[str, str], RunRecord] = {}
    for record in records:
        if record.evidence_kind is not EvidenceKind.MODEL_EVALUATION:
            raise ValueError(f"{side} contains non-model evidence: {record.run_id}")
        validate_scientific_record(record)
        if record.model_id is None:
            raise ValueError(f"{side} record has no model_id: {record.run_id}")
        key = (record.model_id, record.pair_id)
        if key in result:
            raise ValueError(f"duplicate {side} paired record key: {key}")
        result[key] = record
    if not result:
        raise ValueError(f"{side} records must not be empty")
    return result


def _binary_outcome(
    record: RunRecord,
    outcome: Literal["success", "semantic_error", "silent_error"],
) -> bool:
    if outcome == "success":
        return record.success
    if outcome == "semantic_error":
        return any(call.semantic_error for call in record.calls)
    if outcome == "silent_error":
        return any(call.silent_error for call in record.calls)
    raise ValueError(f"unsupported paired outcome: {outcome}")


def _paired_numeric_values(
    control: Iterable[int | float], treatment: Iterable[int | float]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    control_values = tuple(float(value) for value in control)
    treatment_values = tuple(float(value) for value in treatment)
    _validate_pair_lengths(control_values, treatment_values)
    for value in (*control_values, *treatment_values):
        if not math.isfinite(value):
            raise ValueError("paired values must be finite")
    return control_values, treatment_values


def _binary_values(values: Iterable[bool | int], name: str) -> tuple[bool, ...]:
    result: list[bool] = []
    for value in values:
        if isinstance(value, bool):
            result.append(value)
        elif isinstance(value, int) and value in (0, 1):
            result.append(bool(value))
        else:
            raise ValueError(f"{name} outcomes must be bool or 0/1")
    return tuple(result)


def _validate_pair_lengths(control: tuple, treatment: tuple) -> None:
    if len(control) != len(treatment):
        raise ValueError("paired inputs must have the same length")
    if not control:
        raise ValueError("paired inputs must not be empty")


def _quantile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return sorted_values[lower_index]
    weight = position - lower_index
    return (
        sorted_values[lower_index] * (1.0 - weight)
        + sorted_values[upper_index] * weight
    )
