"""External-validity split: build, pairing, provenance, and control tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from stebench.dataset import dataset_payload_hash, pair_payload_hash, task_to_dict
from stebench.environment import execute_reference_trace
from stebench.external import (
    audit_external_split,
    build_external_tasks,
    load_external_config,
    validate_external_split,
)
from stebench.generator import _NOMINAL_NAMES
from stebench.types import SchemaCondition

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "external_chains.json"


@pytest.fixture(scope="module")
def external_config():
    return load_external_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def external_tasks(external_config):
    return build_external_tasks(external_config)


def test_spec_declares_fifty_chains(external_config):
    assert external_config["chain_count"] == 50
    assert len(external_config["chains"]) == 50


def test_build_and_validate(external_config, external_tasks):
    summary = validate_external_split(external_tasks, external_config)
    assert summary["base_task_count"] == 50
    assert summary["instance_count"] == 150
    assert summary["condition_counts"] == {"erased": 50, "typed": 50, "shuffled": 50}
    assert sorted(summary["families"]) == ["nominal_id", "unit"]


def test_build_is_deterministic(external_config, external_tasks):
    rebuilt = build_external_tasks(external_config)
    assert dataset_payload_hash(rebuilt) == dataset_payload_hash(external_tasks)


def test_pairs_differ_only_by_condition(external_tasks):
    by_pair: dict[str, list] = {}
    for task in external_tasks:
        by_pair.setdefault(task.pair_id, []).append(task)
    for views in by_pair.values():
        assert len({pair_payload_hash(view) for view in views}) == 1
        for view in views:
            payload = task_to_dict(view)
            assert payload["task_id"] == f"{view.pair_id}:{view.condition.value}"


def test_erased_view_has_no_semantic_annotations(external_tasks):
    for task in external_tasks:
        if task.condition is not SchemaCondition.ERASED:
            continue
        for schema in task.public_tool_schemas():
            for prop in schema["inputSchema"]["properties"].values():
                assert not any(key.startswith("x-") for key in prop)
            for prop in schema["outputSchema"]["properties"].values():
                assert not any(key.startswith("x-") for key in prop)


def test_reference_traces_complete_on_every_view(external_tasks):
    for task in external_tasks:
        trace = execute_reference_trace(task)
        assert trace.completed, task.task_id
        assert trace.target_matched, task.task_id


def test_labels_unseen_by_core_generator(external_tasks):
    core = set(_NOMINAL_NAMES)
    for task in external_tasks:
        for label in (
            task.metadata["chain_semantic_types"]
            + task.metadata["distractor_semantic_types"]
        ):
            assert label not in core
            assert not label.startswith("Mass[")


def test_seeds_disjoint_from_core_splits(external_tasks):
    seeds = {task.seed for task in external_tasks}
    assert seeds == set(range(3000, 3050))
    for reserved in (range(0, 60), range(1000, 1060), range(2000, 2360)):
        assert not seeds & set(reserved)


def test_audit_report_records_protocol_fields(external_config, external_tasks):
    audit = audit_external_split(external_tasks, external_config)
    assert len(audit["chains"]) == 50
    for entry in audit["chains"]:
        assert entry["source_url"]
        assert entry["license"] == "Apache-2.0"
        assert entry["original_tools"]
        assert entry["original_fields"]
        assert entry["semantic_type_mapping"]
        assert entry["simulator_operation"] in {"derive_identifier", "scale"}
        assert entry["same_primitive_reason"]
        assert entry["adaptation_notes"]
