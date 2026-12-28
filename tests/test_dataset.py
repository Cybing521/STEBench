from collections import Counter

import pytest

from stebench.dataset import (
    benchmark_config_hash,
    dataset_payload_hash,
    generate_split,
    load_benchmark_config,
    pair_payload_hash,
    read_tasks_jsonl,
    task_payload_hash,
    task_from_dict,
    task_to_dict,
    validate_split,
    write_tasks_jsonl,
)
from stebench.generator import generate_task_triplet


CONFIG_PATH = "configs/benchmark.json"


@pytest.mark.parametrize("family", ["nominal_id", "unit"])
def test_task_json_round_trip_preserves_all_nested_types(family: str) -> None:
    for original in generate_task_triplet(1234, family, 6, 4):
        restored = task_from_dict(task_to_dict(original))

        assert restored == original
        assert restored.tools[0].parameters[0].semantic_type == (
            original.tools[0].parameters[0].semantic_type
        )
        assert restored.reference_calls == original.reference_calls


def test_task_jsonl_round_trip_is_lossless(tmp_path) -> None:
    tasks = generate_task_triplet(2000, "unit", 4, 2)
    path = tmp_path / "tasks.jsonl"

    assert write_tasks_jsonl(path, tasks) == 3
    assert read_tasks_jsonl(path) == tasks
    with pytest.raises(FileExistsError):
        write_tasks_jsonl(path, tasks)


@pytest.mark.parametrize(
    ("split", "base_count", "instance_count", "seed_min", "seed_max"),
    [
        ("infrastructure", 60, 180, 0, 59),
        ("pilot", 60, 180, 1000, 1059),
        ("full", 360, 1080, 2000, 2359),
    ],
)
def test_config_generates_exact_split_sizes_and_seed_ranges(
    split: str,
    base_count: int,
    instance_count: int,
    seed_min: int,
    seed_max: int,
) -> None:
    config = load_benchmark_config(CONFIG_PATH)

    tasks = generate_split(config, split)
    summary = validate_split(tasks, config, split)

    assert len(tasks) == instance_count
    assert len({task.pair_id for task in tasks}) == base_count
    assert len({task.task_id for task in tasks}) == instance_count
    assert summary["seed_min"] == seed_min
    assert summary["seed_max"] == seed_max
    assert summary["condition_counts"] == {
        "erased": base_count,
        "shuffled": base_count,
        "typed": base_count,
    }


@pytest.mark.parametrize(("split", "per_cell"), [("pilot", 5), ("full", 20)])
def test_model_splits_have_exact_factorial_cell_counts(
    split: str, per_cell: int
) -> None:
    config = load_benchmark_config(CONFIG_PATH)
    tasks = generate_split(config, split)
    erased = [task for task in tasks if task.condition.value == "erased"]

    counts = Counter(
        (task.family.value, task.depth, task.distractor_count) for task in erased
    )

    assert counts
    assert set(counts.values()) == {per_cell}


def test_validation_rejects_infrastructure_seed_in_pilot() -> None:
    config = load_benchmark_config(CONFIG_PATH)
    infrastructure_pair = generate_split(config, "infrastructure")[:3]
    pilot = list(generate_split(config, "pilot"))
    pilot[:3] = infrastructure_pair

    with pytest.raises(ValueError):
        validate_split(pilot, config, "pilot")


def test_scientific_hashes_bind_exact_task_pair_dataset_and_config() -> None:
    config = load_benchmark_config(CONFIG_PATH)
    tasks = generate_task_triplet(2000, "unit", 4, 2)

    assert len({task_payload_hash(task) for task in tasks}) == 3
    assert len({pair_payload_hash(task) for task in tasks}) == 1
    assert dataset_payload_hash(tasks) != dataset_payload_hash(reversed(tasks))
    assert len(benchmark_config_hash(config)) == 64
