"""Command-line interface for generating, running, and gating STEBench."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from .dataset import (
    SPLITS,
    dataset_payload_hash,
    generate_split,
    load_benchmark_config,
    read_tasks_jsonl,
    validate_split,
    write_tasks_jsonl,
)
from .external import (
    EXTERNAL_SPLIT,
    audit_external_split,
    build_external_tasks,
    load_external_config,
    validate_external_split,
)
from .metrics import EvidenceKind, RunRecord
from .model_client import ModelClientError, OpenAICompatibleClient
from .model_registry import load_locked_model_registry
from .prompts import PromptVariant
from .runner import (
    FaultInjection,
    GateStatus,
    ModelRunner,
    OracleReplay,
    RuntimePolicy,
    evaluate_pilot_gate,
    read_run_records,
    summarize_records,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stebench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="generate a benchmark split")
    generate.add_argument("--config", default="configs/benchmark.json")
    generate.add_argument("--split", choices=SPLITS + (EXTERNAL_SPLIT,), required=True)
    generate.add_argument("--external-config", default="configs/external_chains.json")
    generate.add_argument("--output", required=True)
    generate.add_argument("--overwrite", action="store_true")

    validate = subparsers.add_parser("validate", help="validate a task JSONL split")
    validate.add_argument("dataset")
    validate.add_argument("--config", default="configs/benchmark.json")
    validate.add_argument("--split", choices=SPLITS + (EXTERNAL_SPLIT,), required=True)
    validate.add_argument("--external-config", default="configs/external_chains.json")

    validate_models = subparsers.add_parser(
        "validate-models", help="validate the locked three-family model registry"
    )
    validate_models.add_argument("--config", default="configs/benchmark.json")
    validate_models.add_argument("--models-config", default="configs/models.json")

    run_infrastructure = subparsers.add_parser(
        "run-infrastructure",
        help="run oracle and fault probes as non-scientific validation",
    )
    run_infrastructure.add_argument("dataset")
    run_infrastructure.add_argument("--output", required=True)
    run_infrastructure.add_argument("--config", default="configs/benchmark.json")
    run_infrastructure.add_argument("--overwrite", action="store_true")

    run_local = subparsers.add_parser(
        "run-local", help="run tasks against a loopback OpenAI-compatible endpoint"
    )
    run_local.add_argument("dataset")
    run_local.add_argument("--output", required=True)
    run_local.add_argument("--config", default="configs/benchmark.json")
    run_local.add_argument("--models-config", default="configs/models.json")
    run_local.add_argument("--model-key", required=True)
    run_local.add_argument(
        "--split", choices=("pilot", "full", EXTERNAL_SPLIT), required=True
    )
    run_local.add_argument("--external-config", default="configs/external_chains.json")
    run_local.add_argument(
        "--policy", choices=[item.value for item in RuntimePolicy], required=True
    )
    run_local.add_argument(
        "--prompt-variant",
        choices=[item.value for item in PromptVariant],
        default=PromptVariant.BASE.value,
    )
    run_local.add_argument(
        "--condition",
        action="append",
        choices=("erased", "typed", "shuffled"),
        help="repeat to run selected views after validating the complete split",
    )
    run_local.add_argument("--timeout", type=float, default=60.0)
    run_local.add_argument("--api-key-env")
    run_local.add_argument("--limit", type=int)
    run_local.add_argument("--overwrite", action="store_true")
    run_local.add_argument(
        "--resume",
        action="store_true",
        help=(
            "reuse verified records from an existing output file and run only "
            "the remaining tasks; interrupted or endpoint-failed records are "
            "re-executed"
        ),
    )

    summarize = subparsers.add_parser("summarize", help="aggregate RunRecord JSONL")
    summarize.add_argument("runs")
    summarize.add_argument("--config", default="configs/benchmark.json")
    summarize.add_argument(
        "--evidence-kind",
        choices=[item.value for item in EvidenceKind],
        default=EvidenceKind.MODEL_EVALUATION.value,
    )
    summarize.add_argument("--output")

    pilot_gate = subparsers.add_parser(
        "pilot-gate", help="apply preregistered pilot stopping rules"
    )
    pilot_gate.add_argument("runs")
    pilot_gate.add_argument("--config", default="configs/benchmark.json")
    pilot_gate.add_argument("--models-config", default="configs/models.json")
    pilot_gate.add_argument("--output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generate":
            return _generate(args)
        if args.command == "validate":
            return _validate(args)
        if args.command == "validate-models":
            return _validate_models(args)
        if args.command == "run-infrastructure":
            return _run_infrastructure(args)
        if args.command == "run-local":
            return _run_local(args)
        if args.command == "summarize":
            return _summarize(args)
        if args.command == "pilot-gate":
            return _pilot_gate(args)
    except (FileExistsError, FileNotFoundError, ModelClientError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    raise RuntimeError(f"unhandled command: {args.command}")


def _generate(args: argparse.Namespace) -> int:
    if args.split == EXTERNAL_SPLIT:
        external_config = load_external_config(args.external_config)
        tasks = build_external_tasks(external_config)
        audit = audit_external_split(tasks, external_config)
        count = write_tasks_jsonl(args.output, tasks, overwrite=args.overwrite)
        audit_path = Path(str(args.output) + ".audit.json")
        audit_path.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _print_json(
            {
                "command": "generate",
                "split": args.split,
                "output": str(Path(args.output)),
                "audit_output": str(audit_path),
                "instance_count": count,
                "base_task_count": count // 3,
            }
        )
        return 0
    config = load_benchmark_config(args.config)
    tasks = generate_split(config, args.split)
    count = write_tasks_jsonl(args.output, tasks, overwrite=args.overwrite)
    _print_json(
        {
            "command": "generate",
            "split": args.split,
            "output": str(Path(args.output)),
            "instance_count": count,
            "base_task_count": count // len(config["conditions"]),
        }
    )
    return 0


def _validate(args: argparse.Namespace) -> int:
    if args.split == EXTERNAL_SPLIT:
        external_config = load_external_config(args.external_config)
        summary = validate_external_split(read_tasks_jsonl(args.dataset), external_config)
        _print_json({"command": "validate", **summary})
        return 0
    config = load_benchmark_config(args.config)
    summary = validate_split(read_tasks_jsonl(args.dataset), config, args.split)
    _print_json({"command": "validate", **summary})
    return 0


def _validate_models(args: argparse.Namespace) -> int:
    config = load_benchmark_config(args.config)
    registry = load_locked_model_registry(args.models_config, config)
    _print_json(
        {
            "command": "validate-models",
            "status": "locked",
            "locked_at_utc": registry.locked_at_utc,
            "registry_hash": registry.registry_hash,
            "model_count": len(registry.models),
            "models": [
                {
                    "key": model.key,
                    "model_id": model.model_id,
                    "model_family": model.model_family,
                    "parameter_count_b": model.parameter_count_b,
                    "model_revision": model.model_revision,
                    "model_config_hash": model.config_hash,
                }
                for model in registry.models
            ],
        }
    )
    return 0


def _run_infrastructure(args: argparse.Namespace) -> int:
    config = load_benchmark_config(args.config)
    tasks = read_tasks_jsonl(args.dataset)
    validate_split(tasks, config, "infrastructure")
    oracle = OracleReplay()
    fault = FaultInjection()
    records = tuple(
        record
        for task in tasks
        for record in (oracle.run(task), fault.run(task))
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    with destination.open(mode, encoding="utf-8") as stream:
        for record in records:
            stream.write(record.to_json_line())
            stream.write("\n")
    summary = summarize_records(
        records, evidence_kind=EvidenceKind.INFRASTRUCTURE_VALIDATION
    )
    _print_json(
        {
            "command": "run-infrastructure",
            "output": str(destination),
            "oracle_record_count": sum(
                record.runner_kind.value == "oracle" for record in records
            ),
            "fault_record_count": sum(
                record.runner_kind.value == "fault_injection" for record in records
            ),
            "all_checks_passed": all(record.success for record in records),
            "aggregate": summary["aggregate"],
        }
    )
    return 0 if all(record.success for record in records) else 2


def _run_local(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    config = load_benchmark_config(args.config)
    tasks = read_tasks_jsonl(args.dataset)
    if args.split == EXTERNAL_SPLIT:
        validate_external_split(tasks, load_external_config(args.external_config))
    else:
        validate_split(tasks, config, args.split)
    dataset_hash = dataset_payload_hash(tasks)
    registry = load_locked_model_registry(args.models_config, config)
    locked_model = registry.select(args.model_key)
    if args.condition:
        selected_conditions = set(args.condition)
        tasks = tuple(
            task for task in tasks if task.condition.value in selected_conditions
        )
    if args.limit is not None:
        tasks = tasks[: args.limit]
    api_key = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if api_key is None:
            raise ValueError(f"environment variable {args.api_key_env!r} is not set")
    client = OpenAICompatibleClient(
        locked_model.endpoint_url,
        model=locked_model.model_id,
        timeout_seconds=args.timeout,
        api_key=api_key,
    )
    runner = ModelRunner(
        client,
        policy=args.policy,
        benchmark_config=config,
        locked_model=locked_model,
        model_registry_hash=registry.registry_hash,
        dataset_hash=dataset_hash,
        prompt_variant=args.prompt_variant,
    )

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")

    reused_records: tuple[RunRecord, ...] = ()
    rerun_count = 0
    dropped_truncated_lines = 0
    if args.resume and destination.exists():
        reused_records, rerun_count, dropped_truncated_lines = _load_resumable_records(
            destination,
            tasks=tasks,
            dataset_hash=dataset_hash,
            registry_hash=registry.registry_hash,
            locked_model=locked_model,
            inference_config_hash=runner.inference_config_hash,
            policy=args.policy,
        )
        completed_ids = {record.task_id for record in reused_records}
        pending = tuple(task for task in tasks if task.task_id not in completed_ids)
        rewrite = destination.with_name(destination.name + ".resume-tmp")
        with rewrite.open("w", encoding="utf-8") as stream:
            for record in reused_records:
                stream.write(record.to_json_line())
                stream.write("\n")
        os.replace(rewrite, destination)
        mode = "a"
    else:
        pending = tasks
        mode = "w" if args.overwrite else "x"

    completed = 0
    with destination.open(mode, encoding="utf-8") as stream:
        for task in pending:
            record = runner.run(task)
            stream.write(record.to_json_line())
            stream.write("\n")
            stream.flush()
            completed += 1
    _print_json(
        {
            "command": "run-local",
            "model": locked_model.model_id,
            "model_key": locked_model.key,
            "policy": args.policy,
            "prompt_variant": args.prompt_variant,
            "conditions": args.condition or ["erased", "typed", "shuffled"],
            "record_count": len(reused_records) + completed,
            "new_record_count": completed,
            "resumed_record_count": len(reused_records),
            "rerun_after_interruption": rerun_count,
            "dropped_truncated_lines": dropped_truncated_lines,
            "output": str(destination),
        }
    )
    return 0


def _load_resumable_records(
    path: Path,
    *,
    tasks: Sequence[Any],
    dataset_hash: str,
    registry_hash: str,
    locked_model: Any,
    inference_config_hash: str,
    policy: str,
) -> tuple[tuple[RunRecord, ...], int, int]:
    """Fail-closed selection of records that may be reused across a resume.

    A record is reusable only when every provenance hash matches the current
    run context exactly. A record whose error marks an endpoint failure is
    re-executed. Only a truncated final line (an interrupted write) may be
    dropped; corruption anywhere else refuses the resume.
    """

    valid_task_ids = {task.task_id for task in tasks}
    lines = path.read_text(encoding="utf-8").splitlines()
    parsed: list[RunRecord] = []
    dropped_truncated_lines = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            parsed.append(RunRecord.from_json_line(line))
        except ValueError as error:
            if index == len(lines) - 1:
                dropped_truncated_lines = 1
                break
            raise ValueError(
                f"cannot resume {path}: corrupt record at line {index + 1}: {error}"
            ) from error

    reused: list[RunRecord] = []
    rerun_count = 0
    seen: set[str] = set()
    for record in parsed:
        if record.task_id in seen:
            raise ValueError(
                f"cannot resume {path}: duplicate record for task {record.task_id}"
            )
        seen.add(record.task_id)
        if record.task_id not in valid_task_ids:
            raise ValueError(
                f"cannot resume {path}: record {record.task_id} is not part of "
                "the selected tasks"
            )
        if record.evidence_kind is not EvidenceKind.MODEL_EVALUATION:
            raise ValueError(
                f"cannot resume {path}: record {record.task_id} is not model evaluation"
            )
        if record.method != RuntimePolicy(policy).value:
            raise ValueError(
                f"cannot resume {path}: record {record.task_id} used policy "
                f"{record.method!r}, current run uses {policy!r}"
            )
        for key, expected in (
            ("dataset_hash", dataset_hash),
            ("model_registry_hash", registry_hash),
            ("model_config_hash", locked_model.config_hash),
            ("inference_config_hash", inference_config_hash),
        ):
            if record.metadata.get(key) != expected:
                raise ValueError(
                    f"cannot resume {path}: record {record.task_id} {key} "
                    "disagrees with the current run context"
                )
        if record.error is not None and "endpoint" in record.error:
            rerun_count += 1
            continue
        reused.append(record)
    return tuple(reused), rerun_count, dropped_truncated_lines


def _summarize(args: argparse.Namespace) -> int:
    config = load_benchmark_config(args.config)
    summary = summarize_records(
        read_run_records(args.runs),
        evidence_kind=EvidenceKind(args.evidence_kind),
        benchmark_config=config,
    )
    _write_or_print(summary, args.output)
    return 0


def _pilot_gate(args: argparse.Namespace) -> int:
    config = load_benchmark_config(args.config)
    registry = load_locked_model_registry(args.models_config, config)
    result = evaluate_pilot_gate(
        read_run_records(args.runs), config, registry
    )
    _write_or_print(result.to_dict(), args.output)
    if result.status is GateStatus.PASS:
        return 0
    if result.status is GateStatus.FAIL:
        return 2
    return 3


def _write_or_print(payload: dict[str, Any], output: str | None) -> None:
    if output:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    else:
        _print_json(payload)


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    raise SystemExit(main())
