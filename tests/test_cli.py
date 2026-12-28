import json
from unittest.mock import patch

from stebench.cli import main
from stebench.dataset import write_tasks_jsonl
from stebench.dataset import generate_split, load_benchmark_config
from stebench.generator import generate_task_triplet
from stebench.metrics import CallRecord, EvidenceKind, RunRecord, RunnerKind
from stebench.model_client import ChatCompletion, ParsedToolCall
from stebench.runner import read_run_records
from stebench.types import SchemaCondition, TaskFamily


CONFIG = "configs/benchmark.json"


def _write_locked_registry(path, *, model_id: str, endpoint_url: str) -> None:
    models = []
    for index, family in enumerate(("family-a", "family-b", "family-c"), start=1):
        models.append(
            {
                "key": f"model-{index}",
                "model_id": model_id if index == 1 else f"local/model-{index}",
                "model_family": family,
                "parameter_count_b": 7.0 + index,
                "model_revision": f"revision-{index}",
                "endpoint_url": endpoint_url.replace("8000", str(7999 + index)),
                "chat_template": {
                    "source": "tokenizer_config.json::chat_template",
                    "sha256": f"{index}" * 64,
                },
                "quantization": {
                    "method": "gguf",
                    "bits": 4,
                    "artifact": f"model-{index}.gguf",
                    "artifact_revision": f"artifact-revision-{index}",
                },
                "serving": {
                    "engine": "llama.cpp",
                    "version": "test",
                    "launch_args": ["--jinja"],
                },
            }
        )
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "locked",
                "locked_at_utc": "2026-07-15T00:00:00Z",
                "models": models,
            }
        ),
        encoding="utf-8",
    )


def test_generate_and_validate_commands_report_exact_pilot_size(
    tmp_path, capsys
) -> None:
    dataset = tmp_path / "pilot.jsonl"

    assert main(
        [
            "generate",
            "--config",
            CONFIG,
            "--split",
            "pilot",
            "--output",
            str(dataset),
        ]
    ) == 0
    generated = json.loads(capsys.readouterr().out)
    assert generated["base_task_count"] == 60
    assert generated["instance_count"] == 180

    assert main(
        [
            "validate",
            str(dataset),
            "--config",
            CONFIG,
            "--split",
            "pilot",
        ]
    ) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["base_task_count"] == 60
    assert validated["instance_count"] == 180


def test_run_infrastructure_writes_oracle_and_fault_records(tmp_path, capsys) -> None:
    config = load_benchmark_config(CONFIG)
    tasks = generate_split(config, "infrastructure")
    dataset = tmp_path / "infrastructure.jsonl"
    output = tmp_path / "infrastructure-runs.jsonl"
    write_tasks_jsonl(dataset, tasks)

    exit_code = main(
        [
            "run-infrastructure",
            str(dataset),
            "--output",
            str(output),
            "--config",
            CONFIG,
        ]
    )

    result = json.loads(capsys.readouterr().out)
    records = read_run_records(output)
    assert exit_code == 0
    assert result["all_checks_passed"]
    assert result["oracle_record_count"] == 180
    assert result["fault_record_count"] == 180
    assert len(records) == 360


class _LocalAgent:
    model = "local/cli-test"
    endpoint = "http://127.0.0.1:8000/v1/chat/completions"

    def __init__(self, task) -> None:
        self._calls = list(task.reference_calls)
        self._turn = 0

    def complete(self, messages, **kwargs):
        call = self._calls.pop(0)
        self._turn += 1
        call_id = f"call-{self._turn}"
        raw_arguments = json.dumps(call.arguments)
        raw_message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": call.tool_name,
                        "arguments": raw_arguments,
                    },
                }
            ],
        }
        return ChatCompletion(
            content=None,
            tool_calls=(
                ParsedToolCall(
                    call_id, call.tool_name, call.arguments, raw_arguments, None
                ),
            ),
            finish_reason="tool_calls",
            response_id=f"response-{self._turn}",
            model=self.model,
            prompt_tokens=2,
            completion_tokens=1,
            total_tokens=3,
            latency_ms=1.0,
            raw_message=raw_message,
            raw_response={
                "id": f"response-{self._turn}",
                "model": self.model,
                "choices": [{"message": raw_message}],
            },
        )


def test_run_local_writes_only_actual_model_record(tmp_path, capsys) -> None:
    tasks = generate_split(load_benchmark_config(CONFIG), "pilot")
    task = tasks[0]
    dataset = tmp_path / "one-task.jsonl"
    output = tmp_path / "runs.jsonl"
    models_config = tmp_path / "models.json"
    write_tasks_jsonl(dataset, tasks)
    agent = _LocalAgent(task)
    _write_locked_registry(
        models_config, model_id=agent.model, endpoint_url=agent.endpoint
    )

    with patch("stebench.cli.OpenAICompatibleClient", return_value=agent):
        exit_code = main(
            [
                "run-local",
                str(dataset),
                "--output",
                str(output),
                "--config",
                CONFIG,
                "--models-config",
                str(models_config),
                "--model-key",
                "model-1",
                "--split",
                "pilot",
                "--policy",
                "primitive",
                "--limit",
                "1",
            ]
        )

    assert exit_code == 0
    capsys.readouterr()
    records = read_run_records(output)
    assert len(records) == 1
    assert records[0].success
    assert records[0].metadata["transcript"][0]["raw_response"]["id"] == "response-1"


def test_run_local_refuses_unlocked_model_registry_before_creating_output(
    tmp_path, capsys
) -> None:
    tasks = generate_split(load_benchmark_config(CONFIG), "pilot")
    dataset = tmp_path / "pilot.jsonl"
    output = tmp_path / "runs.jsonl"
    write_tasks_jsonl(dataset, tasks)
    models_config = tmp_path / "models.json"
    models_config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "unlocked",
                "locked_at_utc": None,
                "models": [],
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "run-local",
            str(dataset),
            "--output",
            str(output),
            "--config",
            CONFIG,
            "--models-config",
            str(models_config),
            "--model-key",
            "model-1",
            "--split",
            "pilot",
            "--policy",
            "primitive",
            "--limit",
            "1",
        ]
    )

    assert exit_code == 1
    assert not output.exists()
    assert "status must be 'locked'" in capsys.readouterr().err


def test_validate_models_reports_locked_three_family_registry(tmp_path, capsys) -> None:
    models_config = tmp_path / "models.json"
    _write_locked_registry(
        models_config,
        model_id="local/model-1",
        endpoint_url="http://127.0.0.1:8000/v1/chat/completions",
    )

    exit_code = main(
        [
            "validate-models",
            "--config",
            CONFIG,
            "--models-config",
            str(models_config),
        ]
    )

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert result["status"] == "locked"
    assert result["model_count"] == 3
    assert len({item["model_family"] for item in result["models"]}) == 3


def test_summarize_and_insufficient_pilot_gate_commands(tmp_path, capsys) -> None:
    digest = "a" * 64
    run = RunRecord(
        run_id="real-1",
        task_id="p:erased",
        pair_id="p",
        condition=SchemaCondition.ERASED,
        family=TaskFamily.NOMINAL_ID,
        runner_kind=RunnerKind.MODEL,
        evidence_kind=EvidenceKind.MODEL_EVALUATION,
        success=True,
        model_id="local/test",
        method="primitive",
        depth=2,
        distractor_count=0,
        seed=1000,
        calls=(
            CallRecord(
                step_index=1,
                tool_name="tool",
                primitive_valid=True,
                executed=True,
                execution_success=True,
                oracle_valid=True,
            ),
        ),
        metadata={
            "source_revision": digest,
            "model_revision": "test-revision",
            "model_family": "family-a",
            "parameter_count_b": 8.0,
            "model_registry_hash": digest,
            "model_config_hash": digest,
            "inference_config_hash": digest,
            "chat_template_hash": digest,
            "quantization_hash": digest,
            "serving_config_hash": digest,
            "benchmark_config_hash": digest,
            "dataset_hash": digest,
            "task_hash": digest,
            "pair_task_hash": digest,
            "prompt_hash": digest,
            "prompt_variant": "base",
            "runtime_policy_version": "v1",
            "endpoint_url": "http://127.0.0.1:8000/v1/chat/completions",
            "request_hashes": [digest],
            "model_response_count": 1,
            "transcript_schema_version": 1,
            "transcript": [
                {
                    "raw_message": {"role": "assistant", "content": "done"},
                    "raw_response": {"id": "real-1"},
                    "parsed_tool_calls": [],
                }
            ],
        },
    )
    path = tmp_path / "runs.jsonl"
    models_config = tmp_path / "models.json"
    path.write_text(run.to_json_line() + "\n", encoding="utf-8")
    _write_locked_registry(
        models_config,
        model_id="local/test",
        endpoint_url="http://127.0.0.1:8000/v1/chat/completions",
    )

    assert main(["summarize", str(path), "--config", CONFIG]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["aggregate"]["run_count"] == 1

    assert (
        main(
            [
                "pilot-gate",
                str(path),
                "--config",
                CONFIG,
                "--models-config",
                str(models_config),
            ]
        )
        == 3
    )
    gate = json.loads(capsys.readouterr().out)
    assert gate["status"] == "INSUFFICIENT"


def _run_local_args(dataset, output, models_config, *, policy="primitive"):
    return [
        "run-local",
        str(dataset),
        "--output",
        str(output),
        "--config",
        CONFIG,
        "--models-config",
        str(models_config),
        "--model-key",
        "model-1",
        "--split",
        "pilot",
        "--policy",
        policy,
    ]


def _seed_one_record(tmp_path, tasks, capsys):
    dataset = tmp_path / "pilot.jsonl"
    output = tmp_path / "runs.jsonl"
    models_config = tmp_path / "models.json"
    write_tasks_jsonl(dataset, tasks)
    _write_locked_registry(
        models_config, model_id=_LocalAgent.model, endpoint_url=_LocalAgent.endpoint
    )
    args = _run_local_args(dataset, output, models_config)
    with patch("stebench.cli.OpenAICompatibleClient", return_value=_LocalAgent(tasks[0])):
        assert main(args + ["--limit", "1"]) == 0
    capsys.readouterr()
    return dataset, output, models_config, args


def test_run_local_resume_reuses_verified_records(tmp_path, capsys) -> None:
    tasks = generate_split(load_benchmark_config(CONFIG), "pilot")
    dataset, output, models_config, args = _seed_one_record(tmp_path, tasks, capsys)
    first = read_run_records(output)
    assert len(first) == 1

    with patch("stebench.cli.OpenAICompatibleClient", return_value=_LocalAgent(tasks[1])):
        assert main(args + ["--limit", "2", "--resume"]) == 0
    result = json.loads(capsys.readouterr().out)
    records = read_run_records(output)
    assert result["record_count"] == 2
    assert result["resumed_record_count"] == 1
    assert result["new_record_count"] == 1
    assert result["dropped_truncated_lines"] == 0
    assert records[0].run_id == first[0].run_id
    assert {record.task_id for record in records} == {
        tasks[0].task_id,
        tasks[1].task_id,
    }


def test_run_local_resume_drops_truncated_tail(tmp_path, capsys) -> None:
    tasks = generate_split(load_benchmark_config(CONFIG), "pilot")
    dataset, output, models_config, args = _seed_one_record(tmp_path, tasks, capsys)

    with output.open("a", encoding="utf-8") as stream:
        stream.write('{"run_id": "torn-write')

    with patch("stebench.cli.OpenAICompatibleClient", return_value=_LocalAgent(tasks[1])):
        assert main(args + ["--limit", "2", "--resume"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dropped_truncated_lines"] == 1
    assert result["record_count"] == 2
    assert len(read_run_records(output)) == 2


def test_run_local_resume_reruns_endpoint_failed_records(tmp_path, capsys) -> None:
    tasks = generate_split(load_benchmark_config(CONFIG), "pilot")
    dataset, output, models_config, args = _seed_one_record(tmp_path, tasks, capsys)

    payload = json.loads(output.read_text(encoding="utf-8").strip())
    payload["error"] = (
        "model endpoint failed after a partial trajectory: local model request "
        "timed out after 60 seconds"
    )
    payload["success"] = False
    output.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with patch("stebench.cli.OpenAICompatibleClient", return_value=_LocalAgent(tasks[0])):
        assert main(args + ["--limit", "1", "--resume"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["rerun_after_interruption"] == 1
    assert result["resumed_record_count"] == 0
    assert result["record_count"] == 1
    record = read_run_records(output)[0]
    assert record.error is None
    assert record.task_id == tasks[0].task_id


def test_run_local_resume_refuses_policy_mismatch(tmp_path, capsys) -> None:
    tasks = generate_split(load_benchmark_config(CONFIG), "pilot")
    dataset, output, models_config, _ = _seed_one_record(tmp_path, tasks, capsys)

    reject_args = _run_local_args(dataset, output, models_config, policy="reject_only")
    with patch("stebench.cli.OpenAICompatibleClient", return_value=_LocalAgent(tasks[0])):
        exit_code = main(reject_args + ["--limit", "1", "--resume"])
    assert exit_code == 1
    assert "cannot resume" in capsys.readouterr().err
