import json

import pytest

from stebench.dataset import load_benchmark_config
from stebench.model_registry import load_locked_model_registry


def _entry(index: int) -> dict:
    return {
        "key": f"model-{index}",
        "model_id": f"org/model-{index}",
        "model_family": f"family-{index}",
        "parameter_count_b": 7.0 + index,
        "model_revision": f"immutable-revision-{index}",
        "endpoint_url": f"http://127.0.0.1:{8000 + index}",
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
            "version": "test-version",
            "launch_args": ["--jinja"],
        },
    }


def _registry() -> dict:
    return {
        "schema_version": 1,
        "status": "locked",
        "locked_at_utc": "2026-07-15T00:00:00Z",
        "models": [_entry(index) for index in range(1, 4)],
    }


def _write(path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_locked_registry_binds_three_distinct_model_families(tmp_path) -> None:
    path = tmp_path / "models.json"
    _write(path, _registry())

    result = load_locked_model_registry(
        path, load_benchmark_config("configs/benchmark.json")
    )

    assert len(result.models) == 3
    assert len(result.registry_hash) == 64
    assert result.select("model-2").model_family == "family-2"
    assert len(result.select("model-2").config_hash) == 64


@pytest.mark.parametrize("mutation", ["unlocked", "duplicate-family", "wrong-size"])
def test_registry_fails_closed_when_preregistration_is_incomplete(
    tmp_path, mutation: str
) -> None:
    payload = _registry()
    if mutation == "unlocked":
        payload["status"] = "unlocked"
    elif mutation == "duplicate-family":
        payload["models"][1]["model_family"] = payload["models"][0]["model_family"]
    else:
        payload["models"][0]["parameter_count_b"] = 3.0
    path = tmp_path / "models.json"
    _write(path, payload)

    with pytest.raises(ValueError):
        load_locked_model_registry(
            path, load_benchmark_config("configs/benchmark.json")
        )
