"""Fail-closed loading of the preregistered local-model manifest."""

from __future__ import annotations

import ipaddress
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from .dataset import canonical_sha256


@dataclass(frozen=True, slots=True)
class LockedModel:
    """One immutable inference target selected from ``configs/models.json``."""

    key: str
    model_id: str
    model_family: str
    parameter_count_b: float
    model_revision: str
    endpoint_url: str
    chat_template_source: str
    chat_template_hash: str
    quantization: dict[str, Any]
    serving: dict[str, Any]
    config_hash: str


@dataclass(frozen=True, slots=True)
class LockedModelRegistry:
    schema_version: int
    locked_at_utc: str
    models: tuple[LockedModel, ...]
    registry_hash: str

    def select(self, key: str) -> LockedModel:
        matches = [model for model in self.models if model.key == key]
        if not matches:
            available = ", ".join(model.key for model in self.models)
            raise ValueError(f"unknown model key {key!r}; available keys: {available}")
        return matches[0]


def normalize_endpoint_url(value: str) -> str:
    """Return the exact chat-completions URL for a base or full endpoint."""

    endpoint = value.rstrip("/")
    if endpoint.endswith("/v1/chat/completions"):
        return endpoint
    if endpoint.endswith("/v1"):
        return f"{endpoint}/chat/completions"
    return f"{endpoint}/v1/chat/completions"


def load_locked_model_registry(
    path: str | Path,
    benchmark_config: Mapping[str, Any],
) -> LockedModelRegistry:
    """Load and validate a complete three-family model manifest before any run."""

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid model registry JSON: {error.msg}") from error
    if not isinstance(payload, dict):
        raise ValueError("model registry must be a JSON object")
    if payload.get("schema_version") != 1:
        raise ValueError("model registry schema_version must be 1")
    if payload.get("status") != "locked":
        raise ValueError(
            "model registry status must be 'locked' before model_evaluation"
        )
    locked_at_utc = payload.get("locked_at_utc")
    if not isinstance(locked_at_utc, str) or not locked_at_utc.strip():
        raise ValueError("locked model registry requires locked_at_utc")
    try:
        locked_at = datetime.fromisoformat(locked_at_utc.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("locked_at_utc must be an ISO-8601 timestamp") from error
    if locked_at.tzinfo is None or locked_at.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("locked_at_utc must include the UTC timezone")
    raw_models = payload.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError("locked model registry requires a nonempty models list")

    protocol = benchmark_config.get("model_protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError("benchmark config requires model_protocol")
    required_count = _positive_int(protocol.get("required_model_count"), "required_model_count")
    minimum_size = _finite_number(
        protocol.get("minimum_parameter_count_b"), "minimum_parameter_count_b"
    )
    maximum_size = _finite_number(
        protocol.get("maximum_parameter_count_b"), "maximum_parameter_count_b"
    )
    if minimum_size > maximum_size:
        raise ValueError("model parameter bounds are reversed")
    if len(raw_models) != required_count:
        raise ValueError(
            f"locked registry requires exactly {required_count} models, "
            f"found {len(raw_models)}"
        )

    models = tuple(
        _parse_model(item, minimum_size=minimum_size, maximum_size=maximum_size)
        for item in raw_models
    )
    keys = [model.key for model in models]
    identifiers = [model.model_id for model in models]
    if len(set(keys)) != len(keys):
        raise ValueError("model registry keys must be unique")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("model identifiers must be unique")
    if protocol.get("require_distinct_families") is not True:
        raise ValueError("model_protocol.require_distinct_families must be true")
    families = [model.model_family for model in models]
    if len(set(families)) != len(families):
        raise ValueError("locked models must come from distinct model families")

    return LockedModelRegistry(
        schema_version=1,
        locked_at_utc=locked_at_utc,
        models=models,
        registry_hash=canonical_sha256(payload),
    )


def _parse_model(
    raw: Any,
    *,
    minimum_size: float,
    maximum_size: float,
) -> LockedModel:
    if not isinstance(raw, dict):
        raise ValueError("every model registry entry must be an object")
    key = _required_text(raw, "key")
    model_id = _required_text(raw, "model_id")
    model_family = _required_text(raw, "model_family")
    model_revision = _required_text(raw, "model_revision")
    if model_revision.strip().lower() in {"main", "master", "latest", "head"}:
        raise ValueError(f"model {key!r} model_revision must be immutable")
    endpoint_url = _required_text(raw, "endpoint_url")
    parsed_endpoint = urlsplit(endpoint_url)
    if parsed_endpoint.scheme not in {"http", "https"} or not parsed_endpoint.hostname:
        raise ValueError(f"model {key!r} endpoint_url must be an http(s) URL")
    hostname = parsed_endpoint.hostname.lower()
    try:
        loopback = hostname == "localhost" or ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        loopback = hostname == "localhost"
    if not loopback:
        raise ValueError(f"model {key!r} endpoint_url must use a loopback host")
    parameter_count_b = _finite_number(raw.get("parameter_count_b"), "parameter_count_b")
    if not minimum_size <= parameter_count_b <= maximum_size:
        raise ValueError(
            f"model {key!r} parameter_count_b must be between "
            f"{minimum_size:g} and {maximum_size:g}"
        )

    chat_template = raw.get("chat_template")
    if not isinstance(chat_template, dict):
        raise ValueError(f"model {key!r} requires a chat_template object")
    chat_template_source = _required_text(chat_template, "source")
    chat_template_hash = _required_text(chat_template, "sha256")
    if re.fullmatch(r"[0-9a-f]{64}", chat_template_hash) is None:
        raise ValueError(f"model {key!r} chat_template.sha256 must be SHA-256 hex")

    quantization = raw.get("quantization")
    if not isinstance(quantization, dict) or not quantization:
        raise ValueError(f"model {key!r} requires a nonempty quantization object")
    _required_text(quantization, "method")
    _required_text(quantization, "artifact")
    _required_text(quantization, "artifact_revision")
    bits = _positive_int(quantization.get("bits"), "quantization.bits")
    if bits > 32:
        raise ValueError(f"model {key!r} quantization.bits must be at most 32")

    serving = raw.get("serving")
    if not isinstance(serving, dict) or not serving:
        raise ValueError(f"model {key!r} requires a nonempty serving object")
    _required_text(serving, "engine")
    _required_text(serving, "version")
    launch_args = serving.get("launch_args")
    if not isinstance(launch_args, list) or any(
        not isinstance(item, str) or not item for item in launch_args
    ):
        raise ValueError(f"model {key!r} serving.launch_args must be a string list")

    try:
        json.dumps(raw, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"model {key!r} must contain finite JSON values") from error
    return LockedModel(
        key=key,
        model_id=model_id,
        model_family=model_family,
        parameter_count_b=parameter_count_b,
        model_revision=model_revision,
        endpoint_url=endpoint_url,
        chat_template_source=chat_template_source,
        chat_template_hash=chat_template_hash,
        quantization=dict(quantization),
        serving=dict(serving),
        config_hash=canonical_sha256(raw),
    )


def _required_text(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"model registry requires nonempty {key}")
    return value


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value
