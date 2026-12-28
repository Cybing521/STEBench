# Locked Model Registry

`configs/models.json` is deliberately `unlocked` until three real inference
targets are available. No model trajectory is admissible as scientific evidence
while that status remains unchanged.

Before the first pilot call, replace the empty list with exactly three entries
from distinct model families, set `status` to `locked`, and record an ISO-8601
UTC lock time. Each model must be between 7B and 20B parameters.

```json
{
  "schema_version": 1,
  "status": "locked",
  "locked_at_utc": "2026-07-15T00:00:00Z",
  "models": [
    {
      "key": "stable-local-key",
      "model_id": "exact-served-model-id",
      "model_family": "declared-family",
      "parameter_count_b": 8.0,
      "model_revision": "immutable-upstream-commit-or-release",
      "endpoint_url": "http://127.0.0.1:8000/v1/chat/completions",
      "chat_template": {
        "source": "tokenizer_config.json::chat_template",
        "sha256": "64-lowercase-hex-characters"
      },
      "quantization": {
        "method": "gguf",
        "bits": 4,
        "artifact": "exact-artifact-name",
        "artifact_revision": "immutable-artifact-revision"
      },
      "serving": {
        "engine": "llama.cpp",
        "version": "exact-engine-version",
        "launch_args": ["every", "behavior-affecting", "argument"]
      }
    }
  ]
}
```

The example shows one entry only for readability; the locked file must contain
exactly three. Endpoints must be loopback URLs. A remote GPU is supported
through an SSH tunnel terminating on loopback.

Validate the lock before running any model:

```bash
uv run --no-editable stebench validate-models \
  --models-config configs/models.json
```

The loader computes a canonical SHA-256 for the full registry and for every
model entry. Each `RunRecord` also stores policy-independent inference,
chat-template, quantization, serving, benchmark, dataset, task, and pair hashes.
Changing any model or serving detail after observing pilot aggregates invalidates
the lock; create a new registry and rerun the complete pilot instead.
