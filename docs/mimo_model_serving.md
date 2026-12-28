# GPU serving host model serving

The three preregistered model families are served sequentially from the
persistent `/workspace/stebench` tree. All services bind to loopback only and
reuse port `8000`; only one model is resident on the GPU at a time.

Selected immutable snapshots:

| Key | Model | Revision | Precision |
| --- | --- | --- | --- |
| `qwen35-9b` | `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | BF16 |
| `ministral3-14b` | `mistralai/Ministral-3-14B-Instruct-2512-BF16` | `5187c3c593fe286a388a5308cb06e5fb01ed8c11` | BF16 |
| `olmo3-7b` | `allenai/Olmo-3-7B-Instruct` | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` | BF16 |

Start one server on GPU serving host:

```bash
cd /WORKSPACE
scripts/serve_model.sh qwen35-9b
```

Replace the key with `ministral3-14b` or `olmo3-7b` for the other models.
The Qwen server disables thinking mode by default so the three direct
instruction models use a comparable response regime. Ministral uses the
snapshot's native `consolidated.safetensors` artifact and the Mistral-common
V13 instruct protocol; this is required because the Hugging Face shard loader
did not produce coherent output for this BF16 release. OLMo uses a local copy
of the official template with only an undefined-`tools` default added so the
vLLM API frontend can inspect it before a request supplies tools.

All three models run in the isolated environment
`/workspace/stebench/envs/vllm-7aab6e268`, fixed to vLLM
`0.23.1rc1.dev1141+g7aab6e268`, Transformers `5.13.1`, Torch `2.11.0`, and
Mistral-common `1.11.5`. The exact per-model launch arguments are defined in
`scripts/serve_model.sh`. A model snapshot is accepted only when its
`.download-complete` marker exists; the Ministral launcher additionally checks
that the native artifact is no longer controlled by aria2 and is exactly
27,890,132,928 bytes, with a current SHA-256 verification marker matching the
upstream LFS digest.

The only inference permitted before the pilot is the synthetic interface
probe below. It does not load a benchmark dataset and does not write a run
artifact:

```bash
python scripts/probe_model_endpoint.py --model Qwen/Qwen3.5-9B
```

The probe checks `/v1/models` and requests one synthetic
`echo_value(value="000042")` function call. It does not use any benchmark
prompt, inspect a pilot split, or create a scientific run record.

Do not run `stebench run-local`, including with `--limit 1`, until the pilot is
explicitly authorized.
