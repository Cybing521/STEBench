#!/usr/bin/env bash
# Serve one supplementary-generalization model on the A800 host.
# Mirrors the locked core serving profile: loopback, port 8000, bf16,
# 32k context, single sequence, fixed seed, auto tool choice.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 {gemma4-12b|hermes3-8b|falcon3-10b}" >&2
  exit 2
fi

key=$1
base=${STEBENCH_SERVER_BASE:-/workspace/stebench}
host=${STEBENCH_HOST:-127.0.0.1}
port=${STEBENCH_PORT:-8000}
vllm_env=${STEBENCH_VLLM_ENV:-$base/envs/vllm-7aab6e268}
vllm_bin="$vllm_env/bin/vllm"
models=${STEBENCH_MODELS:-$base/models}

common_args=(
  --host "$host"
  --port "$port"
  --tensor-parallel-size 1
  --dtype bfloat16
  --max-model-len 32768
  --max-num-seqs 1
  --gpu-memory-utilization 0.90
  --generation-config vllm
  --seed 424242
  --enable-auto-tool-choice
)

case "$key" in
  gemma4-12b)
    model_dir="$models/gemma-4-12b-it-12ace6d"
    served_model="google/gemma-4-12B-it"
    model_args=(
      --tool-call-parser gemma4
      --language-model-only
    )
    ;;
  hermes3-8b)
    model_dir="$models/hermes-3-llama-3.1-8b-896ea44"
    served_model="NousResearch/Hermes-3-Llama-3.1-8B"
    model_args=(
      --tool-call-parser hermes
    )
    ;;
  falcon3-10b)
    model_dir="$models/falcon3-10b-instruct-8799bc6"
    served_model="tiiuae/Falcon3-10B-Instruct"
    model_args=(
      --tool-parser-plugin "$base/falcon3_array_tool_parser.py"
      --tool-call-parser falcon3_array
    )
    ;;
  *)
    echo "unknown model key: $key" >&2
    exit 2
    ;;
esac

if [[ ! -x "$vllm_bin" ]]; then
  echo "missing vLLM executable: $vllm_bin" >&2
  exit 1
fi
if [[ ! -f "$model_dir/.download-complete" ]]; then
  echo "model snapshot is incomplete: $model_dir" >&2
  exit 1
fi

exec env \
  HF_HOME="$base/cache/huggingface" \
  VLLM_NO_USAGE_STATS=1 \
  "$vllm_bin" serve "$model_dir" \
  --served-model-name "$served_model" \
  "${common_args[@]}" \
  "${model_args[@]}"
