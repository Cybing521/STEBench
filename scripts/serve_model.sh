#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 {qwen35-9b|ministral3-14b|olmo3-7b}" >&2
  exit 2
fi

key=$1
base=${STEBENCH_SERVER_BASE:-/workspace/stebench}
host=${STEBENCH_HOST:-127.0.0.1}
port=${STEBENCH_PORT:-8000}
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
vllm_env=${STEBENCH_VLLM_ENV:-$base/envs/vllm-7aab6e268}
vllm_bin="$vllm_env/bin/vllm"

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
  qwen35-9b)
    model_dir="$base/models/qwen3.5-9b-c202236"
    served_model="Qwen/Qwen3.5-9B"
    model_args=(
      --tool-call-parser qwen3_coder
      --reasoning-parser qwen3
      --language-model-only
      --default-chat-template-kwargs '{"enable_thinking":false}'
    )
    ;;
  ministral3-14b)
    model_dir="$base/models/ministral-3-14b-instruct-2512-bf16-5187c3c"
    required_file="$model_dir/consolidated.safetensors"
    required_size=27890132928
    required_sha256=52c3772c85a9fdd26ac51a2f42aae24316f7fc797a2e95fa5e45837876897b01
    served_model="mistralai/Ministral-3-14B-Instruct-2512-BF16"
    model_args=(
      --tokenizer-mode mistral
      --config-format mistral
      --load-format mistral
      --tool-call-parser mistral
    )
    ;;
  olmo3-7b)
    model_dir="$base/models/olmo-3-7b-instruct-6e5971d"
    served_model="allenai/Olmo-3-7B-Instruct"
    model_args=(
      --chat-template "$project_dir/configs/chat_templates/olmo3_vllm.jinja"
      --tool-call-parser olmo3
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
if [[ -n ${required_file:-} ]]; then
  if [[ ! -f "$required_file" || -e "$required_file.aria2" ]]; then
    echo "required model artifact is incomplete: $required_file" >&2
    exit 1
  fi
  actual_size=$(stat -c %s "$required_file")
  if [[ "$actual_size" -ne "$required_size" ]]; then
    echo "required model artifact has size $actual_size, expected $required_size: $required_file" >&2
    exit 1
  fi
  verification_file="$required_file.sha256"
  if [[ ! -f "$verification_file" || "$verification_file" -ot "$required_file" ]]; then
    echo "required model artifact has no current SHA-256 verification: $required_file" >&2
    exit 1
  fi
  read -r verified_sha256 _ < "$verification_file"
  if [[ "$verified_sha256" != "$required_sha256" ]]; then
    echo "required model artifact has an invalid SHA-256 marker: $required_file" >&2
    exit 1
  fi
fi

exec env \
  HF_HOME="$base/cache/huggingface" \
  VLLM_NO_USAGE_STATS=1 \
  "$vllm_bin" serve "$model_dir" \
  --served-model-name "$served_model" \
  "${common_args[@]}" \
  "${model_args[@]}"
