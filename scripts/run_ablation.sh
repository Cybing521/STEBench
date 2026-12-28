#!/usr/bin/env bash
# Component ablation + cross-condition experiments.
# Usage: run_ablation.sh <model-key> [models-config]
# Runs: B3 (no_conv), B5 (no_repair), typed+ledger, shuffled+ledger
set -uo pipefail

base=${STEBENCH_SERVER_BASE:-/WORKSPACE}
project=$base/project/semantic-type-erasure
logs=$base/logs
port=8000
cd "$project" || exit 1

key=${1:?Usage: run_ablation.sh <model-key> [models-config]}
models_config=${2:-configs/models.json}
failures=0

echo "=== [ablation:$key] GPU preflight $(date -u +%F" "%H:%M:%S) ==="
pkill -9 -f "[v]llm serve" 2>/dev/null
pkill -9 -f "VLLM::[E]ngineCore" 2>/dev/null
for _ in $(seq 1 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  (( used < 2000 )) && break
  sleep 2
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if (( used >= 2000 )); then
  echo "=== [ablation:$key] ABORT: GPU not free (${used} MiB in use) ==="
  exit 1
fi

echo "=== [ablation:$key] test suite gate $(date -u +%F" "%H:%M:%S) ==="
if ! uv run --no-editable pytest -q 2>&1 | tail -3; then
  echo "=== [ablation:$key] ABORT: test suite failed ==="
  exit 1
fi

echo "=== [ablation:$key] dataset generate+validate $(date -u +%F" "%H:%M:%S) ==="
if [[ ! -f artifacts/datasets/full.jsonl ]]; then
  if ! uv run --no-editable stebench generate \
      --split full --output artifacts/datasets/full.jsonl; then
    echo "=== [ablation:$key] ABORT: generate failed ==="
    exit 1
  fi
fi
if ! uv run --no-editable stebench validate \
    artifacts/datasets/full.jsonl --split full; then
  echo "=== [ablation:$key] ABORT: validate failed ==="
  exit 1
fi

wait_ready() {
  local pid=$1 deadline=$((SECONDS + 900))
  while (( SECONDS < deadline )); do
    kill -0 "$pid" 2>/dev/null || return 2
    local code
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 \
      "http://127.0.0.1:$port/v1/models" || true)
    [[ "$code" == "200" ]] && return 0
    sleep 5
  done
  return 1
}

stop_server() {
  local pid=$1
  kill "$pid" 2>/dev/null
  for _ in $(seq 1 30); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 2
  done
  kill -9 "$pid" 2>/dev/null
  pkill -9 -f "[v]llm serve" 2>/dev/null
  pkill -9 -f "VLLM::[E]ngineCore" 2>/dev/null
  for _ in $(seq 1 30); do
    local used
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    (( used < 2000 )) && break
    sleep 2
  done
  sleep 3
}

run_one() {
  local key=$1 policy=$2 tag=$3 outfile=$4; shift 4
  echo "=== [ablation:$key] $tag start $(date -u +%F" "%H:%M:%S) ==="
  if uv run --no-editable stebench run-local \
      artifacts/datasets/full.jsonl \
      --output "$outfile" \
      --models-config "$models_config" \
      --model-key "$key" \
      --split full \
      --policy "$policy" \
      --timeout 900 \
      --resume \
      "$@" > "$logs/ablation-$key-$tag.log" 2>&1; then
    echo "=== [ablation:$key] $tag done $(date -u +%F" "%H:%M:%S) ==="
    return 0
  fi
  echo "=== [ablation:$key] $tag FAILED $(date -u +%F" "%H:%M:%S) ==="
  tail -10 "$logs/ablation-$key-$tag.log"
  return 1
}

echo "=== [ablation:$key] starting server $(date -u +%F" "%H:%M:%S) ==="
nohup "$project/scripts/serve_model.sh" "$key" > "$logs/serve-ablation-$key.log" 2>&1 &
pid=$!
if ! wait_ready "$pid"; then
  echo "=== [ablation:$key] FAIL: server not ready ==="
  tail -30 "$logs/serve-ablation-$key.log"
  stop_server "$pid"
  exit 1
fi
echo "=== [ablation:$key] server ready $(date -u +%F" "%H:%M:%S) ==="

# B3: TypedLedger without conversion (erased only)
run_one "$key" typed_ledger_no_conv  no-conv  \
  "artifacts/runs/full-$key-typed-ledger-no-conv.jsonl" \
  --condition erased \
  || failures=$((failures + 1))

# B5: TypedLedger without repair retry (erased only)
run_one "$key" typed_ledger_no_repair no-repair \
  "artifacts/runs/full-$key-typed-ledger-no-repair.jsonl" \
  --condition erased \
  || failures=$((failures + 1))

# Typed schema + TypedLedger (typed only)
run_one "$key" typed_ledger typed-typed \
  "artifacts/runs/full-$key-typed-ledger-typed.jsonl" \
  --condition typed \
  || failures=$((failures + 1))

# Shuffled schema + TypedLedger (shuffled only)
run_one "$key" typed_ledger typed-shuffled \
  "artifacts/runs/full-$key-typed-ledger-shuffled.jsonl" \
  --condition shuffled \
  || failures=$((failures + 1))

stop_server "$pid"
echo "=== [ablation:$key] finished with $failures failure(s) $(date -u +%F" "%H:%M:%S) ==="
exit "$failures"
