#!/usr/bin/env bash
set -euo pipefail

ROOT="${DS41_FLARE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
IGNITION_BIN="$ROOT/.venv/bin/ignition"
MODEL_DIR="${DS41_EXL3_MODEL_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"
REPO_ID="${FLARE_REPO_ID:-tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"
DENSE_MODE="${HYPERFLARE_DS41_EXL3_DENSE:-nvfp4}"
GPUS="${GPUS:-0}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-4}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-1}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-512}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"
SPEC_CAPACITY="${SPECULATIVE_TOKEN_CAPACITY:-32}"
SPEC_GRAPH_BUDGET="${SPECULATIVE_GRAPH_BUDGET:-6}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-off}"
COMPILE_WORKERS="${COMPILE_WORKERS:-1}"
NO_COMPILE="${NO_COMPILE:-1}"
WATCHDOG_MIN_AVAIL_KB="${WATCHDOG_MIN_AVAIL_KB:-65536}"

export HYPERFLARE_DS41_EXL3_DENSE="$DENSE_MODE"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:48}"
export PYTHONUNBUFFERED=1

CMD=(
  "$IGNITION_BIN" export "$MODEL_DIR"
  --repo-id "$REPO_ID"
  --gpus "$GPUS"
  --max-concurrency "$MAX_CONCURRENCY"
  --image-concurrency "$IMAGE_CONCURRENCY"
  --prefill-chunk-size "$PREFILL_CHUNK_SIZE"
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS"
  --speculative-token-capacity "$SPEC_CAPACITY"
  --speculative-graph-budget "$SPEC_GRAPH_BUDGET"
  --autotune-effort "$AUTOTUNE_EFFORT"
  --compile-workers "$COMPILE_WORKERS"
  --draft-head-quantization nvfp4
  --markov-head-quantization nvfp4
  --verbose
)
if [[ "$NO_COMPILE" == "1" ]]; then
  CMD+=(--no-compile)
fi

UNIT="dsv41-ignition-export-$$"
WD_PID=""
cleanup() {
  if [[ -n "$WD_PID" ]]; then
    kill "$WD_PID" 2>/dev/null || true
  fi
  systemctl --user stop "${UNIT}.service" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Watchdog: cleanly abort ignition if MemAvailable < 64 MiB OR SwapUsed > 256 MiB for 3s
WATCHDOG_MAX_SWAP_KB="${WATCHDOG_MAX_SWAP_KB:-262144}"
(
  low=0
  while true; do
    read -r avail swap_tot swap_free < <(awk '/^MemAvailable:/{a=$2} /^SwapTotal:/{st=$2} /^SwapFree:/{sf=$2} END{print a+0, st+0, sf+0}' /proc/meminfo)
    swap_used=$((swap_tot - swap_free))
    if [[ "$avail" -lt "$WATCHDOG_MIN_AVAIL_KB" || "$swap_used" -gt "$WATCHDOG_MAX_SWAP_KB" ]]; then
      low=$((low + 1))
      if [[ "$low" -ge 3 ]]; then
        echo "[WATCHDOG] MemAvailable=${avail}kB SwapUsed=${swap_used}kB — stopping ${UNIT}.service cleanly!" >&2
        systemctl --user stop "${UNIT}.service" 2>/dev/null || true
        pkill -9 -f "$IGNITION_BIN export" 2>/dev/null || true
        exit 0
      fi
    else
      low=0
    fi
    sleep 1
  done
) &
WD_PID=$!

if [[ "$(ulimit -l)" != "unlimited" ]] && command -v systemd-run >/dev/null 2>&1; then
  systemd-run --user --wait --pipe --collect --unit="$UNIT" \
    -p LimitMEMLOCK=infinity -p OOMScoreAdjust=900 -p RuntimeMaxSec=3600 \
    -p "Environment=HYPERFLARE_DS41_EXL3_DENSE=$DENSE_MODE" \
    -p "Environment=PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF" \
    -p "Environment=PYTHONUNBUFFERED=1" \
    "${CMD[@]}"
else
  "${CMD[@]}"
fi
