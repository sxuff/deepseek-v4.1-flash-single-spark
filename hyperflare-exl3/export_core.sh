#!/usr/bin/env bash
# Export DeepSeek-V4.1-Flash-1214 EXL3-1.60bpw v2 native HyperFlare core on 1x DGX Spark (GB10):
#   - Full TorchInductor + PDL compilation (NO_COMPILE=0, PR #1304 tight integrated headroom)
#   - b12x autotune_effort=default + #712 ConcurrentSharedExpert overlap tuning
#   - NVFP4 Engram (103.0 GiB total vs 188.8 GiB FP8, optionally pre-streamed via stream_engram_nvfp4.py)
#   - Zero swap enforced via systemd-run LimitMEMLOCK=infinity + MemAvailable/Swap watchdog
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
MODEL_DIR="${DS41_EXL3_MODEL_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"
REPO_ID="${FLARE_REPO_ID:-tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"
DENSE_MODE="${HYPERFLARE_DS41_EXL3_DENSE:-nvfp4}"
ENGRAM_QUANT="${ENGRAM_QUANTIZATION:-nvfp4}"
ENGRAM_MANIFEST="${HYPERFLARE_DS41_ENGRAM_NVFP4_MANIFEST:-$HOME/.cache/flare/engram_nvfp4_manifest.json}"
GPUS="${GPUS:-0}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-4}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-1}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-512}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"
SPEC_CAPACITY="${SPECULATIVE_TOKEN_CAPACITY:-32}"
SPEC_GRAPH_BUDGET="${SPECULATIVE_GRAPH_BUDGET:-24}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"
COMPILE_WORKERS="${COMPILE_WORKERS:-1}"
NO_COMPILE="${NO_COMPILE:-0}"
RELEASE_SHARDS="${HYPERFLARE_RELEASE_SHARDS_BEFORE_EXPORT:-0}"
WATCHDOG_MIN_AVAIL_KB="${WATCHDOG_MIN_AVAIL_KB:-65536}"
WATCHDOG_MAX_SWAP_KB="${WATCHDOG_MAX_SWAP_KB:-262144}"

export DS41_EXL3_MODEL_DIR="$MODEL_DIR"
export FLARE_REPO_ID="$REPO_ID"
export HYPERFLARE_DS41_EXL3_DENSE="$DENSE_MODE"
export ENGRAM_QUANTIZATION="$ENGRAM_QUANT"
export GPUS MAX_CONCURRENCY IMAGE_CONCURRENCY PREFILL_CHUNK_SIZE
export MTP_DRAFT_TOKENS SPECULATIVE_TOKEN_CAPACITY="$SPEC_CAPACITY"
export SPECULATIVE_GRAPH_BUDGET="$SPEC_GRAPH_BUDGET"
export AUTOTUNE_EFFORT COMPILE_WORKERS NO_COMPILE
export HYPERFLARE_RELEASE_SHARDS_BEFORE_EXPORT="$RELEASE_SHARDS"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:48}"
export PYTHONUNBUFFERED=1

if [[ -f "$ENGRAM_MANIFEST" ]]; then
  export HYPERFLARE_DS41_ENGRAM_NVFP4_MANIFEST="$ENGRAM_MANIFEST"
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

# Watchdog: cleanly abort export if MemAvailable < 64 MiB OR SwapUsed > 256 MiB for 3s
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
    -p LimitMEMLOCK=infinity -p OOMScoreAdjust=900 -p RuntimeMaxSec=10800 \
    --setenv=DS41_EXL3_MODEL_DIR \
    --setenv=FLARE_REPO_ID \
    --setenv=HYPERFLARE_DS41_EXL3_DENSE \
    --setenv=HYPERFLARE_DS41_ENGRAM_NVFP4_MANIFEST \
    --setenv=HYPERFLARE_RELEASE_SHARDS_BEFORE_EXPORT \
    --setenv=ENGRAM_QUANTIZATION \
    --setenv=GPUS \
    --setenv=MAX_CONCURRENCY \
    --setenv=IMAGE_CONCURRENCY \
    --setenv=PREFILL_CHUNK_SIZE \
    --setenv=MTP_DRAFT_TOKENS \
    --setenv=SPECULATIVE_TOKEN_CAPACITY \
    --setenv=SPECULATIVE_GRAPH_BUDGET \
    --setenv=AUTOTUNE_EFFORT \
    --setenv=COMPILE_WORKERS \
    --setenv=NO_COMPILE \
    --setenv=PYTORCH_CUDA_ALLOC_CONF \
    --setenv=PYTHONUNBUFFERED \
    "$PYTHON_BIN" "$SCRIPT_DIR/scripts/export_v2.py"
else
  "$PYTHON_BIN" "$SCRIPT_DIR/scripts/export_v2.py"
fi
