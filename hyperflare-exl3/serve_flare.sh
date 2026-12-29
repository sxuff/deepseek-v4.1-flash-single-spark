#!/usr/bin/env bash
# Launch the exported DeepSeek-V4.1-Flash-1214 EXL3-1.60bpw v2 native core via pure-Rust `flare run`.
# Supports Dec 29 PR #1351 parked Engram disk reader threads and NVFP4 Engram blobs (103.0 GiB).
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-5000}"
GPUS="${GPUS:-0}"
CORE_ROOT="${FLARE_CORE_ROOT:-$HOME/.cache/flare/cores/models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"
SCHEDULER_POLICY="${SCHEDULER_POLICY:-balanced}"
EMBED_WORKERS="${EMBEDDING_TABLE_WORKERS:-8}"
EMBED_CACHE="${EMBEDDING_TABLE_CACHE_SIZE:-512M}"
MEMORY_LIMIT="${MEMORY_LIMIT:-113G}"
CONCURRENCY="${CONCURRENCY:-}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"
FLARE_BIN="${FLARE_BIN:-$(command -v flare || echo "$HOME/dsv41-v2/bin/flare")}"

if [[ -n "${FLARE_PREFILL_PRIORITY:-}" ]]; then
  export FLARE_PREFILL_PRIORITY
fi

if [[ -n "${FLARE_PACKAGE:-}" ]]; then
  PACKAGE="$FLARE_PACKAGE"
else
  PACKAGE="$(ls -dt "$CORE_ROOT"/*/model.safetensors 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "$PACKAGE" || ! -f "$PACKAGE" ]]; then
  echo "ERROR: No exported model.safetensors found under $CORE_ROOT" >&2
  exit 1
fi

CMD=(
  "$FLARE_BIN" run "$PACKAGE"
  --offline
  --gpus "$GPUS"
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --scheduler-policy "$SCHEDULER_POLICY"
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS"
  --embedding-table-storage disk
  --embedding-table-workers "$EMBED_WORKERS"
  --embedding-table-cache-size "$EMBED_CACHE"
)
if [[ -n "$MEMORY_LIMIT" ]]; then
  CMD+=(--memory-limit "$MEMORY_LIMIT")
fi
if [[ -n "$CONCURRENCY" ]]; then
  CMD+=(--max-concurrency "$CONCURRENCY")
fi
if [[ -n "${EXTRA_FLARE_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  CMD+=(${EXTRA_FLARE_ARGS})
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'DRY_RUN:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
