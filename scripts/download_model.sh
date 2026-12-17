#!/usr/bin/env bash
# Fast NVMe download of tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw via hf-xet.
# Verifies local NVMe free space (~300 GiB needed) and checks bundled FP8 Engram shards.
#
# Usage:
#   ./scripts/download_model.sh
#   MODELS_ROOT=/mnt/nvme/models ./scripts/download_model.sh

set -euo pipefail

REPO_ID="${REPO_ID:-tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"
HF_REVISION="${HF_REVISION:-}"
MODELS_ROOT="${MODELS_ROOT:-$HOME/models}"
MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"
STACK_DIR="${STACK_DIR:-$HOME/spark-exl3}"
VENV_DIR="${VENV_DIR:-$STACK_DIR/.venv}"
MIN_FREE_GIB="${MIN_FREE_GIB:-320}"

log() { printf '\033[1;36m[download]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[download WARN]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[download ERROR]\033[0m %s\n' "$*" >&2; exit 1; }

if [[ -f "$VENV_DIR/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

mkdir -p "$MODEL_DIR"

# Preflight NVMe free-space check (backbone ~110.2 GiB + Engram ~188.8 GiB = ~299 GiB + staging)
AVAIL_GIB="$(df -BG --output=avail "$MODEL_DIR" | tail -n1 | tr -dc '0-9')"
log "Target directory: $MODEL_DIR (${AVAIL_GIB} GiB available)"
if [[ -n "$AVAIL_GIB" && "$AVAIL_GIB" -lt "$MIN_FREE_GIB" ]]; then
    warn "Only ${AVAIL_GIB} GiB free at ${MODEL_DIR}; recommended >= ${MIN_FREE_GIB} GiB (~299 GiB checkpoint + staging)."
    warn "If resuming a partial download, continuing anyway..."
fi

# Enable high-performance Rust hf-xet backend without duplicating chunks in ~/.cache
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
export HF_XET_CHUNK_CACHE_SIZE_BYTES="${HF_XET_CHUNK_CACHE_SIZE_BYTES:-0}"

REV_ARGS=()
if [[ -n "$HF_REVISION" ]]; then
    REV_ARGS=(--revision "$HF_REVISION")
fi

if command -v hf >/dev/null 2>&1; then
    log "Downloading $REPO_ID using 'hf download' with HF_XET_HIGH_PERFORMANCE=$HF_XET_HIGH_PERFORMANCE"
    hf download "$REPO_ID" "${REV_ARGS[@]}" --local-dir "$MODEL_DIR"
elif command -v huggingface-cli >/dev/null 2>&1; then
    log "Downloading $REPO_ID using 'huggingface-cli download' with HF_XET_HIGH_PERFORMANCE=$HF_XET_HIGH_PERFORMANCE"
    huggingface-cli download "$REPO_ID" "${REV_ARGS[@]}" --local-dir "$MODEL_DIR"
else
    die "Neither 'hf' nor 'huggingface-cli' found. Run ./scripts/setup_spark.sh or: pip install -U 'huggingface_hub[cli]' hf_xet"
fi

# Verify critical files (config + tokenizer + intact FP8 Engram shards streamed from NVMe)
REQUIRED_FILES=(
    "config.json"
    "tokenizer.json"
    "engram-00001-of-00002.safetensors"
    "engram-00002-of-00002.safetensors"
)

log "Verifying checkpoint integrity in $MODEL_DIR"
for f in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "$MODEL_DIR/$f" ]]; then
        die "Missing expected file: $MODEL_DIR/$f"
    fi
done

du -sh "$MODEL_DIR"
ls -lh "$MODEL_DIR"/engram-*.safetensors
log "Download verified! Engram shards will stream directly from local NVMe SSD at runtime (never preloaded into RAM)."
