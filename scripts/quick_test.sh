#!/usr/bin/env bash
# CLI quick-test for tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw on a single DGX Spark.
#
# Modes:
#   ./scripts/quick_test.sh             # One-shot Python ExLlamaV3 smoke test (Q4 KV, MTP on, text-only)
#   ./scripts/quick_test.sh --chat      # Interactive CLI chat via stock ExLlamaV3 examples/chat.py
#   ./scripts/quick_test.sh --no-mtp    # Disable 3-layer DSpark MTP drafter
#   ./scripts/quick_test.sh --drop-caches

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STACK_DIR="${STACK_DIR:-$HOME/spark-exl3}"
VENV_DIR="${VENV_DIR:-$STACK_DIR/.venv}"
EXL3_DIR="${EXL3_DIR:-$STACK_DIR/exllamav3}"
MODELS_ROOT="${MODELS_ROOT:-$HOME/models}"
MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"

INTERACTIVE=0
USE_MTP=1
DROP_CACHES=0
CTX_LEN="${CTX_LEN:-8192}"
CACHE_BITS="${CACHE_BITS:-4}"
PROMPT_MODE="${PROMPT_MODE:-ds4}"
JSON_OUT="${JSON_OUT:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --chat)        INTERACTIVE=1; shift ;;
        --no-mtp)      USE_MTP=0; shift ;;
        --drop-caches) DROP_CACHES=1; shift ;;
        --ctx)         CTX_LEN="${2:?}"; shift 2 ;;
        --cache-bits)  CACHE_BITS="${2:?}"; shift 2 ;;
        --mode)        PROMPT_MODE="${2:?}"; shift 2 ;;
        --json-out)    JSON_OUT="${2:?}"; shift 2 ;;
        -h|--help)     sed -n '2,9p' "$0"; exit 0 ;;
        *)             echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [[ -f "$VENV_DIR/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: Model not found at $MODEL_DIR. Run ./scripts/download_model.sh first." >&2
    exit 1
fi

if [[ "$DROP_CACHES" -eq 1 ]]; then
    sync
    sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export EXL3_NGRAM_CACHE_MB="0"
export EXL3_NGRAM_STREAM="1"
export EXL3_NGRAM_LOCK="0"
export EXL3_BC_MLA="${EXL3_BC_MLA:-1}"
export EXL3_MOE_SHARED_COOP="${EXL3_MOE_SHARED_COOP:-1}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"
export PYTHONPATH="${SCRIPT_DIR}/pycompat${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$INTERACTIVE" -eq 1 ]]; then
    CHAT_PY="$EXL3_DIR/examples/chat.py"
    if [[ ! -f "$CHAT_PY" ]]; then
        echo "ERROR: $CHAT_PY not found. Ensure stock ExLlamaV3 is cloned at $EXL3_DIR." >&2
        exit 1
    fi

    # Verified ExLlamaV3 >= 1.7.4 model_init.py + examples/chat.py flags (never pass -ngr or -ngl)
    ARGS=(
        -m "$MODEL_DIR"
        -mode "$PROMPT_MODE"
        -cs "$CTX_LEN"
        -cq "$CACHE_BITS"
        -rcs 0.25
        -chunk_size 1024
        -gcs 1024
        -ambs 1
        -tps
    )
    if [[ "$USE_MTP" -eq 1 ]]; then
        ARGS+=(-mtp)
    fi

    echo "[quick_test] Launching stock ExLlamaV3 chat.py: python $CHAT_PY ${ARGS[*]}"
    echo "[quick_test] Tip: run 'python $CHAT_PY -modes' to list all prompt modes."
    exec python "$CHAT_PY" "${ARGS[@]}"
else
    MTP_FLAG="--mtp"
    [[ "$USE_MTP" -eq 0 ]] && MTP_FLAG="--no-mtp"
    EXTRA_ARGS=()
    if [[ -n "$JSON_OUT" ]]; then
        EXTRA_ARGS+=(--json-out "$JSON_OUT")
    fi
    exec python "$SCRIPT_DIR/benchmark.py" \
        --model-dir "$MODEL_DIR" \
        --max-seq-len "$CTX_LEN" \
        --k-bits "$CACHE_BITS" \
        --v-bits "$CACHE_BITS" \
        --prompt-tokens 256 \
        --max-new-tokens 128 \
        --print-output \
        "${EXTRA_ARGS[@]}" \
        "$MTP_FLAG"
fi
