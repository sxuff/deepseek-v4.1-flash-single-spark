#!/usr/bin/env bash
# One-command download (optional) + launch recipe for single NVIDIA DGX Spark (128 GB UMA).
#
# Usage:
#   ./scripts/launch.sh                        # 16K daily driver (Q4 KV, MTP on, vision off)
#   ./scripts/launch.sh --download             # Download checkpoint first, then serve
#   ./scripts/launch.sh --profile 8k           # Ultra-safe 8K tier (GUI / tight memory)
#   ./scripts/launch.sh --profile 32k          # Headless 32K tier (Q4 KV, chunk_size 512)
#   ./scripts/launch.sh --profile vision       # Multimodal 16K tier (+0.90 GiB BF16 vision)
#   ./scripts/launch.sh --no-mtp               # Disable 3-layer DSpark MTP drafter
#   ./scripts/launch.sh --drop-caches          # Flush Linux page cache before launch (recommended)
#   ./scripts/launch.sh --cache-mode Q6        # Override KV cache mode (Q4, Q6, Q8, or k,v e.g. 6,6)
#
# Env overrides:
#   MODELS_ROOT=$HOME/models   STACK_DIR=$HOME/spark-exl3   PORT=5000   HOST=127.0.0.1

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

STACK_DIR="${STACK_DIR:-$HOME/spark-exl3}"
VENV_DIR="${VENV_DIR:-$STACK_DIR/.venv}"
TABBY_DIR="${TABBY_DIR:-$STACK_DIR/tabbyAPI}"
MODELS_ROOT="${MODELS_ROOT:-$HOME/models}"
MODEL_NAME="${MODEL_NAME:-DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-5000}"

PROFILE="vision"
DO_DOWNLOAD=0
DROP_CACHES=0
DISABLE_MTP=0
ENABLE_MTP=0
OVERRIDE_CACHE_MODE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)
            PROFILE="${2:?Missing profile (8k|16k|32k|vision)}"
            shift 2
            ;;
        --download)
            DO_DOWNLOAD=1
            shift
            ;;
        --drop-caches)
            DROP_CACHES=1
            shift
            ;;
        --mtp)
            ENABLE_MTP=1
            DISABLE_MTP=0
            shift
            ;;
        --no-mtp)
            DISABLE_MTP=1
            ENABLE_MTP=0
            shift
            ;;
        --cache-mode)
            OVERRIDE_CACHE_MODE="${2:?Missing cache mode (Q4|Q6|Q8|FP16|k,v)}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

case "$PROFILE" in
    256k|16k) BASE_CFG="$REPO_ROOT/configs/config.yml" ;;
    8k)     BASE_CFG="$REPO_ROOT/configs/config-8k-safe.yml" ;;
    32k)    BASE_CFG="$REPO_ROOT/configs/config-32k-headless.yml" ;;
    vision|vision-mtp-512k|512k) BASE_CFG="$REPO_ROOT/configs/config-vision.yml" ;;
    16k-mtp) BASE_CFG="$REPO_ROOT/configs/config-16k-mtp-headless.yml" ;;
    *)
        echo "Invalid --profile '$PROFILE'. Expected: 8k, 16k, 32k, or vision" >&2
        exit 1
        ;;
esac

if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    echo "ERROR: venv not found at $VENV_DIR. Run ./scripts/setup_spark.sh first." >&2
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# Optional one-command download
if [[ "$DO_DOWNLOAD" -eq 1 ]]; then
    MODELS_ROOT="$MODELS_ROOT" "$SCRIPT_DIR/download_model.sh"
elif [[ ! -d "$MODELS_ROOT/$MODEL_NAME" ]]; then
    echo "ERROR: Model directory not found at $MODELS_ROOT/$MODEL_NAME" >&2
    echo "Run with --download or execute ./scripts/download_model.sh first." >&2
    exit 1
fi

# Unified-memory hygiene: flush stale Linux page cache before allocating ~110 GiB
if [[ "$DROP_CACHES" -eq 1 ]]; then
    echo "[launch] Flushing Linux page cache (frees unified RAM before model load)..."
    sync
    if sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null; then
        echo "[launch] Page cache dropped."
    elif [[ -t 0 ]]; then
        sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
    else
        echo "[launch WARN] Non-interactive shell without passwordless sudo; skipping drop_caches."
    fi
fi

# Print live unified memory preflight
echo "[launch] Pre-load Linux unified memory status:"
free -h

AVAIL_MIB="$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)"
if [[ "$AVAIL_MIB" -lt 114000 ]]; then
    echo "[launch WARN] MemAvailable is ${AVAIL_MIB} MiB (< 114,000 MiB)."
    echo "[launch WARN] Resident weights need 109.29 GiB (text) / 110.20 GiB (+vision) + KV/CUDA workspace."
    echo "[launch WARN] Consider re-running with --drop-caches or stopping desktop GUI (sudo systemctl stop gdm3)."
fi

# Generate runtime config with resolved model_dir, host/port, and CLI overrides
RUNTIME_CFG="${STACK_DIR}/runtime_config.yml"
mkdir -p "$(dirname "$RUNTIME_CFG")"

BASE_CFG="$BASE_CFG" \
RUNTIME_CFG="$RUNTIME_CFG" \
MODELS_ROOT="$MODELS_ROOT" \
MODEL_NAME="$MODEL_NAME" \
HOST="$HOST" \
PORT="$PORT" \
DISABLE_MTP="$DISABLE_MTP" \
ENABLE_MTP="$ENABLE_MTP" \
OVERRIDE_CACHE_MODE="$OVERRIDE_CACHE_MODE" \
python - <<'PY'
import os, yaml

with open(os.environ["BASE_CFG"], "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg.setdefault("network", {})
cfg["network"]["host"] = os.environ["HOST"]
cfg["network"]["port"] = int(os.environ["PORT"])

cfg.setdefault("model", {})
cfg["model"]["model_dir"] = os.environ["MODELS_ROOT"]
cfg["model"]["model_name"] = os.environ["MODEL_NAME"]
# Hard guardrail: NEVER preload 188.83 GiB FP8 Engram tables into 119.7 GiB unified RAM
cfg["model"]["ngram_ram"] = False

cfg.setdefault("draft_model", {})
if os.environ["DISABLE_MTP"] == "1":
    cfg["draft_model"]["draft_mode"] = "disabled"
elif os.environ.get("ENABLE_MTP") == "1":
    cfg["draft_model"]["draft_mode"] = "mtp"

if os.environ["OVERRIDE_CACHE_MODE"]:
    cfg["model"]["cache_mode"] = os.environ["OVERRIDE_CACHE_MODE"]
    cfg["draft_model"]["draft_cache_mode"] = os.environ["OVERRIDE_CACHE_MODE"]

with open(os.environ["RUNTIME_CFG"], "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

print(
    f"[launch] Active config: profile={os.path.basename(os.environ['BASE_CFG'])} "
    f"max_seq_len={cfg['model'].get('max_seq_len')} "
    f"cache_mode={cfg['model'].get('cache_mode')} "
    f"chunk_size={cfg['model'].get('chunk_size')} "
    f"vision={cfg['model'].get('vision')} "
    f"draft_mode={cfg.get('draft_model', {}).get('draft_mode')} "
    f"ngram_ram={cfg['model'].get('ngram_ram')}"
)
PY

# Critical single-Spark UMA & ExLlamaV3 >= 1.7.4 runtime environment variables
# Hard guardrail: never preload 188.83 GiB Engram tables into RAM
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export EXL3_NGRAM_CACHE_MB="0"
export EXL3_NGRAM_STREAM="1"
export EXL3_NGRAM_LOCK="0"
export EXL3_BC_MLA="${EXL3_BC_MLA:-1}"
export EXL3_MOE_SHARED_COOP="${EXL3_MOE_SHARED_COOP:-1}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"
# Single-DGX-Spark (GB10 sm_121a) optimization stack (verified 0 B swap, 128K NIAH PASS):
# - Lossless NVMe LRU + async double-buffered prefill cache for 36 coldest experts/layer (~9.1 GiB freed)
# - Zero-spill pipelined INT8 Tensor Core fused MoE kernel (exl3_moe_kernel_i8, wave-aligned GROUP_SMS=3)
# - 1-pass carry_pre mHC fused prefill kernel (hc_apply_carry_mix, 1.83x faster mHC)
# - INT8 dense prefill up to K=6 + POSIX_FADV_DONTNEED on Engram SSD reads
export EXL3_MOE_NVME_OFFLOAD="${EXL3_MOE_NVME_OFFLOAD:-36}"
export EXL3_MOE_NVME_COLD_PROFILE="${EXL3_MOE_NVME_COLD_PROFILE:-$REPO_ROOT/cold_experts_1214.json}"
export EXL3_MOE_NVME_THREADS="${EXL3_MOE_NVME_THREADS:-8}"
export EXL3_CUDA_MOE_INT8="${EXL3_CUDA_MOE_INT8:-1}"
export EXL3_MOE_GROUP_SMS="${EXL3_MOE_GROUP_SMS:-3}"
export EXL3_MOE_BATCH_RECON="${EXL3_MOE_BATCH_RECON:-1}"
export EXL3_MOE_FUSED_ROWS_WIDE="${EXL3_MOE_FUSED_ROWS_WIDE:-512}"
export EXL3_INT8_PREFILL_MAX_K="${EXL3_INT8_PREFILL_MAX_K:-6}"
export EXL3_HC_CARRY_FOLD="${EXL3_HC_CARRY_FOLD:-1}"
export EXL3_NGRAM_DONTNEED="${EXL3_NGRAM_DONTNEED:-1}"
export PYTHONPATH="${SCRIPT_DIR}/pycompat${PYTHONPATH:+:$PYTHONPATH}"

echo "[launch] Starting tabbyAPI OpenAI-compatible server at http://${HOST}:${PORT}/v1"
cd "$TABBY_DIR"
exec python main.py --config "$RUNTIME_CFG"
