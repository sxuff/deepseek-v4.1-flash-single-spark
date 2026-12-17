#!/usr/bin/env bash
# Native ARM64 (aarch64) DGX Spark (GB10, sm_121, CUDA 13) setup script.
# Builds stock ExLlamaV3 >= 1.7.4 from source targeting sm_121a and wires tabbyAPI
# with zero x86-only wheels.
#
# Usage:
#   ./scripts/setup_spark.sh
#   ./scripts/setup_spark.sh --fix-deps   # Repair pinned pure-Python/Rust deps (e.g. tokenizers<1.0) in existing venv
#
# Optional env overrides:
#   STACK_DIR="$HOME/spark-exl3"
#   VENV_DIR="$HOME/spark-exl3/.venv"
#   CUDA_HOME="/usr/local/cuda"
#   TORCH_CUDA_ARCH_LIST="12.1a"
#   PYTORCH_INDEX_URL="https://download.pytorch.org/whl/cu130"
#   EXL3_REF="master"
#   TABBY_REF="main"
#   MAX_JOBS=8

set -euo pipefail

STACK_DIR="${STACK_DIR:-$HOME/spark-exl3}"
VENV_DIR="${VENV_DIR:-$STACK_DIR/.venv}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
EXL3_REF="${EXL3_REF:-master}"
TABBY_REF="${TABBY_REF:-main}"
MAX_JOBS="${MAX_JOBS:-8}"
FIX_DEPS_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --fix-deps) FIX_DEPS_ONLY=1; shift ;;
        -h|--help)  sed -n '2,18p' "$0"; exit 0 ;;
        *)          echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

log() { printf '\n\033[1;36m[spark-setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[spark-setup WARN]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[spark-setup ERROR]\033[0m %s\n' "$*" >&2; exit 1; }

if [[ "$FIX_DEPS_ONLY" -eq 1 ]]; then
    [[ -f "$VENV_DIR/bin/activate" ]] || die "venv not found at $VENV_DIR"
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    log "Pinning ExLlamaV3 1.7.4-compatible tokenizers (<1.0; tokenizers 1.x splits Tokenizer/CompiledTokenizer)"
    pip install --no-cache-dir "tokenizers>=0.21.1,<1.0"
    python - <<'PY'
import tokenizers
from tokenizers import Tokenizer
print(f"tokenizers version: {tokenizers.__version__}")
assert hasattr(Tokenizer, "get_vocab_size") or hasattr(Tokenizer, "from_file"), "Unexpected tokenizers API"
PY
    log "Dependency repair complete!"
    exit 0
fi

# 1. Architecture & hardware sanity checks
ARCH="$(uname -m)"
if [[ "$ARCH" != "aarch64" ]]; then
    die "This recipe targets ARM64 DGX Spark (aarch64), detected: $ARCH"
fi

if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    if [[ -x "/usr/local/cuda-13.0/bin/nvcc" ]]; then
        CUDA_HOME="/usr/local/cuda-13.0"
    else
        die "CUDA toolkit (nvcc) not found under $CUDA_HOME. Install CUDA 13.0+ toolkit on DGX OS."
    fi
fi

export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export TRITON_PTXAS_PATH="${CUDA_HOME}/bin/ptxas"
export MAX_JOBS

NVCC_VER="$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n1)"
log "Detected ARM64 host with CUDA nvcc ${NVCC_VER:-unknown} at ${CUDA_HOME}"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader || true
fi

# Auto-select sm_121a on CUDA 13.0+; avoid grep -q under set -o pipefail (SIGPIPE)
if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
    PTXAS_HELP="$("$CUDA_HOME/bin/ptxas" --help 2>&1 || true)"
    if [[ "$PTXAS_HELP" == *"sm_121a"* ]]; then
        export TORCH_CUDA_ARCH_LIST="12.1a"
    else
        warn "ptxas does not list sm_121a; falling back to TORCH_CUDA_ARCH_LIST=12.1+PTX"
        export TORCH_CUDA_ARCH_LIST="12.1+PTX"
    fi
else
    export TORCH_CUDA_ARCH_LIST
fi
log "Using TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}, MAX_JOBS=${MAX_JOBS}"

# 2. Check base system packages
for bin in python3 git gcc g++ ninja; do
    if ! command -v "$bin" >/dev/null 2>&1; then
        die "Missing required tool '$bin'. Install via: sudo apt-get update && sudo apt-get install -y python3-venv python3-dev git build-essential ninja-build curl jq"
    fi
done

# 3. Create isolated Python virtual environment
mkdir -p "$STACK_DIR"
if [[ ! -d "$VENV_DIR" ]]; then
    log "Creating Python venv at $VENV_DIR"
    python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel packaging ninja

# 4. Install ARM64 CUDA 13 PyTorch (explicit cu130 wheel index; avoids x86/cu12x mismatches)
log "Installing ARM64 PyTorch from ${PYTORCH_INDEX_URL}"
pip install --upgrade torch torchvision --index-url "$PYTORCH_INDEX_URL"

python - <<'PY'
import platform, torch
print(f"Python={platform.python_version()} Arch={platform.machine()} Torch={torch.__version__} CUDA={torch.version.cuda}")
assert platform.machine() == "aarch64", f"Expected aarch64, got {platform.machine()}"
assert torch.cuda.is_available(), "CUDA is not available in PyTorch!"
cap = torch.cuda.get_device_capability(0)
name = torch.cuda.get_device_name(0)
print(f"GPU[0]={name} compute_capability={cap[0]}.{cap[1]}")
if cap != (12, 1):
    print(f"WARNING: Expected GB10 compute capability 12.1, detected {cap[0]}.{cap[1]}")
PY

# 5. Clone & build stock ExLlamaV3 >= 1.7.4 natively for sm_121a
EXL3_DIR="$STACK_DIR/exllamav3"
if [[ ! -d "$EXL3_DIR/.git" ]]; then
    log "Cloning stock turboderp-org/exllamav3 (${EXL3_REF})"
    git clone --branch "$EXL3_REF" https://github.com/turboderp-org/exllamav3.git "$EXL3_DIR"
else
    log "Updating existing ExLlamaV3 checkout at $EXL3_DIR"
    git -C "$EXL3_DIR" fetch --tags origin
    git -C "$EXL3_DIR" checkout "$EXL3_REF"
    git -C "$EXL3_DIR" pull --ff-only || true
fi

log "Installing ExLlamaV3 ARM64-safe dependencies (preserving cu130 PyTorch)"
EXL3_DIR="$EXL3_DIR" python - <<'PY'
import os, re, subprocess, sys, tomllib
from pathlib import Path

pp = Path(os.environ["EXL3_DIR"]) / "pyproject.toml"
data = tomllib.loads(pp.read_text())
deps = data.get("project", {}).get("dependencies", [])
skip = re.compile(r"^(torch|torchvision|torchaudio|triton|flash[-_]?attn|exllamav3|tokenizers)\b", re.I)
filtered = []
for dep in deps:
    if "; " in dep and "win32" in dep.lower():
        continue
    name = dep.split(";")[0].strip()
    if not name or skip.match(name):
        continue
    filtered.append(dep)

# ExLlamaV3 1.7.4 requires tokenizers < 1.0 (1.x removed Tokenizer.get_vocab_size/no_truncation/etc.)
filtered.extend(["tokenizers>=0.21.1,<1.0", "pyyaml", "pyperclip", "prompt_toolkit", "huggingface_hub", "hf_xet"])
print("Installing:", filtered)
subprocess.check_call([sys.executable, "-m", "pip", "install", *filtered])
PY

log "Compiling ExLlamaV3 CUDA extension (exllamav3_ext) for TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"
(
    cd "$EXL3_DIR"
    pip install --no-build-isolation --no-deps --force-reinstall .
)

# 6. Clone tabbyAPI & install only pure-Python/ARM64 server dependencies (never invoke start.sh)
TABBY_DIR="$STACK_DIR/tabbyAPI"
if [[ ! -d "$TABBY_DIR/.git" ]]; then
    log "Cloning theroyallab/tabbyAPI (${TABBY_REF})"
    git clone --branch "$TABBY_REF" https://github.com/theroyallab/tabbyAPI.git "$TABBY_DIR"
else
    log "Updating existing tabbyAPI checkout at $TABBY_DIR"
    git -C "$TABBY_DIR" fetch origin
    git -C "$TABBY_DIR" checkout "$TABBY_REF"
    git -C "$TABBY_DIR" pull --ff-only || true
fi

log "Installing tabbyAPI ARM64-safe dependencies (preserving compiled ExLlamaV3 & cu130 PyTorch)"
TABBY_DIR="$TABBY_DIR" python - <<'PY'
import os, re, subprocess, sys, tomllib
from pathlib import Path

pp = Path(os.environ["TABBY_DIR"]) / "pyproject.toml"
data = tomllib.loads(pp.read_text())
deps = data.get("project", {}).get("dependencies", [])
skip = re.compile(r"^(torch|torchvision|torchaudio|triton|flash[-_]?attn|exllamav2|exllamav3|winloop|tokenizers)\b", re.I)
filtered = []
for dep in deps:
    if "; " in dep and "win32" in dep.lower():
        continue
    name = dep.split(";")[0].strip()
    if not name or skip.match(name):
        continue
    filtered.append(dep)

# tabbyAPI/main.py unconditionally imports uvloop on Linux, while pyproject.toml restricts it to x86_64
filtered.append("uvloop")
print("Installing:", filtered)
subprocess.check_call([sys.executable, "-m", "pip", "install", *filtered])
PY

# 7. Final verification gate
log "Running post-install verification"
python - <<'PY'
import importlib.metadata, exllamav3, exllamav3_ext, hf_xet, fastapi, uvicorn, uvloop, torch
from exllamav3.version import __version__ as ver
from packaging.version import Version

dist_ver = importlib.metadata.version("exllamav3")
print(f"ExLlamaV3 version : {ver} (dist={dist_ver})")
print(f"exllamav3_ext     : {exllamav3_ext.__file__}")
print(f"PyTorch           : {torch.__version__} (CUDA {torch.version.cuda})")
print(f"uvloop            : {uvloop.__version__}")
print(f"hf_xet            : {getattr(hf_xet, '__version__', 'installed')}")
assert Version(ver) >= Version("1.7.4"), f"ExLlamaV3 >= 1.7.4 required, found {ver}"
PY

log "Setup complete!"
cat <<EOF

Next steps:
  1. Download the pre-quantized checkpoint (~300 GiB on local NVMe):
       ./scripts/download_model.sh
  2. Quick CLI smoke test:
       ./scripts/quick_test.sh
  3. Launch OpenAI-compatible server on http://localhost:5000/v1:
       ./scripts/launch.sh --drop-caches
EOF
