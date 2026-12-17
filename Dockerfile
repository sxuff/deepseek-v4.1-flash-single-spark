# syntax=docker/dockerfile:1.7
# NVIDIA DGX Spark (GB10, ARM64 / aarch64, sm_121 / CUDA 13) container for:
#   tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw
# Stock ExLlamaV3 >= 1.7.4 + tabbyAPI (OpenAI-compatible API server)
#
# Build on DGX Spark:
#   docker build -t dgx-spark-dsv41-exl3:latest .
#
# Override NGC PyTorch base tag if needed:
#   docker build --build-arg NGC_IMAGE=nvcr.io/nvidia/pytorch:26.10-py3 -t dgx-spark-dsv41-exl3:latest .

ARG NGC_IMAGE=nvcr.io/nvidia/pytorch:26.10-py3
FROM ${NGC_IMAGE}

ARG EXL3_REF=master
ARG TABBY_REF=main
ARG CUDA_ARCH_LIST=12.1a
ARG MAX_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST=${CUDA_ARCH_LIST} \
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    MAX_JOBS=${MAX_JOBS} \
    HF_XET_HIGH_PERFORMANCE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    EXL3_NGRAM_CACHE_MB=0 \
    EXL3_BC_MLA=1 \
    EXL3_MOE_SHARED_COOP=1 \
    EXL3_MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw

# Fail fast if built on x86_64 by accident
RUN test "$(uname -m)" = "aarch64" || (echo "ERROR: Expected aarch64 (DGX Spark GB10), got $(uname -m)" && exit 1)

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        curl \
        ca-certificates \
        ninja-build \
        build-essential \
        pkg-config \
        jq \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/spark-stack

# 1. Clone stock ExLlamaV3 (>= 1.7.4) and install non-torch pure-Python/ARM64 deps
RUN git clone --depth 1 --branch "${EXL3_REF}" https://github.com/turboderp-org/exllamav3.git /opt/spark-stack/exllamav3

# Install ExLlamaV3 dependencies from pyproject.toml while strictly preserving NGC PyTorch / Triton
RUN python3 - <<'PY'
import re, subprocess, sys, tomllib
from pathlib import Path

data = tomllib.loads(Path("/opt/spark-stack/exllamav3/pyproject.toml").read_text())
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

filtered.extend(["tokenizers>=0.21.1,<1.0", "ninja", "packaging", "wheel", "setuptools", "pyyaml", "pyperclip", "prompt_toolkit", "huggingface_hub", "hf_xet"])
print("Installing ExLlamaV3 ARM64-safe deps:", filtered)
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *filtered])
PY

# Compile ExLlamaV3 CUDA extension natively for GB10 (sm_121a) without touching NGC PyTorch
RUN cd /opt/spark-stack/exllamav3 \
    && pip install --no-build-isolation --no-deps . \
    && python3 - <<'PY'
import importlib.metadata, exllamav3, exllamav3_ext
from exllamav3.version import __version__ as ver
from packaging.version import Version
print(f"Verified stock ExLlamaV3 {ver} (dist={importlib.metadata.version('exllamav3')}) with native exllamav3_ext on aarch64")
assert Version(ver) >= Version("1.7.4"), f"Need ExLlamaV3 >= 1.7.4, got {ver}"
PY

# 2. Clone tabbyAPI and install only pure-Python/ARM64 server deps (skip x86/torch/exl3 extras)
RUN git clone --depth 1 --branch "${TABBY_REF}" https://github.com/theroyallab/tabbyAPI.git /opt/spark-stack/tabbyAPI

RUN python3 - <<'PY'
import re, subprocess, sys, tomllib
from pathlib import Path

data = tomllib.loads(Path("/opt/spark-stack/tabbyAPI/pyproject.toml").read_text())
deps = data.get("project", {}).get("dependencies", [])
skip = re.compile(r"^(torch|torchvision|torchaudio|triton|flash[-_]?attn|exllamav2|exllamav3|winloop|tokenizers)\b", re.I)
filtered = []
for dep in deps:
    if "; " in dep and ("win32" in dep.lower() or "sys_platform == 'win32'" in dep.lower()):
        continue
    name = dep.split(";")[0].strip()
    if not name or skip.match(name):
        continue
    filtered.append(dep)

# tabbyAPI/main.py unconditionally imports uvloop on Linux, but pyproject.toml gates it to x86_64
filtered.append("uvloop")
print("Installing tabbyAPI ARM64-safe deps:", filtered)
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *filtered])
PY

# 3. Copy playbook configs and helper scripts
COPY configs/ /opt/spark-stack/configs/
COPY scripts/ /opt/spark-stack/scripts/
RUN chmod +x /opt/spark-stack/scripts/*.sh /opt/spark-stack/scripts/*.py

EXPOSE 5000

WORKDIR /opt/spark-stack/tabbyAPI
ENTRYPOINT ["python3", "main.py"]
CMD ["--config", "/opt/spark-stack/configs/config.yml"]
