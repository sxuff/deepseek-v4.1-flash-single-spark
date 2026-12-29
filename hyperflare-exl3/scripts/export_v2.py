#!/usr/bin/env python3
"""DeepSeek V4.1 Flash EXL3 v2 export runner with optional post-capture disk-reclaim hook.

When HYPERFLARE_RELEASE_SHARDS_BEFORE_EXPORT=1 and free disk space before writing the
~108 GiB GPU weight blobs is below 130 GiB, unlinks `model-*-of-*.safetensors` ONLY
AFTER ModelWeights.load(), Tables.prepare(), session.tune(), and capture_forwards() have
all succeeded in GPU RAM (export_core never reads source weight shards again).
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil

from ignition.preparation import model_core


def _install_safe_disk_reclaim(model_dir: Path) -> None:
    if os.environ.get("HYPERFLARE_RELEASE_SHARDS_BEFORE_EXPORT", "0") != "1":
        return
    orig_export_core = model_core.export_core

    def _wrapped_export_core(*args, **kwargs):
        cache_dir = Path.home() / ".cache/flare/cores"
        cache_dir.mkdir(parents=True, exist_ok=True)
        free_gib = shutil.disk_usage(cache_dir).free / (1 << 30)
        print(f"[export_v2] Pre-export_core free disk: {free_gib:.1f} GiB", flush=True)
        if free_gib < 130.0:
            freed = 0
            for shard in sorted(model_dir.glob("model-*-of-*.safetensors")):
                sz = shard.stat().st_size
                shard.unlink()
                freed += sz
            free_after = shutil.disk_usage(cache_dir).free / (1 << 30)
            print(
                f"[export_v2] Capture complete in RAM! Reclaimed {freed/(1<<30):.1f} GiB "
                f"from source model shards -> {free_after:.1f} GiB free for GPU core dump.",
                flush=True,
            )
        return orig_export_core(*args, **kwargs)

    model_core.export_core = _wrapped_export_core


def main() -> None:
    os.environ.setdefault("HYPERFLARE_DS41_EXL3_DENSE", "nvfp4")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:48")

    model_dir = Path(
        os.environ.get(
            "DS41_EXL3_MODEL_DIR",
            str(Path.home() / "models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw"),
        )
    )
    _install_safe_disk_reclaim(model_dir)

    from hyperflare_recipes.cli import main as cli_main

    argv = [
        "export",
        str(model_dir),
        "--repo-id",
        os.environ.get("FLARE_REPO_ID", "tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw"),
        "--gpus",
        os.environ.get("GPUS", "0"),
        "--max-concurrency",
        os.environ.get("MAX_CONCURRENCY", "4"),
        "--image-concurrency",
        os.environ.get("IMAGE_CONCURRENCY", "1"),
        "--prefill-chunk-size",
        os.environ.get("PREFILL_CHUNK_SIZE", "512"),
        "--mtp-draft-tokens",
        os.environ.get("MTP_DRAFT_TOKENS", "7"),
        "--speculative-token-capacity",
        os.environ.get("SPECULATIVE_TOKEN_CAPACITY", "32"),
        "--speculative-graph-budget",
        os.environ.get("SPECULATIVE_GRAPH_BUDGET", "24"),
        "--autotune-effort",
        os.environ.get("AUTOTUNE_EFFORT", "default"),
        "--compile-workers",
        os.environ.get("COMPILE_WORKERS", "1"),
        "--draft-head-quantization",
        "nvfp4",
        "--markov-head-quantization",
        "nvfp4",
        "--engram-quantization",
        os.environ.get("ENGRAM_QUANTIZATION", "nvfp4"),
        "--verbose",
    ]
    if os.environ.get("NO_COMPILE", "0") == "1":
        argv.append("--no-compile")
    cli_main(argv)


if __name__ == "__main__":
    main()
