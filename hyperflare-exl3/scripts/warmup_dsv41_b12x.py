#!/usr/bin/env python3
"""Offline prototype-layer b12x + ConcurrentSharedExpert autotune cache warmer for DeepSeek V4.1 Flash EXL3.

Deduplicates identical-topology layers in DeepSeekWeightLoader.load_layer so only
~10 prototype layers (~25 GiB) are resident instead of all 40+3 layers (~108 GiB),
leaving ~90 GiB unified RAM free while b12x autotunes every kernel shape (MoE K(1,2),
K(1.5,2), K(1.5,2.5), K(2,2), MLA attention, DSA indexer, dense NVFP4, shared expert)
with autotune_effort="default" and persists winners into ~/.cache/flare/kernels/b12x/preparation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds41_bootstrap
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader


class _WarmupComplete(BaseException):
    pass


def _ensure_engram_manifest(model_dir: Path, tmpdir: Path) -> str:
    """Use real NVFP4 Engram manifest if ready, else create 0-disk sparse placeholders for warmup."""
    existing = os.environ.get("HYPERFLARE_DS41_ENGRAM_NVFP4_MANIFEST", "").strip()
    if existing and Path(existing).is_file():
        data = json.loads(Path(existing).read_text())
        if "1" in data and "14" in data:
            return existing
    cfg = json.loads((model_dir / "config.json").read_text())
    text = cfg["text_config"]
    layers = text["engram_layer_ids"]
    counts = text["engram_num_embeddings"]
    manifest = {}
    for layer, rows in zip(layers, counts, strict=True):
        rows = int(rows)
        w_path = tmpdir / f"dummy_engram_{layer}.w.bin"
        s_path = tmpdir / f"dummy_engram_{layer}.s.bin"
        with w_path.open("wb") as fw:
            os.ftruncate(fw.fileno(), rows * 128)
        with s_path.open("wb") as fs:
            os.ftruncate(fs.fileno(), rows * 16)
        manifest[str(layer)] = {
            "weight": [str(w_path), 0, rows * 128],
            "scale": [str(s_path), 0, rows * 16],
        }
    mpath = tmpdir / "warmup_engram_nvfp4_manifest.json"
    mpath.write_text(json.dumps(manifest))
    return str(mpath)


def _install_patches() -> None:
    orig_load_layer = DeepSeekWeightLoader.load_layer
    proto_cache: dict[tuple, object] = {}

    def _dedup_load_layer(self, layer: int, *, draft: bool = False):
        text = self.config.text
        prefix = f"mtp.{layer}" if draft else f"layers.{layer}"
        ffn = f"{prefix}.ffn"
        w1_t = self._sources.get(f"{ffn}.experts.0.w1.trellis")
        w2_t = self._sources.get(f"{ffn}.experts.0.w2.trellis")
        w1_shape = None if w1_t is None else tuple(w1_t.shape)
        w2_shape = None if w2_t is None else tuple(w2_t.shape)
        has_kv = (not draft) and (layer in text.get("kv_source_layer_ids", ()))
        compress_ratios = text.get("compress_ratios", ())
        comp_ratio = (
            int(compress_ratios[layer])
            if (has_kv and layer < len(compress_ratios))
            else 0
        )
        has_idx = (not draft) and (layer in text.get("index_source_layer_ids", ()))
        has_engram = (not draft) and (layer in text.get("engram_layer_ids", ()))
        engram_key = layer if has_engram else -1
        key = (
            bool(draft),
            bool(has_kv),
            comp_ratio,
            bool(has_idx),
            engram_key,
            w1_shape,
            w2_shape,
        )
        cached = proto_cache.get(key)
        if cached is not None:
            return cached
        loaded = orig_load_layer(self, layer, draft=draft)
        proto_cache[key] = loaded
        print(
            f"[warmup] Loaded prototype {'mtp' if draft else 'layer'}.{layer} "
            f"(key={key}, unique={len(proto_cache)})",
            flush=True,
        )
        return loaded

    DeepSeekWeightLoader.load_layer = _dedup_load_layer

    def _stop_before_capture(*args, **kwargs):
        print(
            "[warmup] session.tune() + shared-expert schedule tuning finished! "
            "Stopping cleanly before graph capture/export.",
            flush=True,
        )
        raise _WarmupComplete()

    ds41_bootstrap.capture_forwards = _stop_before_capture


def main() -> None:
    os.environ.setdefault("HYPERFLARE_DS41_EXL3_DENSE", "nvfp4")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:48")

    model_dir = Path(
        os.environ.get(
            "DS41_EXL3_MODEL_DIR",
            str(Path.home() / "models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw"),
        )
    )
    repo_id = os.environ.get(
        "FLARE_REPO_ID",
        "tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw",
    )

    with tempfile.TemporaryDirectory(prefix="dsv41-warmup-engram-") as td:
        os.environ["HYPERFLARE_DS41_ENGRAM_NVFP4_MANIFEST"] = _ensure_engram_manifest(
            model_dir, Path(td)
        )
        _install_patches()

        from hyperflare_recipes.cli import main as cli_main

        argv = [
            "export",
            str(model_dir),
            "--repo-id",
            repo_id,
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
            "1",
            "--draft-head-quantization",
            "nvfp4",
            "--markov-head-quantization",
            "nvfp4",
            "--engram-quantization",
            os.environ.get("ENGRAM_QUANTIZATION", "nvfp4"),
            "--verbose",
        ]
        if os.environ.get("WARMUP_NO_COMPILE", "0") == "1":
            argv.append("--no-compile")
        try:
            cli_main(argv)
        except _WarmupComplete:
            print(
                "[warmup] SUCCESS: b12x autotune cache populated offline with ~90 GiB free RAM.",
                flush=True,
            )
            sys.exit(0)


if __name__ == "__main__":
    main()
