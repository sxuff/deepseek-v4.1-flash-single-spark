#!/usr/bin/env python3
"""
Single NVIDIA DGX Spark benchmark & smoke test for stock ExLlamaV3 >= 1.7.4:
  tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw

Uses official exllamav3.model_init (handling load_with_target 3-layer DSpark MTP,
CacheLayer_quant, max_history, model.warmup, and NVMe-streamed FP8 Engram tables).

Usage:
  EXL3_NGRAM_CACHE_MB=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python3 scripts/benchmark.py \
      --model-dir /data/models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw \
      --max-seq-len 16384 --k-bits 4 --v-bits 4 --chunk-size 1024 --mtp \
      --prompt-tokens 1024 --max-new-tokens 256
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Set single-Spark UMA hygiene defaults before importing torch/exllamav3
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("EXL3_NGRAM_CACHE_MB", "0")
os.environ.setdefault("EXL3_NGRAM_STREAM", "1")
os.environ.setdefault("EXL3_NGRAM_LOCK", "0")
os.environ.setdefault("EXL3_BC_MLA", "1")
os.environ.setdefault("EXL3_MOE_SHARED_COOP", "1")

import torch
from tokenizers_compat import install_tokenizers_compat

_TOKENIZERS_COMPAT_ACTIVE = install_tokenizers_compat()

import exllamav3
from exllamav3 import Generator, Job, Model, model_init
from exllamav3.version import __version__ as EXL3_VERSION

try:
    from exllamav3.generator.sampler import ComboSampler
except ImportError:  # pragma: no cover
    from exllamav3.generator.sampler.presets import ComboSampler  # type: ignore


def default_model_dir() -> str:
    models_root = os.environ.get("MODELS_ROOT", os.path.expanduser("~/models"))
    return os.path.join(models_root, "DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw")


def read_linux_meminfo_gib() -> dict[str, float]:
    """Read Linux /proc/meminfo counters in GiB (essential on DGX Spark UMA)."""
    out: dict[str, float] = {}
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return out
    wanted = {
        "MemTotal",
        "MemAvailable",
        "MemFree",
        "Cached",
        "Buffers",
        "SwapTotal",
        "SwapFree",
        "SwapCached",
    }
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        key, _, rest = line.partition(":")
        if key in wanted:
            kb = int(rest.strip().split()[0])
            out[key] = kb / (1024.0 * 1024.0)
    if "SwapTotal" in out and "SwapFree" in out:
        out["SwapUsed"] = max(0.0, out["SwapTotal"] - out["SwapFree"])
    return out


def read_self_rss_gib() -> float | None:
    """Read current process VmRSS in GiB from /proc/self/status."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def read_cgroup_swap_gib() -> float | None:
    """Read current process cgroup v2 memory.swap.current in GiB if observable."""
    try:
        cg = Path("/proc/self/cgroup")
        if not cg.exists():
            return None
        for line in cg.read_text(encoding="utf-8").splitlines():
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == "0":
                rel = parts[2].lstrip("/")
                swap_file = Path("/sys/fs/cgroup") / rel / "memory.swap.current"
                if swap_file.exists():
                    raw = swap_file.read_text(encoding="utf-8").strip()
                    if raw.isdigit():
                        return int(raw) / (1024.0 ** 3)
    except Exception:
        return None
    return None


class ProcessMemoryGuard:
    """Process-scoped UMA & swap guard that aborts ONLY this process on sustained breach."""

    def __init__(
        self,
        min_avail_gib: float = 5.0,
        max_swap_delta_gib: float = 2.0,
        breach_seconds: float = 3.0,
        poll_interval: float = 0.25,
        json_out: str | None = None,
        run_meta: dict[str, Any] | None = None,
    ) -> None:
        self.min_avail_gib = min_avail_gib
        self.max_swap_delta_gib = max_swap_delta_gib
        self.breach_seconds = breach_seconds
        self.poll_interval = poll_interval
        self.json_out = json_out
        self.run_meta = run_meta or {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline = read_linux_meminfo_gib()
        self.baseline_swap_gib = self.baseline.get("SwapUsed", 0.0)
        self.baseline_cg_swap_gib = read_cgroup_swap_gib()
        self.min_avail_seen = self.baseline.get("MemAvailable", 0.0)
        self.max_cached_seen = self.baseline.get("Cached", 0.0)
        self.max_swap_used_seen = self.baseline_swap_gib
        self.max_swap_delta_seen = 0.0
        self.max_cg_swap_seen = self.baseline_cg_swap_gib
        self.max_self_rss_seen = read_self_rss_gib() or 0.0
        self.samples_count = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="uma_mem_guard", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def snapshot(self) -> dict[str, Any]:
        return {
            "min_avail_gib_threshold": self.min_avail_gib,
            "max_swap_delta_gib_threshold": self.max_swap_delta_gib,
            "breach_seconds_threshold": self.breach_seconds,
            "baseline_mem_available_gib": round(self.baseline.get("MemAvailable", 0.0), 4),
            "baseline_swap_used_gib": round(self.baseline_swap_gib, 4),
            "baseline_cgroup_swap_gib": (
                round(self.baseline_cg_swap_gib, 4) if self.baseline_cg_swap_gib is not None else None
            ),
            "min_mem_available_gib": round(self.min_avail_seen, 4),
            "max_page_cache_gib": round(self.max_cached_seen, 4),
            "max_swap_used_gib": round(self.max_swap_used_seen, 4),
            "max_swap_delta_gib": round(self.max_swap_delta_seen, 4),
            "max_cgroup_swap_gib": (
                round(self.max_cg_swap_seen, 4) if self.max_cg_swap_seen is not None else None
            ),
            "max_self_rss_gib": round(self.max_self_rss_seen, 4),
            "samples": self.samples_count,
        }

    def _loop(self) -> None:
        breach_since: float | None = None
        breach_reason = ""
        while not self._stop.is_set():
            m = read_linux_meminfo_gib()
            cg_swap = read_cgroup_swap_gib()
            self_rss = read_self_rss_gib()
            self.samples_count += 1
            avail = m.get("MemAvailable", 999.0)
            cached = m.get("Cached", 0.0)
            swap_used = m.get("SwapUsed", 0.0)
            swap_delta = max(0.0, swap_used - self.baseline_swap_gib)
            if avail < self.min_avail_seen:
                self.min_avail_seen = avail
            if cached > self.max_cached_seen:
                self.max_cached_seen = cached
            if swap_used > self.max_swap_used_seen:
                self.max_swap_used_seen = swap_used
            if swap_delta > self.max_swap_delta_seen:
                self.max_swap_delta_seen = swap_delta
            if cg_swap is not None and (self.max_cg_swap_seen is None or cg_swap > self.max_cg_swap_seen):
                self.max_cg_swap_seen = cg_swap
            if self_rss is not None and self_rss > self.max_self_rss_seen:
                self.max_self_rss_seen = self_rss

            cg_delta = (
                max(0.0, cg_swap - (self.baseline_cg_swap_gib or 0.0))
                if cg_swap is not None
                else 0.0
            )
            reasons = []
            if self.min_avail_gib > 0 and avail < self.min_avail_gib:
                reasons.append(f"MemAvailable={avail:.2f}GiB < {self.min_avail_gib:.2f}GiB")
            if self.max_swap_delta_gib > 0 and swap_delta > self.max_swap_delta_gib:
                reasons.append(f"HostSwapDelta={swap_delta:.2f}GiB > {self.max_swap_delta_gib:.2f}GiB")
            if self.max_swap_delta_gib > 0 and cg_delta > self.max_swap_delta_gib:
                reasons.append(f"CgroupSwapDelta={cg_delta:.2f}GiB > {self.max_swap_delta_gib:.2f}GiB")

            now = time.monotonic()
            if reasons:
                breach_reason = "; ".join(reasons)
                if breach_since is None:
                    breach_since = now
                elif now - breach_since >= self.breach_seconds:
                    receipt = {
                        "status": "safety_aborted",
                        "reason": f"Sustained memory safety breach ({now - breach_since:.2f}s): {breach_reason}",
                        "meta": self.run_meta,
                        "memory_guard": self.snapshot(),
                        "meminfo_at_abort": m,
                    }
                    if self.json_out:
                        try:
                            out_p = Path(self.json_out)
                            out_p.parent.mkdir(parents=True, exist_ok=True)
                            out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
                        except Exception:
                            pass
                    sys.stderr.write(
                        f"\n[MEM_GUARD ABORT] {receipt['reason']}\n"
                        f"[MEM_GUARD ABORT] Stopping owned benchmark process (pid={os.getpid()}).\n"
                    )
                    sys.stderr.flush()
                    sys.stdout.flush()
                    os._exit(99)
            else:
                breach_since = None
                breach_reason = ""
            self._stop.wait(self.poll_interval)


def verify_engram_disk_streaming(model: Any) -> dict[str, Any]:
    """Assert that every NGramEmbedding / Engram table streams from disk with RAM cache disabled."""
    checked = []
    visited = set()

    def walk(mod: Any) -> None:
        if id(mod) in visited:
            return
        visited.add(id(mod))
        cls_name = type(mod).__name__
        if cls_name == "NGramEmbedding":
            tbl = getattr(mod, "table", None)
            scale = getattr(mod, "scale", None)
            on_disk = bool(tbl is not None and getattr(tbl, "on_disk", False))
            scale_on_disk = True if scale is None else bool(getattr(scale, "on_disk", False))
            rc = getattr(tbl, "_rc", None) if tbl is not None else None
            mode = getattr(mod, "mode", None)
            info = {
                "key": getattr(mod, "key", "unknown"),
                "mode": mode,
                "on_disk": on_disk,
                "scale_on_disk": scale_on_disk,
                "ram_cache_cap": getattr(rc, "cap", 0) if rc is not None else 0,
            }
            checked.append(info)
            if not on_disk or not scale_on_disk:
                raise RuntimeError(f"SAFETY VIOLATION: Engram/NGram table preloaded into RAM: {info}")
            if info["ram_cache_cap"] > 0:
                raise RuntimeError(f"SAFETY VIOLATION: Engram RAM row cache enabled ({info['ram_cache_cap']}): {info}")
        for child in getattr(mod, "modules", []) or []:
            walk(child)

    walk(model)
    return {"engram_tables_checked": len(checked), "tables": checked}


def build_prompt_ids(tokenizer: Any, target_tokens: int) -> torch.Tensor:
    """Construct a deterministic DeepSeek-V4.1 prompt padded close to target_tokens."""
    header = (
        "<｜begin▁of▁sentence｜><｜System｜>"
        "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        "You are a concise, expert systems engineer.<｜User｜>"
        "You are benchmarking DeepSeek-V4.1-Flash on a single NVIDIA DGX Spark (GB10). "
        "Below is a technical log excerpt. Summarize the bottleneck and write a concise Python fix.\n\n"
    )
    filler_unit = (
        "Node spark-01 unified memory telemetry: 119.7 GiB usable LPDDR5x, "
        "resident EXL3-1.60bpw backbone 109.29 GiB, intact FP8 Engram shards streamed from local NVMe SSD, "
        "CSA2 MLA quantized KV cache active, 3-layer DSpark MTP drafter enabled. "
    )
    footer = "\n\nProvide a crisp, structured analysis followed by clean Python code.<｜Assistant｜><think>"

    text = header
    ids = tokenizer.encode(text + footer, add_bos=False, encode_special_tokens=True)
    while ids.shape[-1] < target_tokens:
        needed = target_tokens - ids.shape[-1]
        reps = max(1, needed // 48)
        text += filler_unit * reps
        ids = tokenizer.encode(text + footer, add_bos=False, encode_special_tokens=True)

    if ids.shape[-1] > target_tokens:
        suffix_ids = tokenizer.encode(footer, add_bos=False, encode_special_tokens=True)
        keep = max(32, target_tokens - suffix_ids.shape[-1])
        ids = torch.cat([ids[:, :keep], suffix_ids], dim=-1)
    return ids


def extract_draft_stats(job: Any, eos_res: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    """Read accepted, rejected, and total drafted token counters from ExLlamaV3 1.7.4 result/job objects."""
    accepted = None
    rejected = None
    drafted = None

    for src in (eos_res, job):
        if accepted is None:
            for k in ("accepted_draft_tokens", "draft_accepted", "mtp_accepted"):
                val = src.get(k) if isinstance(src, dict) else getattr(src, k, None)
                if val is not None:
                    accepted = int(val)
                    break
        if rejected is None:
            for k in ("rejected_draft_tokens", "draft_rejected", "mtp_rejected"):
                val = src.get(k) if isinstance(src, dict) else getattr(src, k, None)
                if val is not None:
                    rejected = int(val)
                    break
        if drafted is None:
            for k in ("draft_tokens", "total_draft_tokens", "draft_issued", "mtp_drafted"):
                val = src.get(k) if isinstance(src, dict) else getattr(src, k, None)
                if val is not None:
                    drafted = int(val)
                    break

    if drafted is None and accepted is not None and rejected is not None:
        drafted = accepted + rejected
    return drafted, accepted, rejected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single DGX Spark ExLlamaV3 >= 1.7.4 benchmark for DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=default_model_dir(),
        help="Path to local NVMe checkpoint directory (default: $MODELS_ROOT/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw)",
    )
    parser.add_argument("--max-seq-len", type=int, default=16384, help="KV cache size in tokens (multiple of 256)")
    parser.add_argument("--k-bits", type=int, default=4, help="Key cache quantization bits (2-8, or 16 for FP16)")
    parser.add_argument("--v-bits", type=int, default=4, help="Value cache quantization bits (2-8, or 16 for FP16)")
    parser.add_argument("--chunk-size", type=int, default=1024, help="Prefill chunk size (512-2048; lower saves RAM)")
    parser.add_argument("--prompt-tokens", type=int, default=1024, help="Target prompt length for prefill benchmark")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Tokens to generate for decode benchmark")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (DeepSeek-V4.1 default: 1.0)")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling (DeepSeek-V4.1: 0.95 or 1.0)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for matched benchmark comparisons")
    parser.add_argument("--mtp", dest="use_mtp", action="store_true", default=True, help="Enable 3-layer DSpark MTP drafter")
    parser.add_argument("--no-mtp", dest="use_mtp", action="store_false", help="Disable MTP drafter")
    parser.add_argument("--vision", action="store_true", default=False, help="Also load 0.90 GiB BF16 vision tower")
    parser.add_argument("--no-warmup", action="store_true", default=False, help="Skip post-load ExLlamaV3 warmup")
    parser.add_argument("--print-output", action="store_true", default=False, help="Stream generated text to stdout")
    parser.add_argument("--check-tokenizer", action="store_true", default=False, help="CPU-only diagnostic for Engram token map & exit")
    parser.add_argument("--inspect-footprint", action="store_true", default=False, help="CPU-only safetensors header size breakdown & exit")
    parser.add_argument("--embed-disk", action="store_true", default=False, help="Stream token embedding table from disk (-embd)")
    parser.add_argument("--json-out", type=str, default=None, help="Write structured JSON benchmark receipt to path")
    parser.add_argument("--min-avail-gib", type=float, default=5.0, help="Process memory guard: min host MemAvailable GiB (0 disables)")
    parser.add_argument("--max-swap-delta-gib", type=float, default=2.0, help="Process memory guard: max host/cgroup swap delta GiB (0 disables)")
    parser.add_argument("--guard-breach-seconds", type=float, default=3.0, help="Sustained breach duration before self-abort")
    args = parser.parse_args()

    if args.inspect_footprint:
        from collections import defaultdict
        from safetensors import safe_open
        buckets: dict[str, int] = defaultdict(int)
        by_file: dict[str, int] = {}
        model_path = Path(args.model_dir)
        for sf in sorted(model_path.glob("*.safetensors")):
            fbytes = 0
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    sl = f.get_slice(k)
                    shape = sl.get_shape()
                    dtype_s = str(sl.get_dtype())
                    el_bytes = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}.get(dtype_s, 2)
                    nbytes = el_bytes
                    for d in shape:
                        nbytes *= d
                    fbytes += nbytes
                    if "engram.embed" in k:
                        cat = "engram_disk"
                    elif "vision" in k or k.startswith("visual"):
                        cat = "vision"
                    elif any(k.startswith(p) for p in ("model.layers.40.", "model.layers.41.", "model.layers.42.")) or "mtp" in k or "dspark" in k:
                        cat = "mtp_layers_40_42"
                    elif "embed" in k and "engram" not in k:
                        cat = "embed_tokens"
                    elif "lm_head" in k or "output" in k and ".layers." not in k:
                        cat = "lm_head"
                    else:
                        cat = "text_trunk_0_39"
                    buckets[cat] += nbytes
            by_file[sf.name] = fbytes
        print("=== Safetensors Header Size Breakdown (GiB) ===")
        for cat, b in sorted(buckets.items()):
            print(f"  {cat:22s}: {b / (1024**3):8.3f} GiB")
        total_no_engram = sum(b for k, b in buckets.items() if k != "engram_disk")
        text_no_mtp = buckets["text_trunk_0_39"] + buckets["embed_tokens"] + buckets["lm_head"]
        text_no_mtp_no_emb = buckets["text_trunk_0_39"] + buckets["lm_head"]
        print(f"  {'TOTAL_NON_ENGRAM':22s}: {total_no_engram / (1024**3):8.3f} GiB")
        print(f"  {'TEXT_WITH_MTP':22s}: {(text_no_mtp + buckets['mtp_layers_40_42']) / (1024**3):8.3f} GiB")
        print(f"  {'TEXT_NO_MTP':22s}: {text_no_mtp / (1024**3):8.3f} GiB")
        print(f"  {'TEXT_NO_MTP_EMBD':22s}: {text_no_mtp_no_emb / (1024**3):8.3f} GiB")
        m = read_linux_meminfo_gib()
        print(f"  Current MemAvailable  : {m.get('MemAvailable', 0):.2f} GiB (Total={m.get('MemTotal', 0):.2f} GiB)")
        print(f"  Budget for >=5GiB free: {max(0.0, m.get('MemAvailable', 0) - 5.0):.2f} GiB")
        return

    if args.check_tokenizer:
        import tokenizers
        from exllamav3.architecture.deepseek_v41 import engram_token_map
        tok_path = os.path.join(args.model_dir, "tokenizer.json")
        tmap = engram_token_map(tok_path)
        tok = tokenizers.Tokenizer.from_file(tok_path)
        n_vocab = tok.get_vocab_size(with_added_tokens=True)
        norm = tokenizers.normalizers.Sequence([
            tokenizers.normalizers.NFKC(),
            tokenizers.normalizers.NFD(),
            tokenizers.normalizers.StripAccents(),
            tokenizers.normalizers.Lowercase(),
            tokenizers.normalizers.Replace(tokenizers.Regex(r"[ \t\r\n]+"), " "),
            tokenizers.normalizers.Replace(tokenizers.Regex(r"^ $"), "\ue000"),
            tokenizers.normalizers.Strip(),
            tokenizers.normalizers.Replace("\ue000", " "),
        ])
        print(f"tokenizers.__version__ = {tokenizers.__version__}")
        print(f"get_vocab_size(True) = {n_vocab} | len(get_vocab(True)) = {len(tok.get_vocab(with_added_tokens=True))}")
        print(f"engram_token_map unique = {int(tmap.max()) + 1} (expected 99092)")
        for idx in range(max(0, n_vocab - 10), n_vocab):
            print(f"  id={idx}: token={tok.id_to_token(idx)!r} decode={tok.decode([idx], skip_special_tokens=False)!r}")
        return

    # Hard guardrail: enforce zero Engram RAM preload
    if os.environ.get("EXL3_NGRAM_STREAM", "1") == "0" or os.environ.get("EXL3_NGRAM_LOCK", "0") != "0":
        raise RuntimeError("SAFETY VIOLATION: EXL3_NGRAM_STREAM=0 or EXL3_NGRAM_LOCK!=0 is forbidden on single DGX Spark.")
    if int(os.environ.get("EXL3_NGRAM_CACHE_MB", "0")) != 0:
        raise RuntimeError("SAFETY VIOLATION: EXL3_NGRAM_CACHE_MB must be 0 on single DGX Spark.")

    if args.max_seq_len % 256 != 0:
        raise ValueError(f"--max-seq-len must be a multiple of 256, got {args.max_seq_len}")
    if args.prompt_tokens + args.max_new_tokens > args.max_seq_len:
        raise ValueError("prompt_tokens + max_new_tokens exceeds max_seq_len")

    run_meta = {
        "model_dir": args.model_dir,
        "max_seq_len": args.max_seq_len,
        "k_bits": args.k_bits,
        "v_bits": args.v_bits,
        "chunk_size": args.chunk_size,
        "prompt_tokens_target": args.prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "use_mtp": args.use_mtp,
        "vision": args.vision,
        "no_warmup": args.no_warmup,
        "exllamav3_version": EXL3_VERSION,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }

    print(f"ExLlamaV3 : {EXL3_VERSION}")
    print(f"PyTorch   : {torch.__version__} | CUDA {torch.version.cuda}")
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU[0]    : {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})")
    mem_before = read_linux_meminfo_gib()
    if mem_before:
        print(
            f"Host UMA (pre-load) : Total={mem_before.get('MemTotal', 0):.2f} GiB | "
            f"Available={mem_before.get('MemAvailable', 0):.2f} GiB | "
            f"PageCache={mem_before.get('Cached', 0):.2f} GiB | "
            f"SwapUsed={mem_before.get('SwapUsed', 0):.2f} GiB"
        )

    guard = ProcessMemoryGuard(
        min_avail_gib=args.min_avail_gib,
        max_swap_delta_gib=args.max_swap_delta_gib,
        breach_seconds=args.guard_breach_seconds,
        json_out=args.json_out,
        run_meta=run_meta,
    )
    guard.start()

    try:
        # 1. Load via official exllamav3.model_init (properly handles load_with_target DSpark MTP)
        mi_parser = argparse.ArgumentParser()
        model_init.add_args(
            mi_parser,
            cache=True,
            default_cache_size=args.max_seq_len,
            default_recurrent_cache_size=0.25,
            default_autosplit_max_batch_size=1,
            add_draft_model_args=True,
            default_chunk_size=args.chunk_size,
        )
        mi_argv = [
            "-m", args.model_dir,
            "-cs", str(args.max_seq_len),
            "-chunk_size", str(args.chunk_size),
            "-ambs", "1",
        ]
        if args.k_bits < 16 or args.v_bits < 16:
            mi_argv.extend(["-cq", f"{args.k_bits},{args.v_bits}"])
        if args.use_mtp:
            mi_argv.append("-mtp")
        if args.embed_disk:
            mi_argv.append("-embd")
        if args.no_warmup:
            mi_argv.append("-nw")

        mi_args = mi_parser.parse_args(mi_argv)

        t_load0 = time.perf_counter()
        model, config, cache, tokenizer, draft_model, draft_config, draft_cache = model_init.init(mi_args)
        engram_check = verify_engram_disk_streaming(model)

        vision_model = None
        if args.vision:
            vision_model = Model.from_config(config, component="vision")
            vision_model.load(progressbar=False)
        t_load = time.perf_counter() - t_load0

        mem_post_load = read_linux_meminfo_gib()

        # 2. Construct Generator
        gen_sig = inspect.signature(Generator.__init__).parameters
        gen_kwargs: dict[str, Any] = {
            "model": model,
            "cache": cache,
            "tokenizer": tokenizer,
            "max_batch_size": 1,
            "max_chunk_size": args.chunk_size,
        }
        if "recurrent_cache_size" in gen_sig:
            gen_kwargs["recurrent_cache_size"] = 256 * 1024 * 1024
        if draft_model is not None and "draft_model" in gen_sig:
            gen_kwargs["draft_model"] = draft_model
        if draft_cache is not None and "draft_cache" in gen_sig:
            gen_kwargs["draft_cache"] = draft_cache
        if "record_draft_stats" in gen_sig:
            gen_kwargs["record_draft_stats"] = True

        generator = Generator(**gen_kwargs)

        # 3. Prepare prompt and DeepSeek-V4.1 ComboSampler
        input_ids = build_prompt_ids(tokenizer, args.prompt_tokens)
        actual_prompt_tokens = int(input_ids.shape[-1])
        sampler = ComboSampler(temperature=args.temperature, top_p=args.top_p)

        stop_conditions = []
        for tok_str in ("<｜end▁of▁sentence｜>", "<|eos|>"):
            try:
                tid = tokenizer.single_id(tok_str)
                if tid is not None:
                    stop_conditions.append(tid)
            except Exception:
                pass
        if getattr(config, "eos_token_id_list", None):
            for tid in config.eos_token_id_list:
                if tid is not None and tid not in stop_conditions:
                    stop_conditions.append(tid)

        job_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": args.max_new_tokens,
            "sampler": sampler,
            "seed": args.seed,
        }
        if stop_conditions:
            job_kwargs["stop_conditions"] = stop_conditions

        torch.cuda.synchronize()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        job = Job(**job_kwargs)
        generator.enqueue(job)

        # 4. Run generation & measure prefill + decode timing + TTFT
        t_start = time.perf_counter()
        t_first_token: float | None = None
        eos_res: dict[str, Any] = {}
        streamed_text: list[str] = []

        remaining_fn = (
            generator.num_remaining_jobs
            if hasattr(generator, "num_remaining_jobs")
            else generator.num_generating_jobs
        )
        while remaining_fn() > 0:
            results = generator.iterate()
            for res in results:
                if res.get("stage") == "error":
                    raise RuntimeError(f"ExLlamaV3 generation error: {res.get('error')}")
                if res.get("stage") == "streaming":
                    chunk = res.get("text", "")
                    if chunk and t_first_token is None:
                        torch.cuda.synchronize()
                        t_first_token = time.perf_counter()
                    if chunk:
                        streamed_text.append(chunk)
                        if args.print_output:
                            print(chunk, end="", flush=True)
                if res.get("eos"):
                    eos_res = res

        torch.cuda.synchronize()
        t_end = time.perf_counter()
        if args.print_output:
            print()

        # 5. Aggregate telemetry
        reported_prompt_tokens = int(eos_res.get("prompt_tokens") or actual_prompt_tokens)
        cached_tokens = int(eos_res.get("cached_tokens") or 0)
        new_tokens = int(
            eos_res.get("new_tokens")
            or getattr(job, "new_tokens", 0)
            or max(1, tokenizer.encode("".join(streamed_text)).shape[-1])
        )
        ttft_s = (t_first_token - t_start) if t_first_token is not None else (t_end - t_start)
        time_prefill = eos_res.get("time_prefill")
        if time_prefill is None or float(time_prefill) <= 0:
            time_prefill = getattr(job, "time_prefill", None)
        time_generate = eos_res.get("time_generate")
        if time_generate is None or float(time_generate) <= 0:
            time_generate = getattr(job, "time_generate", None)

        if not time_prefill or float(time_prefill) <= 0:
            time_prefill = ttft_s
        if not time_generate or float(time_generate) <= 0:
            time_generate = (t_end - t_first_token) if t_first_token else max(1e-6, t_end - t_start)

        prefill_tokens_uncached = max(1, reported_prompt_tokens - cached_tokens)
        prefill_tps = prefill_tokens_uncached / max(1e-6, float(time_prefill))
        decode_tps = new_tokens / max(1e-6, float(time_generate))

        drafted, accepted, rejected = extract_draft_stats(job, eos_res)
        acc_pct = (100.0 * accepted / drafted) if (drafted and accepted is not None) else None
        draft_rounds = getattr(job, "draft_stats", None) or []

        mem_after = read_linux_meminfo_gib()
        cuda_alloc = torch.cuda.memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
        cuda_peak = torch.cuda.max_memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
        cuda_peak_reserved = torch.cuda.max_memory_reserved() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
        guard_summary = guard.snapshot()

        print("\n================ Single DGX Spark Benchmark Summary ================")
        print(f"Checkpoint        : {args.model_dir}")
        print(
            f"Config            : ctx={args.max_seq_len} | KV=Q{args.k_bits}/Q{args.v_bits} | "
            f"chunk={args.chunk_size} | MTP={'ON' if args.use_mtp else 'OFF'} | vision={'ON' if args.vision else 'OFF'} | seed={args.seed}"
        )
        print(f"Engram Disk Guard : verified ({engram_check['engram_tables_checked']} tables on_disk=True, ram_cache=0)")
        print(f"Load Time         : {t_load:.2f} s")
        print(f"TTFT              : {ttft_s:.3f} s")
        print(f"Prefill           : {prefill_tokens_uncached} tok (total={reported_prompt_tokens}, cached={cached_tokens}) in {float(time_prefill):.3f} s -> {prefill_tps:.2f} tok/s")
        print(f"Decode            : {new_tokens} tok in {float(time_generate):.3f} s -> {decode_tps:.2f} tok/s (eos_reason={eos_res.get('eos_reason')})")
        if args.use_mtp:
            if drafted and accepted is not None:
                print(
                    f"MTP Draft Stats   : accepted={accepted} / drafted={drafted} "
                    f"(rejected={rejected}, {acc_pct:.1f}% acceptance, rounds={len(draft_rounds)})"
                )
            elif accepted is not None:
                print(f"MTP Draft Stats   : accepted_draft_tokens={accepted} / generated={new_tokens}")
            else:
                print("MTP Draft Stats   : unavailable (draft counters not returned by generator)")
        print(f"CUDA Alloc / Peak : {cuda_alloc:.2f} GiB / {cuda_peak:.2f} GiB (reserved peak {cuda_peak_reserved:.2f} GiB)")
        if mem_after:
            print(
                f"Host UMA (post)   : Available={mem_after.get('MemAvailable', 0):.2f} GiB | "
                f"MinAvail={guard_summary['min_mem_available_gib']:.2f} GiB | "
                f"PageCache={mem_after.get('Cached', 0):.2f} GiB | "
                f"SwapDelta={guard_summary['max_swap_delta_gib']:.2f} GiB"
            )
        print("====================================================================")

        if args.json_out:
            receipt = {
                "status": "measured",
                "meta": run_meta,
                "engram_check": engram_check,
                "metrics": {
                    "load_time_s": round(t_load, 4),
                    "ttft_s": round(ttft_s, 4),
                    "prompt_tokens": reported_prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "prefill_tokens_uncached": prefill_tokens_uncached,
                    "time_prefill_s": round(float(time_prefill), 4),
                    "prefill_tps": round(prefill_tps, 3),
                    "generated_tokens": new_tokens,
                    "time_generate_s": round(float(time_generate), 4),
                    "decode_tps": round(decode_tps, 3),
                    "eos_reason": eos_res.get("eos_reason"),
                    "mtp_accepted": accepted,
                    "mtp_rejected": rejected,
                    "mtp_drafted": drafted,
                    "mtp_acceptance_pct": round(acc_pct, 2) if acc_pct is not None else None,
                    "mtp_rounds": len(draft_rounds),
                    "cuda_alloc_gib": round(cuda_alloc, 4),
                    "cuda_peak_allocated_gib": round(cuda_peak, 4),
                    "cuda_peak_reserved_gib": round(cuda_peak_reserved, 4),
                },
                "meminfo_pre_load": mem_before,
                "meminfo_post_load": mem_post_load,
                "meminfo_post_run": mem_after,
                "memory_guard": guard_summary,
                "generated_text": "".join(streamed_text),
            }
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[benchmark] Wrote JSON receipt to {out_p}")

        _ = (vision_model, draft_config)
    finally:
        guard.stop()


if __name__ == "__main__":
    main()
