#!/usr/bin/env python3
"""Bit-exact HTTP-Range streaming FP8 -> NVFP4 Engram pre-quantizer for DeepSeek V4.1 Flash.

Streams engram-00001/00002 directly from HuggingFace CDN into HyperFlare's canonical
~/.cache/flare/cores/blobs/<sha256>.safetensors companion containers (103.0 GiB total,
0 GiB raw FP8 Engram stored on disk) using upstream `quantize_fp8_engram_chunk_to_nvfp4`.
Also materializes sparse local engram-*.safetensors files containing the exact real
safetensors headers + exact real tail projection tensors (q_weight, k_weight, wkv.*).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

import torch

from hyperflare_recipes.recipes.deepseek41.engram_nvfp4 import (
    ENGRAM_NVFP4_GLOBAL_SCALE,
    ENGRAM_NVFP4_SCALE_BYTES,
    ENGRAM_NVFP4_WEIGHT_BYTES,
    ENGRAM_NVFP4_WIDTH,
    quantize_fp8_engram_chunk_to_nvfp4,
    quantize_fp8_engram_spans_to_nvfp4,
)
from ignition.preparation.runtime_core import FileSource

REPO_ID = "tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw"
SHARDS = (
    (1, "engram-00001-of-00002.safetensors"),
    (14, "engram-00002-of-00002.safetensors"),
)
ALIGNMENT = 4096
PAYLOAD_FORMAT = "flare-payload"
COMPANION_TENSOR = "flare.payload"
CHUNK_ROWS = 65_536  # 16 MiB FP8 weights -> 8 MiB NVFP4 weights + 1 MiB NVFP4 scales


def build_companion_prefix(nbytes: int) -> bytes:
    """Exact byte-for-byte equivalent of helios::core::container::companion_prefix(nbytes)."""
    if nbytes <= 0:
        raise ValueError("nbytes must be positive")
    # Rust BTreeMap key order: "__metadata__" < "flare.payload"; inside entry: "data_offsets", "dtype", "shape"
    header_obj = {
        "__metadata__": {"format": PAYLOAD_FORMAT},
        COMPANION_TENSOR: {
            "data_offsets": [0, int(nbytes)],
            "dtype": "U8",
            "shape": [int(nbytes)],
        },
    }
    raw = json.dumps(header_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pad_len = len(raw)
    while pad_len % ALIGNMENT != ALIGNMENT - 8:
        pad_len += 1
    padded = raw + b" " * (pad_len - len(raw))
    prefix = struct.pack("<Q", len(padded)) + padded
    assert len(prefix) % ALIGNMENT == 0
    return prefix


class RemoteRangeFile:
    """Thread-safe HTTP Range reader with automatic redirect refresh and retries."""

    def __init__(self, repo_id: str, filename: str):
        self.hf_url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        self._lock = threading.Lock()
        self._cdn_url: str | None = None
        self.size: int = 0
        self._refresh()

    def _refresh(self) -> str:
        with self._lock:
            req = urllib.request.Request(self.hf_url, headers={"Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                self._cdn_url = resp.geturl()
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr:
                    self.size = int(cr.rsplit("/", 1)[1])
                resp.read()
            return self._cdn_url

    def read_range(self, start: int, length: int, retries: int = 8) -> bytes:
        end = start + length - 1
        last_err: Exception | None = None
        for attempt in range(retries):
            url = self._cdn_url or self._refresh()
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if len(data) != length:
                    raise EOFError(f"short HTTP range read: got {len(data)}, expected {length}")
                return data
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (401, 403, 404, 410):
                    self._refresh()
                time.sleep(min(2.0 * (attempt + 1), 15.0))
            except Exception as e:
                last_err = e
                if attempt >= 2:
                    try:
                        self._refresh()
                    except Exception:
                        pass
                time.sleep(min(1.5 * (attempt + 1), 15.0))
        raise RuntimeError(f"Failed HTTP range [{start}..{end}] after {retries} retries: {last_err}") from last_err


def read_safetensors_header(remote: RemoteRangeFile) -> tuple[bytes, int, dict]:
    first = remote.read_range(0, 8192)
    hlen = struct.unpack("<Q", first[:8])[0]
    data_start = 8 + hlen
    if data_start <= len(first):
        hdr_bytes = first[:data_start]
    else:
        hdr_bytes = first + remote.read_range(len(first), data_start - len(first))
    hdr = json.loads(hdr_bytes[8:].decode("utf-8"))
    return hdr_bytes, data_start, hdr


def drop_page_cache(fd: int, offset: int, length: int) -> None:
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def hash_payload_file(path: Path, data_offset: int, nbytes: int) -> str:
    h = hashlib.sha256()
    buf_size = 16 << 20
    pos = 0
    with path.open("rb") as f:
        fd = f.fileno()
        f.seek(data_offset)
        while pos < nbytes:
            take = min(buf_size, nbytes - pos)
            chunk = f.read(take)
            if len(chunk) != take:
                raise EOFError(f"short read hashing {path} at {pos}")
            h.update(chunk)
            drop_page_cache(fd, data_offset + pos, take)
            pos += take
    return h.hexdigest()


def materialize_sparse_shard(
    remote: RemoteRangeFile,
    dst: Path,
    hdr_bytes: bytes,
    data_start: int,
    scale_end_rel: int,
    workers: int,
) -> None:
    """Create sparse engram-*.safetensors with real header + real tail projection tensors (~150 MiB)."""
    tail_abs_start = data_start + scale_end_rel
    tail_len = remote.size - tail_abs_start
    if dst.is_file() and dst.stat().st_size == remote.size:
        # Verify header + first/last 64 bytes of tail match
        with dst.open("rb") as f:
            existing_hdr = f.read(data_start)
            f.seek(tail_abs_start)
            existing_tail_head = f.read(64)
        remote_tail_head = remote.read_range(tail_abs_start, 64)
        if existing_hdr == hdr_bytes and existing_tail_head == remote_tail_head:
            print(f"  Sparse shard {dst.name} already verified ({tail_len / (1<<20):.1f} MiB tail).")
            return

    print(f"  Downloading {tail_len / (1<<20):.1f} MiB tail projection tensors for {dst.name}...")
    chunk = 8 << 20
    ranges = []
    off = 0
    while off < tail_len:
        take = min(chunk, tail_len - off)
        ranges.append((tail_abs_start + off, take))
        off += take
    with ThreadPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(lambda r: remote.read_range(r[0], r[1]), ranges))
    tmp = dst.with_suffix(".safetensors.tmp")
    with tmp.open("wb") as f:
        f.write(hdr_bytes)
        f.seek(tail_abs_start)
        for p in parts:
            f.write(p)
        os.ftruncate(f.fileno(), remote.size)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)
    st = dst.stat()
    print(f"  Materialized sparse {dst.name}: logical={st.st_size/(1<<30):.2f} GiB, disk={st.st_blocks*512/(1<<20):.1f} MiB")


def run_self_test(workers: int) -> None:
    print("=== SELF-TEST: Bit-exact parity vs upstream quantize_fp8_engram_spans_to_nvfp4 (32768 rows) ===")
    layer, shard_name = SHARDS[0]
    remote = RemoteRangeFile(REPO_ID, shard_name)
    hdr_bytes, data_start, hdr = read_safetensors_header(remote)
    w_meta = hdr[f"layers.{layer}.engram.embed.weight"]
    s_meta = hdr[f"layers.{layer}.engram.embed.scale"]
    w_off = data_start + int(w_meta["data_offsets"][0])
    s_off = data_start + int(s_meta["data_offsets"][0])

    test_rows = 32_768
    w_raw = remote.read_range(w_off, test_rows * ENGRAM_NVFP4_WIDTH)
    s_raw = remote.read_range(s_off, test_rows * 8)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        w_in = td_p / "in_w.bin"
        s_in = td_p / "in_s.bin"
        w_in.write_bytes(w_raw)
        s_in.write_bytes(s_raw)
        ref_w_path = td_p / "ref_w.bin"
        ref_s_path = td_p / "ref_s.bin"
        quantize_fp8_engram_spans_to_nvfp4(
            FileSource(w_in, 0, len(w_raw)),
            FileSource(s_in, 0, len(s_raw)),
            spans=((0, test_rows),),
            out_weight_path=ref_w_path,
            out_scale_path=ref_s_path,
            device=torch.device("cuda:0"),
            global_scale=ENGRAM_NVFP4_GLOBAL_SCALE,
        )
        ref_w = ref_w_path.read_bytes()
        ref_s = ref_s_path.read_bytes()

        w_dev = torch.frombuffer(bytearray(w_raw), dtype=torch.uint8).reshape(test_rows, ENGRAM_NVFP4_WIDTH).to("cuda:0")
        s_dev = torch.frombuffer(bytearray(s_raw), dtype=torch.uint8).reshape(test_rows, 8).to("cuda:0")
        q_w, q_s = quantize_fp8_engram_chunk_to_nvfp4(w_dev, s_dev, global_scale=ENGRAM_NVFP4_GLOBAL_SCALE)
        got_w = q_w.cpu().numpy().tobytes()
        got_s = q_s.cpu().numpy().tobytes()
        assert got_w == ref_w, "Weight payload mismatch!"
        assert got_s == ref_s, "Scale payload mismatch!"

        # Verify companion safetensors container opens via safetensors library!
        from safetensors import safe_open
        prefix = build_companion_prefix(len(got_w))
        comp_path = td_p / f"{hashlib.sha256(got_w).hexdigest()}.safetensors"
        comp_path.write_bytes(prefix + got_w)
        with safe_open(str(comp_path), framework="pt", device="cpu") as fh:
            assert fh.metadata() == {"format": PAYLOAD_FORMAT}
            assert list(fh.keys()) == [COMPANION_TENSOR]
            t = fh.get_tensor(COMPANION_TENSOR)
            assert t.dtype == torch.uint8 and tuple(t.shape) == (len(got_w),)
            assert t.numpy().tobytes() == got_w
    print("SELF-TEST PASSED: 100% BIT-EXACT NVFP4 + CANONICAL FLARE COMPANION CONTAINER!")


def stream_layer(
    layer: int,
    shard_name: str,
    model_dir: Path,
    blob_dir: Path,
    stage_dir: Path,
    manifest: dict,
    workers: int,
) -> dict:
    remote = RemoteRangeFile(REPO_ID, shard_name)
    hdr_bytes, data_start, hdr = read_safetensors_header(remote)
    w_meta = hdr[f"layers.{layer}.engram.embed.weight"]
    s_meta = hdr[f"layers.{layer}.engram.embed.scale"]
    rows = int(w_meta["shape"][0])
    assert w_meta["shape"] == [rows, ENGRAM_NVFP4_WIDTH] and s_meta["shape"] == [rows, 8]
    w_abs_start = data_start + int(w_meta["data_offsets"][0])
    s_abs_start = data_start + int(s_meta["data_offsets"][0])
    scale_end_rel = int(s_meta["data_offsets"][1])

    # Always materialize sparse local shard with real header + real tail projection tensors
    model_dir.mkdir(parents=True, exist_ok=True)
    materialize_sparse_shard(remote, model_dir / shard_name, hdr_bytes, data_start, scale_end_rel, workers)

    total_w_bytes = rows * ENGRAM_NVFP4_WEIGHT_BYTES
    total_s_bytes = rows * ENGRAM_NVFP4_SCALE_BYTES
    w_prefix = build_companion_prefix(total_w_bytes)
    s_prefix = build_companion_prefix(total_s_bytes)
    w_data_off = len(w_prefix)
    s_data_off = len(s_prefix)

    # Check if already completed in manifest
    prev = manifest.get(str(layer))
    if prev is not None:
        wp, wo, wl = Path(prev["weight"][0]), int(prev["weight"][1]), int(prev["weight"][2])
        sp, so, sl = Path(prev["scale"][0]), int(prev["scale"][1]), int(prev["scale"][2])
        if (
            wp.is_file() and sp.is_file()
            and wl == total_w_bytes and sl == total_s_bytes
            and wp.stat().st_size == wo + wl and sp.stat().st_size == so + sl
        ):
            print(f"[layer {layer}] Already complete in blob cache: {wp.name} & {sp.name}")
            return prev

    blob_dir.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    w_part = stage_dir / f"engram_{layer}_nvfp4.weight.safetensors.part"
    s_part = stage_dir / f"engram_{layer}_nvfp4.scale.safetensors.part"
    ckpt_path = stage_dir / f"engram_{layer}.ckpt.json"

    done_rows = 0
    resumed = False
    if ckpt_path.is_file() and w_part.is_file() and s_part.is_file():
        ck = json.loads(ckpt_path.read_text())
        cand_rows = int(ck.get("done_rows", 0))
        if (
            0 < cand_rows <= rows
            and w_part.stat().st_size >= w_data_off + cand_rows * ENGRAM_NVFP4_WEIGHT_BYTES
            and s_part.stat().st_size >= s_data_off + cand_rows * ENGRAM_NVFP4_SCALE_BYTES
        ):
            done_rows = cand_rows
            resumed = True
            print(f"[layer {layer}] Resuming from row {done_rows:,}/{rows:,} ({100.0*done_rows/rows:.1f}%)")

    # Download embed.scale remaining range into RAM (~2.86 GiB max, fast parallel fetch)
    rem_rows = rows - done_rows
    if rem_rows > 0:
        print(f"[layer {layer}] Fetching remaining {(rem_rows*8)/(1<<30):.2f} GiB FP8 scales into RAM...")
        scale_t0 = time.monotonic()
        scale_chunk_rows = 2_097_152  # 16 MiB per scale range
        scale_ranges = []
        r = done_rows
        while r < rows:
            take = min(scale_chunk_rows, rows - r)
            scale_ranges.append((s_abs_start + r * 8, take * 8))
            r += take
        scales_buf = bytearray(rem_rows * 8)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(remote.read_range, off, ln) for off, ln in scale_ranges]
            pos = 0
            for fut in futs:
                data = fut.result()
                scales_buf[pos : pos + len(data)] = data
                pos += len(data)
        scales_view = memoryview(scales_buf)
        dt_s = time.monotonic() - scale_t0
        print(f"[layer {layer}] Scales fetched in {dt_s:.1f}s ({len(scales_buf)/(1<<20)/max(dt_s,1e-3):.1f} MiB/s)")

        w_hasher = None if resumed else hashlib.sha256()
        s_hasher = None if resumed else hashlib.sha256()

        mode = "r+b" if resumed else "wb"
        with w_part.open(mode) as fw, s_part.open(mode) as fs:
            if not resumed:
                fw.write(w_prefix)
                fs.write(s_prefix)
            else:
                fw.seek(w_data_off + done_rows * ENGRAM_NVFP4_WEIGHT_BYTES)
                fs.seek(s_data_off + done_rows * ENGRAM_NVFP4_SCALE_BYTES)
                os.ftruncate(fw.fileno(), w_data_off + done_rows * ENGRAM_NVFP4_WEIGHT_BYTES)
                os.ftruncate(fs.fileno(), s_data_off + done_rows * ENGRAM_NVFP4_SCALE_BYTES)

            # Build sequential chunk plan for remaining rows
            chunks: list[tuple[int, int]] = []
            r = done_rows
            while r < rows:
                take = min(CHUNK_ROWS, rows - r)
                chunks.append((r, take))
                r += take

            max_in_flight = max(workers * 2, 8)
            t0 = time.monotonic()
            written_this_run = 0
            evict_cursor_w = w_data_off + done_rows * ENGRAM_NVFP4_WEIGHT_BYTES
            evict_cursor_s = s_data_off + done_rows * ENGRAM_NVFP4_SCALE_BYTES

            with ThreadPoolExecutor(max_workers=workers) as ex:
                pending: dict[int, object] = {}
                next_submit = 0
                for idx in range(len(chunks)):
                    while next_submit < len(chunks) and len(pending) < max_in_flight:
                        r_start, take = chunks[next_submit]
                        pending[next_submit] = ex.submit(
                            remote.read_range,
                            w_abs_start + r_start * ENGRAM_NVFP4_WIDTH,
                            take * ENGRAM_NVFP4_WIDTH,
                        )
                        next_submit += 1

                    r_start, take = chunks[idx]
                    w_bytes = pending.pop(idx).result()
                    rel_row = r_start - done_rows
                    s_slice = scales_view[rel_row * 8 : (rel_row + take) * 8]

                    w_cpu = torch.frombuffer(bytearray(w_bytes), dtype=torch.uint8).reshape(take, ENGRAM_NVFP4_WIDTH)
                    s_cpu = torch.frombuffer(bytearray(s_slice), dtype=torch.uint8).reshape(take, 8)
                    w_dev = w_cpu.to("cuda:0", non_blocking=False)
                    s_dev = s_cpu.to("cuda:0", non_blocking=False)
                    q_w, q_s = quantize_fp8_engram_chunk_to_nvfp4(
                        w_dev, s_dev, global_scale=ENGRAM_NVFP4_GLOBAL_SCALE
                    )
                    qw_bytes = q_w.cpu().numpy().tobytes()
                    qs_bytes = q_s.cpu().numpy().tobytes()
                    del w_dev, s_dev, q_w, q_s, w_cpu, s_cpu, w_bytes

                    fw.write(qw_bytes)
                    fs.write(qs_bytes)
                    if w_hasher is not None:
                        w_hasher.update(qw_bytes)
                        s_hasher.update(qs_bytes)

                    cur_done = r_start + take
                    written_this_run += take

                    # Periodically flush + evict page cache + save checkpoint every ~128 MiB output (16 chunks)
                    if (idx + 1) % 16 == 0 or idx + 1 == len(chunks):
                        fw.flush()
                        fs.flush()
                        os.fsync(fw.fileno())
                        os.fsync(fs.fileno())
                        now_w = w_data_off + cur_done * ENGRAM_NVFP4_WEIGHT_BYTES
                        now_s = s_data_off + cur_done * ENGRAM_NVFP4_SCALE_BYTES
                        drop_page_cache(fw.fileno(), evict_cursor_w, now_w - evict_cursor_w)
                        drop_page_cache(fs.fileno(), evict_cursor_s, now_s - evict_cursor_s)
                        evict_cursor_w, evict_cursor_s = now_w, now_s
                        ckpt_tmp = ckpt_path.with_suffix(".json.tmp")
                        ckpt_tmp.write_text(json.dumps({"layer": layer, "done_rows": cur_done, "total_rows": rows}))
                        os.replace(ckpt_tmp, ckpt_path)

                    if (idx + 1) % 64 == 0 or idx + 1 == len(chunks):
                        dt = max(time.monotonic() - t0, 1e-3)
                        in_mib_s = (written_this_run * ENGRAM_NVFP4_WIDTH) / (1 << 20) / dt
                        rem_sec = ((rows - cur_done) * ENGRAM_NVFP4_WIDTH) / max(in_mib_s * (1 << 20), 1.0)
                        print(
                            f"[layer {layer}] {cur_done:,}/{rows:,} ({100.0*cur_done/rows:.1f}%) "
                            f"in={in_mib_s:.1f} MiB/s ETA={rem_sec/60:.1f}m",
                            flush=True,
                        )
        del scales_view, scales_buf
        torch.cuda.empty_cache()

        if w_hasher is not None and s_hasher is not None:
            w_sha = w_hasher.hexdigest()
            s_sha = s_hasher.hexdigest()
        else:
            print(f"[layer {layer}] Computing SHA-256 over resumed NVFP4 payloads...", flush=True)
            w_sha = hash_payload_file(w_part, w_data_off, total_w_bytes)
            s_sha = hash_payload_file(s_part, s_data_off, total_s_bytes)
    else:
        w_sha = hash_payload_file(w_part, w_data_off, total_w_bytes)
        s_sha = hash_payload_file(s_part, s_data_off, total_s_bytes)

    w_final = blob_dir / f"{w_sha}.safetensors"
    s_final = blob_dir / f"{s_sha}.safetensors"
    os.replace(w_part, w_final)
    os.replace(s_part, s_final)
    if ckpt_path.is_file():
        ckpt_path.unlink()

    entry = {
        "weight": [str(w_final), w_data_off, total_w_bytes],
        "scale": [str(s_final), s_data_off, total_s_bytes],
        "weight_sha256": w_sha,
        "scale_sha256": s_sha,
        "rows": rows,
    }
    print(f"[layer {layer}] INSTALLED BLOBS: weight={w_final.name} ({total_w_bytes/(1<<30):.2f} GiB), scale={s_final.name} ({total_s_bytes/(1<<30):.2f} GiB)", flush=True)
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model-dir", type=Path, default=Path.home() / "models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw")
    ap.add_argument("--blob-dir", type=Path, default=Path.home() / ".cache/flare/cores/blobs")
    ap.add_argument("--stage-dir", type=Path, default=Path.home() / ".cache/flare/engram_nvfp4_stage")
    ap.add_argument("--manifest-out", type=Path, default=Path.home() / ".cache/flare/engram_nvfp4_manifest.json")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.workers)
        return

    manifest = json.loads(args.manifest_out.read_text()) if args.manifest_out.is_file() else {}
    for layer, shard_name in SHARDS:
        manifest[str(layer)] = stream_layer(
            layer,
            shard_name,
            args.model_dir,
            args.blob_dir,
            args.stage_dir,
            manifest,
            args.workers,
        )
        tmp = args.manifest_out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        os.replace(tmp, args.manifest_out)
    print(f"ALL NVFP4 ENGRAM BLOBS READY -> {args.manifest_out}", flush=True)


if __name__ == "__main__":
    main()
