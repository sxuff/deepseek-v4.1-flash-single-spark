#!/usr/bin/env python3
"""DeepSeek V4.1 Flash EXL3 v2 full verification & throughput benchmark suite.

Apples-to-apples match against v1 receipts:
  - Quality gates: arithmetic (313*307+129-137=96083), parallel tool calling (2/2),
    4-image Vision VQA (4/4 exact shapes/colors), 32K/64K/128K NIAH (3/3 exact).
  - Decode throughput: Prose x1/x2/x3/x4 (256 tok), Coding x1 greedy/temp1 & x4 temp1 (512 tok).
  - Cold Prefill: 4K / 8K / 16K / 64K / 128K unique uncached prompts.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import struct
import time
import urllib.request
import zlib


def make_shape_png(bg: tuple[int, int, int], fg: tuple[int, int, int], shape: str, size: int = 256) -> str:
    """Pure-Python PNG generator (no PIL dependency) for deterministic 4-image Vision VQA."""
    cx = cy = size // 2
    r = size // 3
    rows = []
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            dx, dy = x - cx, y - cy
            inside = False
            if shape == "circle":
                inside = dx * dx + dy * dy <= r * r
            elif shape == "square":
                inside = abs(dx) <= r and abs(dy) <= r
            elif shape == "triangle":
                top_y = cy - r
                bot_y = cy + r
                if top_y <= y <= bot_y:
                    half_w = int(r * (y - top_y) / max(bot_y - top_y, 1))
                    inside = abs(dx) <= half_w
            elif shape == "cross":
                arm = r // 3
                inside = (abs(dx) <= arm and abs(dy) <= r) or (abs(dy) <= arm and abs(dx) <= r)
            row.extend(fg if inside else bg)
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def post_stream(base_url: str, payload: dict, timeout: float = 600.0) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps({**payload, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first_tok_t = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage = None
    finish_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or ""
                if (c or rc) and first_tok_t is None:
                    first_tok_t = time.monotonic()
                if c:
                    content_parts.append(c)
                if rc:
                    reasoning_parts.append(rc)
    t_end = time.monotonic()
    if first_tok_t is None:
        first_tok_t = t_end
    ttft_s = first_tok_t - t0
    gen_s = max(t_end - first_tok_t, 1e-6)
    usage = usage or {}
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    tps = (comp_toks - 1) / gen_s if comp_toks > 1 else (comp_toks / max(t_end - t0, 1e-6))
    return {
        "t0": t0,
        "first_tok_t": first_tok_t,
        "t_end": t_end,
        "ttft_s": round(ttft_s, 4),
        "wall_s": round(t_end - t0, 4),
        "gen_s": round(gen_s, 4),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "tps": round(tps, 2),
        "prefill_tps": round(prompt_toks / max(ttft_s, 1e-6), 2),
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def post_nonstream(base_url: str, payload: dict, timeout: float = 300.0) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps({**payload, "stream": False}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    data["_wall_s"] = round(dt, 4)
    return data


def run_concurrent_decode(base_url: str, model: str, prompts: list[str], max_tokens: int, temperature: float) -> dict:
    def one(p: str) -> dict:
        return post_stream(
            base_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": p}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "ignore_eos": True,
            },
        )

    t_wall0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        results = list(ex.map(one, prompts))
    t_wall1 = time.monotonic()
    tot_toks = sum(r["completion_tokens"] for r in results)
    min_first = min(r["first_tok_t"] for r in results)
    max_end = max(r["t_end"] for r in results)
    overlap_s = max(max_end - min_first, 1e-6)
    agg_tps = tot_toks / overlap_s
    stream_avg_tps = sum(r["tps"] for r in results) / len(results)
    avg_ttft_ms = 1000.0 * sum(r["ttft_s"] for r in results) / len(results)
    return {
        "concurrency": len(prompts),
        "temperature": temperature,
        "agg_tps": round(agg_tps, 2),
        "stream_avg_tps": round(stream_avg_tps, 2),
        "avg_ttft_ms": round(avg_ttft_ms, 1),
        "overlap_s": round(overlap_s, 3),
        "wall_s": round(t_wall1 - t_wall0, 3),
        "total_tokens": tot_toks,
        "per_stream": [
            {
                "tps": r["tps"],
                "ttft_ms": round(r["ttft_s"] * 1000.0, 1),
                "toks": r["completion_tokens"],
                "cached": r["cached_tokens"],
            }
            for r in results
        ],
    }


def make_unique_haystack(target_words: int, salt: str, needle: str | None = None, needle_pos: float = 0.52) -> str:
    # Deterministic unique filler per test so prefix cache stays 0% hit (true cold prefill)
    words_per_para = 48
    n_paras = max(1, target_words // words_per_para)
    needle_idx = int(n_paras * needle_pos)
    paras = []
    for i in range(n_paras):
        if needle is not None and i == needle_idx:
            paras.append(f"RECORD {salt}-{i:05d}: The secret verification code for this archive is {needle}. Keep it exact.")
        paras.append(
            f"Archive entry {salt}-{i:05d} documents regional maritime logistics, hydrographic depth surveys, "
            f"port crane schedules, container manifest checksums {(i * 7919 + 104729) % 999983}, tidal elevation "
            f"telemetry across beacon sector {(i * 31) % 97}, and routine harbor pilotage dispatch logs."
        )
    return "\n".join(paras)


def run_quality_gates(base_url: str, model: str) -> dict:
    out: dict = {}

    # 1. Math1 (313*307+129-137 = 96083)
    print("[gate] math1_96083...", flush=True)
    r = post_stream(
        base_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Compute 313 * 307 + 129 - 137 step by step and give the final integer."}],
            "max_tokens": 512,
            "temperature": 0.0,
        },
    )
    out["math1_96083"] = {
        "pass": "96083" in r["content"].replace(",", ""),
        "tps": r["tps"],
        "ttft_s": r["ttft_s"],
        "content": r["content"][:400],
    }

    # 2. Parallel tool calling (2/2)
    print("[gate] tool_calling...", flush=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "unit"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert currency amount",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "from": {"type": "string"},
                        "to": {"type": "string"},
                    },
                    "required": ["amount", "from", "to"],
                },
            },
        },
    ]
    tc = post_nonstream(
        base_url,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Call both tools in parallel: get the weather in Tokyo in celsius, and convert 100 USD to EUR.",
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 512,
        },
    )
    ch = tc["choices"][0]
    calls = ch["message"].get("tool_calls") or []
    names = {c["function"]["name"] for c in calls}
    out["tool_calling"] = {
        "pass": ch.get("finish_reason") == "tool_calls" and names == {"get_weather", "convert_currency"} and len(calls) == 2,
        "finish_reason": ch.get("finish_reason"),
        "tool_calls": calls,
    }

    # 3. 4-Image Vision VQA
    print("[gate] vision_4img...", flush=True)
    imgs = [
        make_shape_png((255, 255, 255), (220, 20, 20), "circle"),
        make_shape_png((255, 255, 255), (20, 60, 220), "square"),
        make_shape_png((255, 255, 255), (20, 180, 40), "triangle"),
        make_shape_png((255, 255, 255), (235, 200, 10), "cross"),
    ]
    v = post_stream(
        base_url,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Identify the color and shape in each of the 4 images in order as a numbered list 1-4."},
                        *[{"type": "image_url", "image_url": {"url": u}} for u in imgs],
                    ],
                }
            ],
            "max_tokens": 256,
            "temperature": 0.0,
        },
    )
    low = v["content"].lower()
    v_pass = all(k in low for k in ("red", "circle", "blue", "square", "green", "triangle", "yellow")) and (
        "cross" in low or "plus" in low
    )
    out["vision_4img"] = {
        "pass": v_pass,
        "ttft_s": v["ttft_s"],
        "tps": v["tps"],
        "prompt_tokens": v["prompt_tokens"],
        "content": v["content"][:400],
    }
    return out


def run_decode_suite(base_url: str, model: str, run_tag: str) -> dict:
    prose_prompts = [
        f"[{run_tag}-p1] Write a detailed, vivid technical essay about how modern oceanic submarine fiber-optic cables are engineered, laid, powered, and repaired at abyssal depths.",
        f"[{run_tag}-p2] Write a detailed historical and engineering narrative explaining how mechanical marine chronometers solved the longitude problem at sea.",
        f"[{run_tag}-p3] Write a comprehensive architectural overview of high-speed rail signaling systems, track geometry, aerodynamic nose design, and regenerative braking.",
        f"[{run_tag}-p4] Write an in-depth technical essay on how deep-space radio interferometry arrays synchronize atomic clocks across continents to image black hole horizons.",
    ]
    coding_prompts = [
        f"[{run_tag}-c1] Write a complete, clean, production-grade Rust implementation of a lock-free SPSC ring buffer with cache-line padding, batch push/pop, and thorough unit tests.",
        f"[{run_tag}-c2] Write a complete Python implementation of an asynchronous B+ tree key-value store with write-ahead logging, range scans, and crash recovery tests.",
        f"[{run_tag}-c3] Write a complete C++20 implementation of a concurrent LRU+LFU hybrid cache with sharded locks, TTL expiration, and benchmark harness.",
        f"[{run_tag}-c4] Write a complete Go implementation of a Raft consensus state machine with log compaction, snapshot streaming, and deterministic simulation tests.",
    ]
    prose = {}
    for c in (1, 2, 3, 4):
        print(f"[decode] prose x{c}...", flush=True)
        prose[f"x{c}"] = run_concurrent_decode(base_url, model, prose_prompts[:c], max_tokens=256, temperature=1.0)
    coding = {}
    print("[decode] coding x1 greedy...", flush=True)
    coding["x1_greedy"] = run_concurrent_decode(base_url, model, coding_prompts[:1], max_tokens=512, temperature=0.0)
    print("[decode] coding x1 temp1...", flush=True)
    coding["x1_temp1"] = run_concurrent_decode(base_url, model, coding_prompts[:1], max_tokens=512, temperature=1.0)
    print("[decode] coding x4 temp1...", flush=True)
    coding["x4_temp1"] = run_concurrent_decode(base_url, model, coding_prompts[:4], max_tokens=512, temperature=1.0)
    return {"prose": prose, "coding": coding}


def run_prefill_and_niah(base_url: str, model: str, run_tag: str, include_128k: bool = True) -> dict:
    prefill = {}
    # Match exact v1 token counts (~5.3K, ~10.5K, ~20.8K, ~83K, ~166K)
    specs = [("4k", 3200), ("8k", 6400), ("16k", 12800), ("64k", 51200)]
    if include_128k:
        specs.append(("128k", 102400))
    for label, words in specs:
        print(f"[prefill] cold {label}...", flush=True)
        hay = make_unique_haystack(words, f"{run_tag}-pf-{label}")
        r = post_stream(
            base_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": hay + "\n\nReply with just the single word OK."}],
                "max_tokens": 16,
                "temperature": 0.0,
            },
        )
        prefill[label] = {
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "ttft_s": r["ttft_s"],
            "prefill_tps": r["prefill_tps"],
            "completion_tokens": r["completion_tokens"],
        }

    niah = {}
    niah_specs = [
        ("32k", 25600, "ALPHA-7392-COBALT"),
        ("64k", 51200, "ORION-4819-QUARTZ"),
    ]
    if include_128k:
        niah_specs.append(("128k", 102400, "ZENITH-9054-AMBER"))
    for label, words, needle in niah_specs:
        print(f"[niah] {label} ({needle})...", flush=True)
        hay = make_unique_haystack(words, f"{run_tag}-niah-{label}", needle=needle)
        r = post_stream(
            base_url,
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": hay + "\n\nWhat is the exact secret verification code mentioned in the archive? Output ONLY the code.",
                    }
                ],
                "max_tokens": 128,
                "temperature": 0.0,
            },
        )
        niah[label] = {
            "pass": needle in r["content"],
            "expected": needle,
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "ttft_s": r["ttft_s"],
            "prefill_tps": r["prefill_tps"],
            "decode_tps": r["tps"],
            "completion_tokens": r["completion_tokens"],
            "content": r["content"][:200],
        }
    return {"prefill": prefill, "niah": niah}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:5000")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw")
    ap.add_argument("--suite", choices=("all", "quality", "decode", "prefill", "quick"), default="all")
    ap.add_argument("--tag", default=f"v2-{int(time.time())}")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    res: dict = {"tag": args.tag, "suite": args.suite}
    if args.suite in ("all", "quality"):
        res["quality"] = run_quality_gates(args.base_url, args.model)
    if args.suite in ("all", "decode", "quick"):
        res["decode"] = run_decode_suite(args.base_url, args.model, args.tag)
    if args.suite in ("all", "prefill"):
        res["long_ctx"] = run_prefill_and_niah(args.base_url, args.model, args.tag, include_128k=True)
    elif args.suite == "quick":
        res["long_ctx"] = run_prefill_and_niah(args.base_url, args.model, args.tag, include_128k=False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
