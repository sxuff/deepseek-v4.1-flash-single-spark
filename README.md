# DeepSeek-V4.1-Flash-1214 on One NVIDIA DGX Spark (GB10)

Production single-node deployment recipes for [`tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`](https://huggingface.co/tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw) (MIT license, zero re-quantization of transformer weights) on **one 128 GB NVIDIA DGX Spark / ASUS Ascent GX10** (`GB10`, ARM64 `sm_121a`, CUDA 13.0, `119.63 GiB` unified memory) with NVFP4 Engram tables (`103.0 GiB`, `-45.4%` vs `188.8 GiB` FP8) streamed from local NVMe SSD (`0 B` RAM preload).

> **Flagship — Pure-Rust HyperFlare EXL3 `v2` ([`hyperflare-exl3/`](hyperflare-exl3/README.md)):**
> Full `NO_COMPILE=0` TorchInductor + PDL (`45` compiled graphs), `b12x` autotuned kernels, `#712` shared-expert overlap, NVFP4 Engram (`211 GiB` total core vs `297 GiB` in `v1`), and PR `#1351` parked Engram disk reader threads:
> - **Up to `40.80 tok/s` prose ×1 / `52.31 tok/s` coding ×1 / `60.28 tok/s` math ×1 / `56.04 tok/s` 4-image Vision VQA**
> - **Up to `80.40 tok/s` prose ×4 (`+29.8%` vs `v1`) and `96.12 tok/s` coding ×4 (`+38.7%` vs `v1`), with `40%–76%` lower concurrent TTFT**
> - **`1,548–1,761 tok/s` flat cold uncached prefill across `4K–128K`** (`1,753 tok/s` at 128K), **`1.18M–1.85M` KV tokens**, **10/10 quality gates PASS**, **`0 B` swap**
>
> Real-time 1080p capture (`v2` live coding demo: [`dsv41-hyperflare-exl3-v2-live.mp4`](hyperflare-exl3/assets/dsv41-hyperflare-exl3-v2-live.mp4) · [`dsv41-hyperflare-exl3-v2-live.json`](hyperflare-exl3/assets/dsv41-hyperflare-exl3-v2-live.json)): **`73.8 tok/s`** mean / **`115.0 tok/s`** peak (`900` tokens in `12.48 s`, `296 ms` TTFT, `0 B` swap; `TaskManager` refactor hits **`96.0 tok/s`** mean / **`106.9 tok/s`** peak vs `v1`'s `67.65 / 82.33`).
>
> ![DeepSeek-V4.1-Flash HyperFlare EXL3 v2 Live Capture — 73.8 tok/s mean / 115.0 tok/s peak](hyperflare-exl3/assets/dsv41-hyperflare-exl3-v2-live.png)

---

## Recipe Comparison (`1× GB10`, `0 B` Swap)

| Track | Decode (×1) | Concurrent Decode | Cold Prefill (`cached ≤ 1`) | Core Disk & KV Pool | Features | Boot |
|---|---|---|---|---|---|---|
| **[Pure-Rust HyperFlare EXL3 `v2`](hyperflare-exl3/README.md)** *(recommended)* | **`39.25–40.80 tok/s`** prose (`temp=1, <think> ON`) · **`51.19–52.31 tok/s`** coding · **`60.28 tok/s`** math · **`56.04 tok/s`** 4-img Vision | **`60.80 tok/s`** (`×2`, 2-slot) · **`67.13 tok/s`** (`×3`) · **`80.40 tok/s`** prose / **`96.12 tok/s`** coding (`×4`, 4-slot) | **`1,548–1,761 tok/s`** flat across `4K–128K` (`1,753 tok/s` @ 128K; `1,592–1,766 tok/s` w/ `1G` cache) | **`211 GiB`** total (`107.84 GiB` GPU + `103.00 GiB` NVFP4 Engram) · **`1.18M–1.85M` KV** · `1M` max ctx | Vision (`1344×1344`) + **3-layer DSpark MTP** + `NO_COMPILE=0` PDL + `b12x` autotune + `#712` overlap + PR `#1351` parked SSD reader | **`28.7 s`** |
| **Pure-Rust HyperFlare EXL3 `v1`** *(archived receipts in `hyperflare-exl3/results/`)* | `34.81 tok/s` prose · `48.05 tok/s` coding · `51.84 tok/s` math | `45.97` (`×2`) · `58.41` (`×3`) · `61.94` prose / `69.31` coding (`×4`) | `1,485–1,724 tok/s` (`1,706` @ 128K) | `297 GiB` total (`188.83 GiB` FP8 Engram) · `1.33M` KV | `--no-compile --autotune-effort off`, FP8 Engram | `27.7 s` |
| **ExLlamaV3 + TabbyAPI** ([`configs/`](configs/), [`scripts/`](scripts/), [`patches/`](patches/)) | `12.2–22 tok/s` | 1 slot | `74–450 tok/s` | `~300 GiB` · `256K` Q8 KV | Stock `ExLlamaV3 >= 1.7.4` + TabbyAPI, Vision + MTP + NVMe Engram | `~46 s` |

---

## Quick Start (Flagship Pure-Rust HyperFlare EXL3 `v2`)

See [`hyperflare-exl3/README.md`](hyperflare-exl3/README.md) for full details, `v2` vs `v1` breakdown, tuning guardrails, and raw JSON receipts.

```bash
# 1. Apply the 3 open-source patches in hyperflare-exl3/patches/ to Dec 29 upstream:
#    - flashinfer-b12x-exl3-halfbit-asym.patch           (flashinfer 4d384dd9)
#    - hyperflare-recipes-dsv41-160bpw-spark.patch       (hyperflare-recipes 61b47bd)
#    - hyperflare-inference-engram-parked-reader.patch   (hyperflare-inference c07d799)

# 2. Stream NVFP4 Engram directly from HF CDN into Flare blobs (103.0 GiB, 0 GiB raw FP8 on disk)
python3 hyperflare-exl3/scripts/stream_engram_nvfp4.py --workers 6

# 3. Download transformer shards only (110 GiB, skipping 189 GiB raw FP8 Engram)
export HF_XET_HIGH_PERFORMANCE=1
hf download tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw \
  --exclude "engram-*" \
  --local-dir "$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw"

# 4. Offline prototype b12x + #712 shared-expert autotune warmup (~90 GiB free RAM, 0 B swap)
systemd-run --user --wait --pipe --collect -p LimitMEMLOCK=infinity \
  python3 hyperflare-exl3/scripts/warmup_dsv41_b12x.py

# 5. One-time NO_COMPILE=0 + PDL native core export (211 GiB total core, 0 B swap)
bash hyperflare-exl3/export_core.sh

# 6. Serve OpenAI-compatible API via pure-Rust `flare run` (28.7 s boot, 1.18M–1.85M KV pool)
bash hyperflare-exl3/serve_flare.sh
```

### Verify Live Endpoint

```bash
curl -s http://localhost:5000/v1/models | jq '.data[0] | {id, max_model_len}'

python3 hyperflare-exl3/scripts/bench_v2.py --suite all --tag verify --out /tmp/v2_verify.json
```

---

## Verification Gate Summary (HyperFlare `v2` — 10/10 PASS)

- **Math Reasoning (`313*307+129-137`):** **PASS** (`96083` exact at **`60.28 tok/s`**)
- **Parallel Tool Calling:** **PASS** (`2/2` exact JSON tool calls: `get_weather` + `convert_currency`)
- **4-Image Vision VQA (NVFP4 Vision):** **PASS** (`4/4` exact: `Red circle`, `Blue square`, `Green triangle`, `Yellow cross` at **`56.04 tok/s`**, `0.874 s` TTFT)
- **Long-Context NIAH (`32K / 64K / 128K`):** **PASS 3/3** (`ALPHA-7392-COBALT` at **`56.28 tok/s`** decode, `ORION-4819-QUARTZ` at **`46.20 tok/s`**, `ZENITH-9054-AMBER` at **`42.60 tok/s`**; cold prefill stays flat at `1,752–1,758 tok/s`)

---

## Repository Layout

```text
hyperflare-exl3/
  README.md                                               # Full v2 HyperFlare guide, v2 vs v1 tables & tuning
  export_core.sh                                          # Hardened single-Spark v2 core exporter (0 B swap)
  serve_flare.sh                                          # Pure-Rust `flare run` v2 launcher (28.7 s boot)
  scripts/
    stream_engram_nvfp4.py                                # Direct HF CDN -> NVFP4 Engram blob streamer (103 GiB)
    warmup_dsv41_b12x.py                                  # Offline prototype b12x + #712 autotune cache warmer
    export_v2.py                                          # NO_COMPILE=0 + PDL export runner w/ disk-reclaim hook
    bench_v2.py                                           # 10/10 quality gate + decode + 4K-128K prefill/NIAH suite
  assets/
    dsv41-hyperflare-exl3-live.mp4                        # Real-time 1080p60 capture (67.6 avg / 82.3 peak)
    dsv41-hyperflare-exl3-live.png                        # Final frame screenshot
    dsv41-hyperflare-exl3-live.json                       # Exact capture telemetry receipt
  patches/
    flashinfer-b12x-exl3-halfbit-asym.patch               # b12x half-bit (1.0/1.5/2.0/2.5) + asym MUL1 + tuning
    hyperflare-recipes-dsv41-160bpw-spark.patch           # 107.84 GiB recipe + NVFP4 Engram + #1304 tight headroom
    hyperflare-inference-engram-parked-reader.patch       # PR #1351 parked Engram disk reader + scheduler knob
  results/                                                # Raw JSON benchmark & quality receipts (v1 + results/v2/)
  video/                                                  # Live telemetry HTML + Playwright/ffmpeg 60fps recorder
configs/                                                  # Secondary Track: ExLlamaV3 + TabbyAPI configs
scripts/                                                  # Secondary Track: ExLlamaV3 + TabbyAPI scripts
patches/                                                  # Secondary Track: ExLlamaV3 GB10 patch
```

## License

MIT License — see [`LICENSE`](LICENSE). Checkpoint [`tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`](https://huggingface.co/tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw) is MIT-licensed.
