# DeepSeek-V4.1-Flash-1214 on One NVIDIA DGX Spark (GB10)

Production single-node deployment recipes for [`tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`](https://huggingface.co/tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw) (MIT license, zero re-quantization) on **one 128 GB NVIDIA DGX Spark / ASUS Ascent GX10** (`GB10`, ARM64 `sm_121a`, CUDA 13.0, `~119.6 GiB` unified memory) with intact `188.8 GiB` FP8 Engram tables streamed from local NVMe SSD (`0 B` RAM preload).

> **Flagship — Pure-Rust HyperFlare EXL3 ([`hyperflare-exl3/`](hyperflare-exl3/README.md)):**
> Real-time 1080p 60fps capture ([`dsv41-hyperflare-exl3-live.mp4`](hyperflare-exl3/assets/dsv41-hyperflare-exl3-live.mp4) · [`dsv41-hyperflare-exl3-live.json`](hyperflare-exl3/assets/dsv41-hyperflare-exl3-live.json)): **`67.65 tok/s`** avg / **`82.33 tok/s`** peak (`622` tokens in `9.18 s`, `738 ms` TTFT, 3-layer DSpark MTP, Vision + NVMe Engram active, `0 B` swap).
>
> ![DeepSeek-V4.1-Flash HyperFlare EXL3 Live Capture — 67.6 tok/s avg / 82.3 tok/s peak](hyperflare-exl3/assets/dsv41-hyperflare-exl3-live.png)

---

## Recipe Comparison (`1× GB10`, `0 B` Swap)

| Track | Decode (×1) | Concurrent Decode | Cold Prefill (`cached ≤ 1`) | KV Pool & Max Context | Features | Boot |
|---|---|---|---|---|---|---|
| **[Pure-Rust HyperFlare EXL3](hyperflare-exl3/README.md)** *(recommended)* | **`34.81 tok/s`** prose (`temp=1, top_k=20, <think> ON`) · **`48.05 tok/s`** coding · **`51.84 tok/s`** math · **`67.65 / 82.33 tok/s`** live refactor | **`45.97 tok/s`** (`×2`) · **`58.41 tok/s`** (`×3`) · **`61.94 tok/s`** prose / **`69.31 tok/s`** coding (`×4`) | **`1,485–1,724 tok/s`** flat across `4K–128K` (`1,804 tok/s` w/ `1G` Engram cache) | **`1.33M` KV tokens** (`2.15M` w/ `0M` cache) · **`1M` max context** (`313` prefix slots) | Vision (`1344×1344`, 4-img verified) + **3-layer DSpark MTP** + `188.8 GiB` NVMe Engram + 4 slots | **`27.7 s`** |
| **ExLlamaV3 + TabbyAPI** ([`configs/`](configs/), [`scripts/`](scripts/), [`patches/`](patches/)) | `12.2–22 tok/s` | 1 slot | `74–450 tok/s` | `256K` Q8 KV | Stock `ExLlamaV3 >= 1.7.4` + TabbyAPI, Vision + MTP + NVMe Engram | `~46 s` |

---

## Quick Start (Flagship Pure-Rust HyperFlare EXL3)

See [`hyperflare-exl3/README.md`](hyperflare-exl3/README.md) for full details, patches, tuning knobs, and raw JSON receipts.

```bash
# 1. Download checkpoint (~300 GiB NVMe)
export HF_XET_HIGH_PERFORMANCE=1
hf download tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw \
  --local-dir "$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw"

# 2. Apply our two original open-source patches to flashinfer (b12x) & hyperflare-recipes:
#    - hyperflare-exl3/patches/flashinfer-b12x-exl3-halfbit-asym.patch
#    - hyperflare-exl3/patches/hyperflare-recipes-dsv41-160bpw-spark.patch

# 3. One-time export to native HyperFlare core (~107.84 GiB resident, 0 B swap)
bash hyperflare-exl3/export_core.sh

# 4. Serve OpenAI-compatible API via pure-Rust `flare run` (27.7s boot, 1.33M KV pool)
bash hyperflare-exl3/serve_flare.sh
```

### Verify Live Endpoint

```bash
curl -s http://localhost:5000/v1/models | jq '.data[0] | {id, max_model_len}'

curl -s http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw",
    "messages": [{"role": "user", "content": "Compute 313 * 307 + 129 - 137 step by step."}],
    "temperature": 1.0,
    "top_p": 0.95,
    "max_tokens": 512
  }'
```

---

## Verification Gate Summary (HyperFlare Pure-Rust)

- **Math Reasoning (`313*307+129-137`):** **PASS** (`96083` exact at `51.84 tok/s`)
- **Parallel Tool Calling:** **PASS** (`2/2` exact JSON tool calls: `get_weather` + `convert_currency`)
- **4-Image Vision VQA (NVFP4 Vision):** **PASS** (`4/4` exact: `Red circle`, `Blue square`, `Green triangle`, `Yellow cross` at `49.78 tok/s`)
- **Long-Context NIAH (`32K / 64K / 128K`):** **PASS 3/3** (`ALPHA-7392-COBALT` at 43.9K, `ORION-4819-QUARTZ` at 87.9K, `ZENITH-9054-AMBER` at 176.0K — decode stays at `42.0–44.1 tok/s` at 176K context)

---

## Repository Layout

```text
hyperflare-exl3/
  README.md                                         # Full HyperFlare guide, benchmarks & tuning
  export_core.sh                                    # Hardened single-Spark core exporter (0 B swap)
  serve_flare.sh                                    # Pure-Rust `flare run` launcher (27.7s boot)
  assets/
    dsv41-hyperflare-exl3-live.mp4                  # Real-time 1080p60 capture (67.6 avg / 82.3 peak)
    dsv41-hyperflare-exl3-live.png                  # Final frame screenshot
    dsv41-hyperflare-exl3-live.json                 # Exact capture telemetry receipt
  patches/
    flashinfer-b12x-exl3-halfbit-asym.patch         # b12x half-bit (1.0/1.5/2.0/2.5) + asym MUL1 + zero-copy
    hyperflare-recipes-dsv41-160bpw-spark.patch     # 107.84 GiB single-Spark recipe + zero-bounce loader
  results/                                          # Raw JSON benchmark & quality receipts
  video/                                            # Live telemetry HTML + Playwright/ffmpeg 60fps recorder
configs/                                            # Secondary Track: ExLlamaV3 + TabbyAPI configs
scripts/                                            # Secondary Track: ExLlamaV3 + TabbyAPI scripts
patches/                                            # Secondary Track: ExLlamaV3 GB10 patch
```

## License

MIT License — see [`LICENSE`](LICENSE). Checkpoint [`tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`](https://huggingface.co/tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw) is MIT-licensed.
