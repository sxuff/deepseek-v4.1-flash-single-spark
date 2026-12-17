# DeepSeek-V4.1-Flash-1214 EXL3-1.60bpw on 1× NVIDIA DGX Spark (Pure-Rust HyperFlare)

Production single-node deployment of [`tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`](https://huggingface.co/tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw) (MIT license, zero re-quantization) on **one 128 GB NVIDIA DGX Spark** (`GB10`, ARM64 `sm_121a`, CUDA 13.0, `119.63 GiB` unified memory) using 100% open-source **HyperFlare (`b12x` + pure-Rust `flare run`)**.

- **Resident GPU weights:** `107.84 GiB` (EXL3 `mul1` routed experts loaded zero-copy + NVFP4 dense/head/vision + per-row FP8 embedding + calibrated 3-layer DSpark MTP)
- **Intact FP8 Engram tables (`188.83 GiB`):** streamed directly from local NVMe SSD (`0 B` RAM preload) with a `512 MiB` hot row cache + 8 disk I/O workers
- **Context & Concurrency:** `1,048,576` max sequence length (**`1,325,184` physical KV tokens** + `313` shared prefix snapshot slots), **`4` parallel slots**, **Vision** (`text+image->text`, up to `1344×1344`), **3-layer DSpark MTP**
- **Startup & Memory Hygiene:** **`27.7 s`** cold boot, **`1.4–1.5 GiB` `MemAvailable`**, **`0 B` swap** (with `hermes`, `sparkDash`, and desktop services running)

> **Real-time 1080p 60fps capture** ([`assets/dsv41-hyperflare-exl3-live.mp4`](assets/dsv41-hyperflare-exl3-live.mp4) · [`assets/dsv41-hyperflare-exl3-live.json`](assets/dsv41-hyperflare-exl3-live.json)): **`67.65 tok/s`** avg / **`82.33 tok/s`** peak (`622` tokens in `9.18 s`, `738 ms` TTFT, DSpark MTP-3) streamed live from pure-Rust `flare run` on 1× GB10.
>
> ![Live 1080p60 Capture — 67.6 tok/s avg / 82.3 tok/s peak](assets/dsv41-hyperflare-exl3-live.png)

---

## Measured Production Results (`1× GB10`, `0 B` Swap)

All numbers below come directly from JSON receipts in [`results/`](results/).

### Decode Throughput (`--mtp-draft-tokens 7`, 4 slots, Vision + Engram active)

| Workload | Config | Aggregate `tok/s` | Per-Stream `tok/s` | Receipt |
|---|---|---:|---:|---|
| **Prose ×1** (`256 tok, temp=1.0, top_k=20, <think> ON`) | `512M` cache, `balanced`, `--no-mtp-adaptive-verification` | **`34.81`** | **`34.68`** | [`ab_cache512M_balanced_noadaptive.json`](results/ab_cache512M_balanced_noadaptive.json) |
| **Prose ×1** (`256 tok, temp=1.0, top_k=20, <think> ON`) | `1G` cache, `balanced`, adaptive MTP | **`33.10`** | **`32.97`** | [`ab_cache1G_balanced_adaptive.json`](results/ab_cache1G_balanced_adaptive.json) |
| **Prose ×2** (`2×256 tok`, overlapping) | `512M` cache, `balanced` | **`45.97`** | **`24.20`** | [`ab_cache512M_balanced_noadaptive.json`](results/ab_cache512M_balanced_noadaptive.json) |
| **Prose ×3** (`3×256 tok`, overlapping) | `512M` cache, `balanced` | **`58.41`** | **`20.06`** | [`ab_cache512M_balanced_noadaptive.json`](results/ab_cache512M_balanced_noadaptive.json) |
| **Prose ×4** (`4×256 tok`, overlapping) | `1G` cache, `balanced`, adaptive MTP | **`61.94`** | **`16.01`** | [`ab_cache1G_balanced_adaptive.json`](results/ab_cache1G_balanced_adaptive.json) |
| **Coding ×1** (`512 tok, temp=1.0`) | `512M` cache, `throughput`, adaptive MTP | **`48.05`** | **`47.96`** | [`tuned_512m_throughput.json`](results/tuned_512m_throughput.json) |
| **Coding ×1** (`512 tok, temp=0.0`) | baseline `balanced`, adaptive MTP | **`44.89`** | **`44.80`** | [`gate_quality_and_decode.json`](results/gate_quality_and_decode.json) |
| **Coding ×4** (`4×512 tok, temp=1.0`, overlapping) | `512M` cache, `balanced`, `--no-mtp-adaptive-verification` | **`69.31`** | **`18.13`** | [`ab_cache512M_balanced_noadaptive.json`](results/ab_cache512M_balanced_noadaptive.json) |
| **Math Reasoning ×1** (`367 tok, temp=0.0`) | baseline `balanced`, adaptive MTP | **`51.84`** | **`51.84`** | [`gate_quality_and_decode.json`](results/gate_quality_and_decode.json) |

### Cold Uncached Prefill (`512M` Engram row cache, `8` disk workers, `balanced`, `1.33M` KV pool)

| Tier | Prompt Tokens | `cached_tokens` | TTFT | Prefill `tok/s` | Receipt |
|---|---:|---:|---:|---:|---|
| **4K** | `5,285` | `0` | `3.56 s` | **`1,485.3`** | [`final_tuned_prefill_4k_to_128k.json`](results/final_tuned_prefill_4k_to_128k.json) |
| **8K** | `10,488` | `0` | `6.44 s` | **`1,628.5`** | [`final_tuned_prefill_4k_to_128k.json`](results/final_tuned_prefill_4k_to_128k.json) |
| **16K** | `20,807` | `1` | `12.07 s` | **`1,724.3`** | [`final_tuned_prefill_4k_to_128k.json`](results/final_tuned_prefill_4k_to_128k.json) |
| **64K** | `82,905` | `1` | `48.19 s` | **`1,720.5`** | [`final_tuned_prefill_4k_to_128k.json`](results/final_tuned_prefill_4k_to_128k.json) |
| **128K** | `165,802` | `1` | `97.18 s` | **`1,706.2`** | [`final_tuned_prefill_4k_to_128k.json`](results/final_tuned_prefill_4k_to_128k.json) |

*(Up to `1,804.2 tok/s` at 16K with `EMBEDDING_TABLE_CACHE_SIZE=1G`.)*

### Quality & Multimodal Verification Gate

| Check | Result | Details | Receipt |
|---|---|---|---|
| **Arithmetic / Reasoning** (`313*307+129-137`) | **PASS** | Exact `96083` step-by-step at `51.84 tok/s` | [`gate_quality_and_decode.json`](results/gate_quality_and_decode.json) |
| **Parallel Tool Calling** | **PASS** | `2/2` exact JSON tool calls (`get_weather` + `convert_currency`) | [`gate_quality_and_decode.json`](results/gate_quality_and_decode.json) |
| **4-Image Vision VQA** (NVFP4 Vision) | **PASS** | `4/4` exact (`Red circle`, `Blue square`, `Green triangle`, `Yellow cross`) at `49.78 tok/s` | [`gate_quality_and_decode.json`](results/gate_quality_and_decode.json) |
| **NIAH 32K** (`43,885` tok) | **PASS** | Exact `ALPHA-7392-COBALT`, decode `44.0 tok/s` | [`gate_prefill_and_niah.json`](results/gate_prefill_and_niah.json) |
| **NIAH 64K** (`87,922` tok) | **PASS** | Exact `ORION-4819-QUARTZ`, decode `42.0 tok/s` | [`gate_prefill_and_niah.json`](results/gate_prefill_and_niah.json) |
| **NIAH 128K** (`176,043` tok) | **PASS** | Exact `ZENITH-9054-AMBER`, decode `44.1 tok/s` | [`gate_prefill_and_niah.json`](results/gate_prefill_and_niah.json) |

---

## Original Engineering & Patches

All changes are 100% original patches on top of open-source `local-inference-lab/flashinfer` (`b12x`) and `local-inference-lab/hyperflare-recipes`:

1. **[`patches/flashinfer-b12x-exl3-halfbit-asym.patch`](patches/flashinfer-b12x-exl3-halfbit-asym.patch)** (20 files):
   - Adds native half-bit (`1.0 / 1.5 / 2.0 / 2.5`) and asymmetric `(fc1_bits, fc2_bits)` EXL3 `mul1` support to `b12x` `trellis_t256` MoE kernels (matching `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`'s mixed `K2`, `K1.5/2.5`, `K1.5/2`, and `K1/2` layer schedule).
   - Adds zero-copy `preassembled_w13` / `preassembled_w2` bypass of `assemble_uniform_slots` (verified bit-exact `torch.equal`, `cos=0.999996` vs ExLlamaV3).
2. **[`patches/hyperflare-recipes-dsv41-160bpw-spark.patch`](patches/hyperflare-recipes-dsv41-160bpw-spark.patch)** (9 files):
   - Zero-bounce EXL3 loader directly into `64 MiB`-chunked VMM `persistent_empty` regions (avoids Linux NVRM order-9 IOVA kmalloc failure under low UMA headroom).
   - Compact `107.84 GiB` resident footprint on 1× GB10 via per-row FP8 E4M3 `embed` (`-0.62 GiB`, `cos=0.999646`), NVFP4 vision/aligner (`-0.65 GiB`), chunked NVFP4 `lm_head` shared with `draft_head` (`-0.35 GiB`), and NVFP4 `.wq_a`/`.wkv` (`-0.20 GiB`).
   - Shared `_TMPL_BUFFERS` in `PreparedNVFP4GroupedOutputProjection` (`-2.67 GiB` catalog leak fix), per-stage `transient()` recycling (`torch_res = 0.000 GiB` between layer groups), `prep_pool` retirement prior to capture, and `max_split_size_mb:48` to prevent `prefill256` `62.8 MiB` MoE workspace fragmentation.

---

## Quick Start

### 1. Download Checkpoint (~300 GiB NVMe)

```bash
export HF_XET_HIGH_PERFORMANCE=1
hf download tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw \
  --local-dir "$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw"
```

### 2. Apply Patches & Export Native HyperFlare Core (One-Time)

Apply both patches in `patches/` to `flashinfer` (`b12x`) and `hyperflare-recipes`, then run:

```bash
bash export_core.sh
```

> **Note on disk headroom for Engram assembly:** `export_core.sh` writes `108 GiB` of GPU weight blobs + `188.8 GiB` of Engram blobs into `~/.cache/flare/cores/blobs/`. Ensure either `>= 380 GiB` free during first-time export, or pre-populate the two `91.5 GiB` Engram weight blobs sequentially into `~/.cache/flare/cores/blobs/<sha256>.safetensors` (requiring only `~200 GiB` free).

### 3. Launch Pure-Rust `flare run` Server (`27.7 s` Boot)

```bash
bash serve_flare.sh
```

Default production settings in [`serve_flare.sh`](serve_flare.sh):
- `--memory-limit 113G` → `1.33M` KV tokens + `313` prefix slots + `1.4 GiB` `MemAvailable` + `0 B` swap
- `--embedding-table-storage disk --embedding-table-workers 8 --embedding-table-cache-size 512M`
- `--scheduler-policy balanced --mtp-draft-tokens 7`

### 4. Verify OpenAI-Compatible Endpoint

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

## Memory & Tuning Guardrails (`~119.6 GiB` Unified RAM)

- **Want even more OS headroom?** Set `MEMORY_LIMIT=112G EMBEDDING_TABLE_CACHE_SIZE=256M` (`~700K` KV tokens, `~2.4 GiB` free).
- **Want `2.15M` KV tokens?** Set `EMBEDDING_TABLE_CACHE_SIZE=0 MEMORY_LIMIT=113G` (`2,155,392` KV tokens, `510` prefix slots; cold prefill trades down to `~1,100 tok/s`).
- **Want peak `1,804 tok/s` prefill?** Set `EMBEDDING_TABLE_CACHE_SIZE=1G MEMORY_LIMIT=113G` (`801K` KV tokens, `4` slots, `0 B` swap).
- **Want peak `×4` aggregate coding throughput (`69.3 tok/s`)?** Add `EXTRA_FLARE_ARGS="--no-mtp-adaptive-verification"`.
