# DeepSeek-V4.1-Flash-1214 EXL3-1.60bpw on 1× NVIDIA DGX Spark (Pure-Rust HyperFlare `v2`)

Production single-node **`v2`** deployment of [`tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`](https://huggingface.co/tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw) (MIT license, zero re-quantization of transformer weights) on **one 128 GB NVIDIA DGX Spark / ASUS Ascent GX10** (`GB10`, ARM64 `sm_121a`, CUDA 13.0, `119.63 GiB` unified memory) using 100% open-source **HyperFlare (`b12x` + pure-Rust `flare run`)**.

### What's New in `v2` (vs `v1` Baseline)

- **Full `NO_COMPILE=0` TorchInductor + PDL + `b12x` Autotuning + `#712` ConcurrentSharedExpert Overlap:**
  - `45` compiled PDL CUDA graphs (`8,760` kernels in `1,045` modules, `427/427` staged templates via PR `#1304` tight integrated headroom) + offline prototype-layer `b12x` autotuning (`autotune_effort=default`) + `#712` shared-expert overlap scheduling (`213` trials), exported cleanly with **`0 B` swap**.
- **NVFP4 Engram Tables (`103.00 GiB` vs `188.83 GiB` FP8 — `-85.83 GiB` / `-45.4%` Disk & SSD Bandwidth):**
  - Streamed directly from HuggingFace CDN into HyperFlare's canonical `~/.cache/flare/cores/blobs/<sha256>.safetensors` format via [`scripts/stream_engram_nvfp4.py`](scripts/stream_engram_nvfp4.py) (`0 GiB` raw FP8 Engram ever stored on disk).
  - Total self-contained native core shrinks from **`297 GiB` → `211 GiB`** (`107.84 GiB` resident GPU weights + `103.00 GiB` NVFP4 Engram), while fitting **`1.83×`** more hot Engram rows per MiB of RAM cache.
- **Parked Engram Disk Reader Threads (PR `#1351`):**
  - Eliminates per-batch SSD reader wake/join jitter in `helios/src/engram/reader.rs`, slashing `×2–×4` concurrent TTFT by **`40%–76%`** while boosting concurrent decode throughput up to **`+38.7%`**.

> **Real-time 1080p capture (`v2` live coding demo)** ([`assets/dsv41-hyperflare-exl3-v2-live.mp4`](assets/dsv41-hyperflare-exl3-v2-live.mp4) · [`assets/dsv41-hyperflare-exl3-v2-live.json`](assets/dsv41-hyperflare-exl3-v2-live.json)): **`73.8 tok/s`** mean / **`115.0 tok/s`** peak (`900` tokens in `12.48 s`, `296 ms` TTFT, `0 B` swap) streamed live from pure-Rust `flare run` on 1× GB10 (`TaskManager` refactor hits **`96.0 tok/s`** mean / **`106.9 tok/s`** peak vs `v1`'s `67.65 / 82.33`).
>
> ![Live 1080p Capture — 73.8 tok/s mean / 115.0 tok/s peak](assets/dsv41-hyperflare-exl3-v2-live.png)

---

## Measured Production Results: `v2` vs `v1` (`1× GB10`, `0 B` Swap)

Every number below comes directly from raw JSON receipts in [`results/v2/`](results/v2/) (and [`results/`](results/) for `v1`). All runs use `--mtp-draft-tokens 7`, NVFP4 Vision (`1344×1344`), disk-streamed Engram (`8` workers), and `MEMORY_LIMIT=113G`.

### Decode Throughput & Concurrent TTFT

| Workload | `v1` Best (`tok/s`) | `v2` (`512M`, 4 slots, `28.7 s` boot) | `v2` (`1G`, 2 slots, `1.85M` KV) | Gain (`v2` vs `v1`) | `v2` Receipt |
|---|---:|---:|---:|---:|---|
| **Prose ×1** (`256 tok, temp=1.0, <think> ON`) | `34.81` | **`39.25`** (`36.13` adaptive) | **`40.80`** (`384 ms` TTFT) | **`+17.2%`** (`+12.8%` @ 4-slot) | [`v2_1g_balanced_clean.json`](results/v2/v2_1g_balanced_clean.json) · [`v2_512m_balanced_noadaptive_decode.json`](results/v2/v2_512m_balanced_noadaptive_decode.json) |
| **Prose ×2** (`2×256 tok`, overlapping) | `45.97` (`699 ms` TTFT) | **`55.39`** (`371 ms` TTFT) | **`60.80`** (`388 ms` TTFT) | **`+32.3%`** (`-45%` TTFT) | [`v2_1g_balanced_clean.json`](results/v2/v2_1g_balanced_clean.json) · [`v2_512m_balanced_noadaptive_decode.json`](results/v2/v2_512m_balanced_noadaptive_decode.json) |
| **Prose ×3** (`3×256 tok`, overlapping) | `58.41` (`1,095 ms` TTFT) | **`67.13`** (`throughput`) · `64.85` (`314 ms` TTFT) | — *(2-slot mode)* | **`+14.9%`** (`-71%` TTFT) | [`v2_512m_throughput_decode.json`](results/v2/v2_512m_throughput_decode.json) · [`v2_512m_balanced_decode.json`](results/v2/v2_512m_balanced_decode.json) |
| **Prose ×4** (`4×256 tok`, overlapping) | `61.94` (`1,477 ms` TTFT) | **`80.40`** (`throughput`) · `76.35` (`357 ms` TTFT) | — *(2-slot mode)* | **`+29.8%`** (`-76%` TTFT) | [`v2_512m_throughput_decode.json`](results/v2/v2_512m_throughput_decode.json) · [`v2_512m_balanced_decode.json`](results/v2/v2_512m_balanced_decode.json) |
| **Coding ×1** (`512 tok, temp=0.0`) | `44.89` | **`51.19`** (`throughput`) · `49.69` (`balanced`) | **`52.31`** (`339 ms` TTFT) | **`+16.5%`** (`+14.0%` @ 4-slot) | [`v2_1g_balanced_clean.json`](results/v2/v2_1g_balanced_clean.json) · [`v2_512m_throughput_decode.json`](results/v2/v2_512m_throughput_decode.json) |
| **Coding ×1** (`512 tok, temp=1.0`) | `48.05` | `47.89` (`balanced`) | **`51.80`** (`90 ms` TTFT) | **`+7.8%`** | [`v2_1g_balanced_clean.json`](results/v2/v2_1g_balanced_clean.json) · [`v2_512m_balanced_decode.json`](results/v2/v2_512m_balanced_decode.json) |
| **Coding ×4** (`4×512 tok, temp=1.0`, overlapping) | `69.31` (`1,523 ms` TTFT) | **`96.12`** (`25.41/stream`, `915 ms` TTFT) | — *(2-slot mode)* | **`+38.7%`** (`-40%` TTFT) | [`v2_512m_balanced_decode.json`](results/v2/v2_512m_balanced_decode.json) |
| **Math Reasoning ×1** (`313*307+129-137`) | `51.84` | **`60.28`** (`323 ms` TTFT) | — | **`+16.3%`** | [`v2_512m_quality.json`](results/v2/v2_512m_quality.json) |
| **4-Image Vision VQA** (NVFP4 Vision) | `49.78` (`1.045 s` TTFT) | **`56.04`** (`0.874 s` TTFT) | — | **`+12.6%`** (`-16%` TTFT) | [`v2_512m_quality.json`](results/v2/v2_512m_quality.json) |

### Cold Uncached Prefill (`cached_tokens ≤ 1`, `512M` & `1G` NVFP4 Engram Cache)

| Tier | `v1` (`512M`, FP8 Engram) | `v2` (`512M`, NVFP4 Engram, 4 slots) | `v2` (`1G`, NVFP4 Engram, 2 slots) | `v2` Receipt |
|---|---:|---:|---:|---|
| **4K** | `1,485.3 tok/s` | **`1,548.4 tok/s`** (`3,932 tok`, `2.54 s`, `0` cached) | **`1,591.8 tok/s`** (`3,932 tok`, `2.47 s`, `0` cached) | [`v2_512m_balanced_prefill_niah.json`](results/v2/v2_512m_balanced_prefill_niah.json) · [`v2_1g_balanced_clean.json`](results/v2/v2_1g_balanced_clean.json) |
| **8K** | `1,628.5 tok/s` | **`1,645.3 tok/s`** (`7,885 tok`, `4.79 s`, `1` cached) | `1,621.4 tok/s` (`7,885 tok`, `4.86 s`, `0` cached) | [`v2_512m_balanced_prefill_niah.json`](results/v2/v2_512m_balanced_prefill_niah.json) · [`v2_1g_balanced_clean.json`](results/v2/v2_1g_balanced_clean.json) |
| **16K** | `1,724.3 tok/s` | **`1,747.8 tok/s`** (`15,732 tok`, `9.00 s`, `1` cached) | **`1,748.9 tok/s`** (`15,732 tok`, `9.00 s`, `1` cached) | [`v2_512m_balanced_prefill_niah.json`](results/v2/v2_512m_balanced_prefill_niah.json) · [`v2_1g_balanced_clean.json`](results/v2/v2_1g_balanced_clean.json) |
| **64K** | `1,720.5 tok/s` | **`1,761.0 tok/s`** (`62,930 tok`, `35.74 s`, `1` cached) | **`1,766.2 tok/s`** (`62,930 tok`, `35.63 s`, `1` cached) | [`v2_512m_balanced_prefill_niah.json`](results/v2/v2_512m_balanced_prefill_niah.json) · [`v2_1g_balanced_clean.json`](results/v2/v2_1g_balanced_clean.json) |
| **128K** | `1,706.2 tok/s` | **`1,753.0 tok/s`** (`125,882 tok`, `71.81 s`, `1` cached) | — | [`v2_512m_balanced_prefill_niah.json`](results/v2/v2_512m_balanced_prefill_niah.json) |

### Quality & Multimodal Verification Gate (10/10 PASS)

| Check | Result | `v2` Verified Output & Speed | Receipt |
|---|---|---|---|
| **Arithmetic / Reasoning** (`313*307+129-137`) | **PASS** | Exact `96083` step-by-step at **`60.28 tok/s`** (`+16.3%` vs `v1`) | [`v2_512m_quality.json`](results/v2/v2_512m_quality.json) |
| **Parallel Tool Calling** | **PASS** | `2/2` exact JSON tool calls (`get_weather` + `convert_currency`) | [`v2_512m_quality.json`](results/v2/v2_512m_quality.json) |
| **4-Image Vision VQA** (NVFP4 Vision) | **PASS** | `4/4` exact (`Red circle`, `Blue square`, `Green triangle`, `Yellow cross`) at **`56.04 tok/s`**, `0.874 s` TTFT | [`v2_512m_quality.json`](results/v2/v2_512m_quality.json) |
| **NIAH 32K** (`31,534` tok) | **PASS** | Exact `ALPHA-7392-COBALT`, prefill `1,757.6 tok/s`, decode **`56.28 tok/s`** (`+27.8%` vs `v1`) | [`v2_512m_balanced_prefill_niah.json`](results/v2/v2_512m_balanced_prefill_niah.json) |
| **NIAH 64K** (`62,980` tok) | **PASS** | Exact `ORION-4819-QUARTZ`, prefill `1,755.5 tok/s`, decode **`46.20 tok/s`** (`+10.0%` vs `v1`) | [`v2_512m_balanced_prefill_niah.json`](results/v2/v2_512m_balanced_prefill_niah.json) |
| **NIAH 128K** (`125,932` tok) | **PASS** | Exact `ZENITH-9054-AMBER`, prefill `1,751.9 tok/s`, decode **`42.60 tok/s`** | [`v2_512m_balanced_prefill_niah.json`](results/v2/v2_512m_balanced_prefill_niah.json) |

---

## Original Engineering & Patches (`v2`)

All changes are clean, minimal unified patches on top of open-source Dec 29 upstream repositories:

1. **[`patches/flashinfer-b12x-exl3-halfbit-asym.patch`](patches/flashinfer-b12x-exl3-halfbit-asym.patch)** (base `local-inference-lab/flashinfer` `4d384dd9`, 15 files, `+255/-62`):
   - Adds native half-bit (`1.0 / 1.5 / 2.0 / 2.5`) and asymmetric `(fc1_bits, fc2_bits)` EXL3 `mul1` support to `b12x` `trellis_t256` MoE kernels and `_tuning.py` cache keys (matching `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`'s mixed `K(2,2)`, `K(1.5,2.5)`, `K(1.5,2)`, and `K(1,2)` layer schedule; verified `cos = 0.999998–0.999999` on GB10).
   - Adds zero-copy `preassembled_w13` / `preassembled_w2` bypass of `assemble_uniform_slots`.
2. **[`patches/hyperflare-recipes-dsv41-160bpw-spark.patch`](patches/hyperflare-recipes-dsv41-160bpw-spark.patch)** (base `local-inference-lab/hyperflare-recipes` `61b47bd`, 11 files, `+943/-258`):
   - Zero-bounce EXL3 loader directly into `64 MiB`-chunked VMM `persistent_empty` regions, compact `107.84 GiB` resident footprint (per-row FP8 `embed`, NVFP4 vision/aligner, shared NVFP4 `lm_head`/`draft_head`, NVFP4 `.wq_a`/`.wkv`, shared `_TMPL_BUFFERS`).
   - Pre-quantized NVFP4 Engram manifest ingestion (`HYPERFLARE_DS41_ENGRAM_NVFP4_MANIFEST`) so zero raw FP8 Engram bytes are needed during export.
   - Tight integrated headroom (`256 MiB` threshold inside `_tuning_headroom_scope` + `#712` `_tune_shared_expert_schedules`) unlocking PR `#1304` in-process parent-context `NO_COMPILE=0` + PDL compilation on a single 128 GB Spark with `0 B` swap.
   - Distinct `experts_sig` fields in `staged.py` (`workspace_nbytes`, `scale_layouts`, `accepts_prequant_mxfp8`, `accepts_prequant_a4`) so mixed EXL3 bit-pair layers never collide in staged TorchInductor guard caches, plus `supports_split_wo_ab` compatibility in `attention.py`.
3. **[`patches/hyperflare-inference-engram-parked-reader.patch`](patches/hyperflare-inference-engram-parked-reader.patch)** (base `local-inference-lab/hyperflare-inference` `c07d799`, 2 files, `+537/-36`):
   - Ports PR `#1351` parked Engram disk reader worker threads (`helios/src/engram/reader.rs`) and optional `FLARE_PREFILL_PRIORITY` scheduler knob (`helios/src/scheduler/utility.rs`, default `1.0`).

---

## Reproducible Quick Start (`0 B` Swap, `< 220 GiB` Peak Disk)

### 1. Apply the Three Patches & Build `flare`

Apply each patch in [`patches/`](patches/) to its matching upstream base (`flashinfer` `4d384dd9`, `hyperflare-recipes` `61b47bd`, `hyperflare-inference` `c07d799`), install `flashinfer` + `hyperflare-recipes` editable into your venv, and build pure-Rust `flare` (`cargo build --release -p flare-cli`).

### 2. Stream NVFP4 Engram Directly from HF CDN (`103.0 GiB` Disk, `0 GiB` Raw FP8)

```bash
python3 scripts/stream_engram_nvfp4.py --workers 6
```

This streams both `engram-00001/00002` shards via HTTP Range directly through upstream `quantize_fp8_engram_chunk_to_nvfp4` into `~/.cache/flare/cores/blobs/<sha256>.safetensors` (`103.00 GiB` total) and writes `~/.cache/flare/engram_nvfp4_manifest.json` plus sparse local metadata headers.

### 3. Download Transformer Shards Only (`110 GiB`, Excluding `189 GiB` Raw FP8 Engram)

```bash
export HF_XET_HIGH_PERFORMANCE=1
hf download tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw \
  --exclude "engram-*" \
  --local-dir "$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw"
```

### 4. Offline Prototype `b12x` + `#712` Autotune Warmup (~90 GiB Free RAM, `0 B` Swap)

Deduplicates identical-topology layers (~10 prototype layers, ~25 GiB resident) so `b12x` autotunes every MoE bit-pair (`K(2,2)`, `K(1.5,2.5)`, `K(1.5,2)`, `K(1,2)`), MLA, DSA indexer, and shared-expert overlap schedule into `~/.cache/flare/kernels/b12x/preparation`:

```bash
systemd-run --user --wait --pipe --collect -p LimitMEMLOCK=infinity \
  python3 scripts/warmup_dsv41_b12x.py
```

### 5. Export `v2` Native HyperFlare Core (`NO_COMPILE=0` + PDL + `b12x`, `0 B` Swap)

```bash
# Optional: set HYPERFLARE_RELEASE_SHARDS_BEFORE_EXPORT=1 on tight 1 TB SSDs to
# reclaim the 110 GiB source shards only after GPU capture completes in RAM.
bash export_core.sh
```

Produces a self-contained **`211 GiB`** native core (`107.84 GiB` GPU weights + `103.00 GiB` zero-copy NVFP4 Engram blobs, `45` compiled PDL CUDA graphs).

### 6. Launch Pure-Rust `flare run` Server (`28.7 s` Boot)

```bash
bash serve_flare.sh
```

Default `v2` production settings in [`serve_flare.sh`](serve_flare.sh):
- `--memory-limit 113G` → **`1.18M–1.27M` KV tokens**, **`4` parallel slots**, **`28.7 s` cold boot**, **`0 B` swap**
- `--embedding-table-storage disk --embedding-table-workers 8 --embedding-table-cache-size 512M`
- `--scheduler-policy balanced --mtp-draft-tokens 7`

### 7. Verify Endpoint & Run Benchmark Suite

```bash
python3 scripts/bench_v2.py --suite all --tag verify --out /tmp/v2_verify.json
```

---

## Memory & Concurrency Tuning Guardrails (`119.63 GiB` Unified RAM)

- **Best 4-slot balanced default (`96.12 tok/s` coding ×4, `76.35 tok/s` prose ×4, `314–357 ms` TTFT, `1.18M` KV):** keep defaults (`EMBEDDING_TABLE_CACHE_SIZE=512M SCHEDULER_POLICY=balanced MEMORY_LIMIT=113G`).
- **Peak 4-slot prose aggregate (`80.40 tok/s` prose ×4, `51.19 tok/s` coding ×1 greedy):** `SCHEDULER_POLICY=throughput EMBEDDING_TABLE_CACHE_SIZE=512M`.
- **Peak single-user / 2-user speed + huge KV (`40.80 tok/s` prose ×1, `60.80 tok/s` prose ×2, `52.31 tok/s` coding ×1, `1.85M` KV tokens, `437` prefix slots):**
  `EMBEDDING_TABLE_CACHE_SIZE=1G CONCURRENCY=2 MEMORY_LIMIT=113G bash serve_flare.sh`
  *(Passes `--max-concurrency 2`, avoiding `flare run`'s automatic 4→2 KV fallback reload so cold boot stays ~28 s instead of ~58 s.)*
- **More OS headroom (`~2.4 GiB` free):** `MEMORY_LIMIT=112G EMBEDDING_TABLE_CACHE_SIZE=256M`.
- **Note on `FLARE_PREFILL_PRIORITY`:** Leave unset (default `1.0`) for multi-stream serving; higher values starve concurrent request admission.
