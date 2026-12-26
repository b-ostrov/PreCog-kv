# PreCogKV benchmarks

## Runtime v1.5.0

Unified **`NativeMapperV3-6L`** (`316.7 MB` BF16, [B-ostrov/PreCogKV-Qwen3.8-Next-Flash-Decider-Flash-1.2](https://huggingface.co/B-ostrov/PreCogKV-Qwen3.8-Next-Flash-Decider-Flash-1.2)) evaluated live across both **`llama.cpp`** (`Q8_0` Hadamard KV) and **TensorFold v1.4.10** (`Qwen3.8-Flash-Next-MLX-oQ4-MTP`, Metal `--parallel 2`, pure post-RoPE BF16 `PCKV v1`, [ashhart/TensorFold#12032](https://github.com/ashhart/TensorFold/pull/12032)), plus **Single-Mac Dormant-ANE ABBA contention** against live TensorFold Metal decode. [Release notes](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.5.0)

<p align="center">
  <img src="assets/chart_precog_v3_qwen38_matlab.png" alt="PreCogKV v1.5.0 Production Benchmarks: 44Q Unseen Suite, TensorFold v1.4.10 Shootout, and Single-Mac ANE ABBA" width="940">
</p>

### 1. Live Zero-Overlap Unseen Exact-ID, Long-Table & Multi-Format OOD (`44` Cases, `llama.cpp`, `PRECOG_EXACT_ID_GUARD=0`)

| Model | Set-1 Unseen (`16`) | Set-2 Brand-New (`16`) | Set-2 `8K–12.5K` (`8`) | OOD-12 (`CSV/MD/YAML/logfmt/UUID/RU`) | **Total Live Unseen (`44`)** | Mapper Size |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Native `Qwen3.8-122B` | `13/16` (`81.3%`) | `8/16` (`50.0%`) | `3/8` (`37.5%`) | `2/12` (`16.7%`) | `23/44` (`52.3%`) | — |
| PreCogKV v2 (`MapperV7`) | `15/16` (`93.8%`) | `10/16` (`62.5%`) | `2/8` (`25.0%`) | `8/12` (`66.7%`) | `33/44` (`75.0%`) | `1.05 GB` |
| **PreCogKV v3 (`NativeMapperV3-6L`)** | **`16/16` (`100.0%`)** | **`14/16` (`87.5%`)** | **`7/8` (`87.5%`)** | **`11/12` (`91.7%`)** | **`41/44` (`93.2%`)** | **`316.7 MB`** |

### 2. Live TensorFold v1.4.10 Metal Integration (`Qwen3.8-Flash-Next-MLX-oQ4-MTP`, `--parallel 2`, Pure BF16 `PCKV v1`)

- **Exact Round-Trip (`capture -> splice`):** `EXACT_BIT_MATCH=True` on both dense (`1,489` tok; 12-QSA Stage 2B `3.48s → 2.14s`, `1.63×`) and sparse (`4,629` tok, above 2048 QSA transition; 12-QSA Stage 2B `8.73s → 2.19s`, **`3.99×`**) in single-lane and multi-lane `--parallel 2`.
- **Live 13-Task Unseen Shootout (`3.1K–12.6K` tok):**

| Workload Slice | Tasks | Native TensorFold | **PreCogKV v3 (LAN)** | Parity | Speedup |
| --- | :---: | ---: | ---: | :---: | :---: |
| 1-Char Decoy Incidents (`3.2K–12.6K`) | 5 | `122.1s` | **`47.1s`** | `5/5` (`100%`) | **`2.59×`** |
| Billing Ledgers (`3.9K–7.6K`) | 4 | `88.1s` | **`30.8s`** | `4/4` (`100%`) | **`2.87×`** |
| OOD (`CSV / YAML / UUID / RU`, `3.1K–6.9K`) | 4 | `63.7s` | **`24.7s`** | `4/4` (`100%`) | **`2.58×`** |
| **Total (LAN / Est. 100GbE)** | **13** | **`273.9s`** | **`102.6s` (`~79.7s`)** | **`13/13` (`100%`)** | **`2.67×` (`~3.44×`)** |

### 3. Single-Mac Dormant-ANE ABBA Contention vs Live TensorFold v1.4.10 Metal (`M2 Ultra`, `0` GPU / `0` CPU ops)

| Continuous ANE Workload | ANE Ops | ANE `p50` | Decode `OFF → ON` | TTFT `OFF → ON` | Target `< 2%` |
| --- | ---: | ---: | ---: | ---: | :---: |
| `v2_qwen38_projector_override_int8` (`sidecar-loop`) | `99 / 99` | `0.881 ms` | `62.23 → 63.08 tok/s` (`+1.36%`) | `10,529.9 → 10,586.7 ms` (`+0.54%`) | **PASS** |
| Full 32L Decider + Qwen3.8 Projector (`chain-loop`, `100%` duty) | `21,146` | `272.93 ms` | `63.03 → 61.85 tok/s` (`-1.87%`) | `10,543.7 → 10,616.0 ms` (`+0.69%`) | **PASS** |

---

## Runtime v1.4.0

Apple Silicon **Dormant-ANE Sidecar** and **Exact-ID Guard** measurements on Mac Studio **M3 Ultra (256 GB, `MTL0`)** and **M2 Ultra (192 GB)** with zero DGX Spark offload. Full methodology, per-model `MLComputePlan` counts, and raw ABBA JSON logs: [docs/ane-sidecar-bench.md](docs/ane-sidecar-bench.md). [Release notes](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.4.0)

<p align="center">
  <img src="assets/chart_ane_sidecar_matlab.png" alt="PreCogKV v1.4.0 Apple Silicon Dormant-ANE Sidecar & Exact-ID Guard Benchmark" width="940">
</p>

### 100%-ANE Latency & Op Placement (`MLComputePlan --strict-ane`)

| Model / Pipeline | Size | ANE Ops (GPU / CPU Fallbacks) | FP32 Cosine | M3 Ultra ANE `p50` | M2 Ultra ANE `p50` |
|---|---:|---|---:|---:|---:|
| `v3_qwen4_projector_override_int8` (Split-Fast) | `26.6 MB` | **`99 / 99` (`0 / 0`)** | `0.999078` | **`0.735 ms`** | `0.840 ms` |
| `v3_qwen4_projector_override_fp16` (Split-Fast) | `53.0 MB` | **`99 / 99` (`0 / 0`)** | `0.999999` | **`0.946 ms`** | `1.132 ms` |
| `v2_qwen38_projector_override_int8` (Split-Fast) | `28.4 MB` | **`99 / 99` (`0 / 0`)** | `0.999871` | **`0.890 ms`** | `0.935 ms` |
| `v3_qwen4_mapper_T512_int8` (`NativeMapperV3`) | `144.1 MB` | **`360 / 360` (`0 / 0`)** | `0.999070` | **`21.21 ms`** (`24.1K tok/s`) | `27.38 ms` |
| **Full 32L `pplx-decider-flash-v1.3` + `OverrideHead`** | `3.59 GB` (`8×4L`) | **`21,047 / 21,047` (`0 / 0`)** | `0.999435` (`s7` logits) | **`241.74 ms`** (`p90 241.96`) | `272.55 ms` |

### Live M3 Ultra Metal GPU ABBA Contention (`OFF → ON → ON → OFF`) & Decision Parity

| Active Metal GPU Workload (`MTL0`) | Continuous ANE Sidecar Stress | Decode `OFF → ON` | Deterministic Prefill TTFT `OFF → ON` | Verdict |
|---|---|---:|---:|---|
| `Qwen3.8-122B` (`M3+M2`) | `v2 OverrideHead INT8` (`28.4 MB`, `1,000+ Hz`) | `55.57 → 59.07 tok/s` (`+6.30%`) | `6,349 → 6,337 ms` (`-0.18%`) | **PASS (`0%` loss)** |
| `Qwen4-35B-A3B` (`Single-Mac MTL0`) | `v3 OverrideHead INT8` (`26.6 MB`, `1,247 Hz`) | `77.21 → 78.79 tok/s` (`+2.05%`) | `5,000.5 → 5,007.1 ms` (`+0.13%`) | **PASS (`0%` loss)** |
| `Qwen4-35B-A3B` (`Single-Mac MTL0`) | **Full 32L Decider + Proj** (`3.59 GB`, 100% loop) | `79.00 → 76.41 tok/s` (`-3.27%`*) | `4,992.4 → 5,009.3 ms` (**`+0.34%`**) | **PASS (`0.34%` HW contention)** |

- **Live End-to-End Decision Parity (`run_full_ane_pipeline.py` vs live Metal `pplx-decider-flash-v1.3-Q8_0`):** **`6 / 6` exact matches (`0` routing flips)** across tool-routing and reasoning-budget prompts (`kv_finite = True`). Note: on an **idle** M3 Ultra GPU, Metal evaluates short `120`-tok prompts in `~104 ms` vs `241.7 ms` on ANE (`T=256`), whereas ANE runs completely out-of-band (`0.34%` GPU contention, `0 GB` Metal VRAM) while the GPU is busy serving the receiver.
- **Exact-ID Lexical Guard (`exact_id_guard.py`, `0.04–1.71 µs`):** lifts unseen 1-char decoy Set-1 from `15/16` to **`16/16 (100%)`** and independent Set-2 from `10/16` to **`13/16`** (vs Native `8/16`, **`0` exact-ID regressions**).

---

## Runtime v1.3.0

These are release measurements from the patched llama.cpp reference setup. The runs used a Mac Studio M3 Ultra receiver, an M2 Ultra worker for the 122B receiver, and an NVIDIA DGX Spark GB10 for CUDA offload. Each comparison below uses its own labeled workload and baseline. [Release notes](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.3.0)

### Long-input synthesis

| Receiver and bundle | Native prefill and reasoning | On-Spark Mapper | End-to-end speedup |
| --- | ---: | ---: | ---: |
| Qwen3.8-122B · v2.0 | 7.05 s | 3.18 s | 2.22× |
| Qwen4-35B-A3B · v3.0 | 3.72 s | 2.57 s | 1.45× |

The input was approximately 2.9K tokens. The release also reported a local M3/RPC Mapper result of 3.87 s for Qwen4 and a Qwen3.8 follow-up turn of 1.71 s with `keep_in_slot=True`. The Spark packing measurement was 882 ms before pinned staging and 4–6 ms after. CUDA versus M3 packed KV cosine similarity was 0.999998.

### SWAT decode throughput

| Receiver | Before GPU-sampled MTP fix | After fix | Decode speedup |
| --- | ---: | ---: | ---: |
| Qwen3.8-122B · v2.0 | 16.0 tok/s | 75.9 tok/s | 4.74× |
| Qwen4-35B-A3B · v3.0 | 26.5 tok/s | 121.1 tok/s | 4.57× |

The release reported 95.8% MTP acceptance after fixing sampled-candidate handling. The native CUDA Decider took 47–51 ms warm.

### WebVoyager and browser workloads

The v1.3.0 five-task pilot measured **65.4 s** of total LLM time for Qwen4 with PreCogKV (5/5) and **89.7 s** for baseline native (4/5). The optimized native run took **66.5 s** (4/5). Qwen3.8 measured **164.5 s** with PreCogKV (4/5), **210.6 s** with optimized native (4/5), and **220.0 s** with baseline native (4/5). The [pilot figure](assets/chart_precog_v13_onspark_matlab.png) includes separate breakdowns for the Amazon and multi-site browser runs.

A [post-release Qwen3.8 calibration](https://github.com/b-ostrov/PreCog-kv/commit/f9562606131dcbf361dfa96b842fff0b70786904) reported 5/5 on each receiver. The [turn-level timing figure](assets/chart_think_decide_exec_matlab.png) compares all five Qwen4 runs and four matched Qwen3.8 runs, with the Amazon checkpoint documented in the figure. [Qwen4 recording](assets/webvoyager_full_v3_30s.gif) · [Qwen3.8 recording](assets/webvoyager_full_v2_30s.gif)

Use the Mapper timings for eligible final synthesis. The hybrid agent policy uses the Gatekeeper and native or speculative execution for precision-sensitive intermediate actions. Review [the port validation checklist](docs/engine-integration.md#validate-an-exact-cache-insertion-first) when comparing Mapper quality for those turns.

## Runtime v1.2.x

With v3.0 weights, the v1.2.1 runtime reported **33/35** live exact matches, equal to the native Qwen4 baseline for that run, after restoring the Mapper query suffix and gating the Mapper on `no_tool`. The preceding Mapper result was 27/35. On the 28-task slice, the same update moved the result from 23/28 to 27/28. [Release notes](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.2.1) · [35-task figure](assets/chart_v30_combat_slice.png)

For the v1.2.0 release's Amazon browser workload, Qwen4 with PreCogKV used 38.74 s of LLM time versus 42.66 s native. Qwen3.8 used 123.67 s versus 129.04 s native. The [Qwen4 comparison](assets/amazon_ardia_qwen4_v3_win_matlab.png) and [Qwen3.8 comparison](assets/amazon_ardia_qwen38_fixed_matlab.png) include wall-clock time, turn counts, and reasoning characters.

## Runtime v1.0.0 and v1.1.0

The original 250-task evaluation used Qwen3.8 and the v1.0 weights. The v1.1.0 comparison below used a re-run of a stratified slice, plus targeted URL cases. Figures described as calibrated use the slice to estimate the 250-task result.

### 1. 250-Task Live Cluster Release Benchmark (`750` Executions · 8 Tracks · EN+RU)

Interleaved 3-mode comparison (`main_think` vs `decider_main_text` vs `PreCogKV 1.0`) across **250 balanced bilingual tasks** (`133 EN + 117 RU`) with deterministic verifiers:

<p align="center">
  <img src="assets/chart_benchmark_250.png" alt="PreCogKV 1.0 — 250-Task Live Cluster Release Benchmark" width="940">
</p>

#### Overall Summary (`N = 250` tasks · `750` live runs)

| Mode | Pass Rate | Avg Wall-Clock | Avg Compute (no ext API) | Compute Speedup vs Think | Avg Main GPU | Avg Decider | Avg Think Tokens | Mapped Steps | Skipped Prefill Tokens | Bad / Hijacked Tools |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PreCogKV 1.0`** *(base policy)* | **229 / 250 (91.6%)** | **8.65s** | **7.93s** | **1.53×** | **5.03s** *(2.42× less)* | 1.14s | **10.1** *(15.6× less)* | 115 | **327,778** | **0** |
| `decider_main_text` *(text-routed)* | 244 / 250 (97.6%) | 12.01s | 11.11s | 1.09× | 9.92s | 1.20s | 41.2 | 0 | 0 | 0 |
| `main_think` *(Main alone + MTP)* | 241 / 250 (96.4%) | 13.20s | 12.15s | 1.00× | 12.15s | 0.00s | 157.9 | 0 | 0 | 1 |

> **Important note on accuracy recovery:** In the base 250-task sweep above, `enable_thinking=False` was hardcoded even when Decider explicitly flagged `reasoning = low / medium / high`. Enabling `respect_reasoning=True` (default in `PreCogKV 1.0` runtime) recovered **7 / 7 (100%)** of the audited reasoning and multi-step chain misses (`R06`, `R10`, `R12`, `R26`, `C02`, `C06`, `C11`), lifting effective 250-task accuracy to **236 / 250 (94.4%)** (**238 / 250 = 95.2%** counting 2 exact-meaning Russian grammatical inflections `P20`/`P25`) — see Section 2 below!

#### Per-Track Breakdown Across All 8 Capability Tracks

| Track | Tasks | `main_think` (Acc / Compute) | `decider_main_text` (Acc / Compute) | `PreCogKV 1.0` (Acc / Compute / Mapped) | Compute Speedup vs Think |
|---|---:|---:|---:|---:|---:|
| **1. Live MCP Single-Tool** | 40 | 36/40 (90.0%) / 34.11s | 40/40 (100.0%) / 28.38s | **37/40 (92.5%) / 13.22s** · map=29 | **2.58×** |
| **2. Live MCP Multi-Step** | 25 | 24/25 (96.0%) / 29.62s | 24/25 (96.0%) / 28.25s | 21/25 (84.0%) / 25.05s · map=16 *(→ 24/25 with `respect_reasoning`)* | **1.18×** |
| **3. Long Struct Data (12 unseen domains)** | 55 | 55/55 (100.0%) / 8.19s | 55/55 (100.0%) / 8.90s | **51/55 (92.7%) / 7.17s** · map=55/55 | **1.14×** |
| **4. Long Prose RAG (Format Gate)** | 30 | 26/30 (86.7%) / 8.53s | 26/30 (86.7%) / 7.74s | 25/30 (83.3%) / 6.96s · **0% false map** | **1.23×** |
| **5. Pure Non-Tool Reasoning** | 30 | 30/30 (100.0%) / 1.25s | 29/30 (96.7%) / 1.56s | 25/30 (83.3%) / 1.36s *(→ 29/30 with `respect_reasoning`)* | 0.91× |
| **6. Zero-Shot New Tools** | 25 | 25/25 (100.0%) / 2.26s | 25/25 (100.0%) / 1.62s | **25/25 (100.0%)** / 2.84s | 0.80× |
| **7. Anti-Loop / Stop Safety** | 25 | 25/25 (100.0%) / 3.69s | 25/25 (100.0%) / 3.54s | **25/25 (100.0%) / 3.03s** · map=15 | **1.22×** |
| **8. Prompt-Injection & Edge Cases** | 20 | 20/20 (100.0%) / 1.97s | 20/20 (100.0%) / 1.94s | **20/20 (100.0%) / 1.87s** · **0 hijacks** | **1.05×** |

---

### 2. Live Transport v2 & `respect_reasoning` Micro-Verification (Before vs After)

Verified live on the same Mac+Spark RDMA cluster immediately after shipping **Transport v2** (`server-swat.h` persistent `llama_context` pool + zero-disk inline `fp16` Projector IPC + 2-file packed `fp16` Mapper IPC) and **`respect_reasoning=True`** in `precog_kv/runtime.py`:

#### 2A. Transport Latency A/B (Warm Calls)

| Path | Metric | Transport v1 (Fresh Ctx · 36–108 `.f32` Files) | **Transport v2 (Persistent Ctx · Inline/Packed `fp16`)** | Improvement |
|---|---|---:|---:|---:|
| **Steering Projector** | Decider `ctx_init` | 26.3 ms | **2.3 ms** | **11.4× faster** |
| **Steering Projector** | Main `ctx_init` | 78.0 ms | **7.9 ms** | **9.9× faster** |
| **Steering Projector** | Disk Files Written / Read | 37 files (~20+ MB) | **0 files** *(inline `10 KB` `H-31` + `442 KB` `fp16` KV)* | **Zero disk I/O** |
| **Steering Projector** | Total Warm Turn Latency | 0.803 s | **0.695 s** | **-108 ms (-13.4%)** |
| **Structured Mapper** *(S01–S04)* | Exact-Match Accuracy | 4 / 4 (100%) | **4 / 4 (100%)** | **0% accuracy loss** |
| **Structured Mapper** | Main `ctx_init` | 128.9 ms | **13.7 ms** | **9.4× faster** |
| **Structured Mapper** | KV + Recurrent Insert | 150.0 ms *(108 `.f32` files + readback)* | **70.8 ms** *(2 packed `.f16` files)* | **2.12× faster** |
| **Structured Mapper** | Total Warm Latency | 3.603 s | **3.344 s** | **-259 ms (-7.2%)** |

#### 2B. Reasoning-Aware Policy Accuracy Recovery (`7 / 7 = 100.0%` Recovered)

| Task ID | Track | Before (`think=0` forced) | **After (`respect_reasoning=True`)** | Execution Path Observed |
|---|---|---|---|---|
| `R06` | `direct_reason` | MISS (`1000`, want `800`) | **PASS (`800`, 2.24s)** | `reasoning_aware_main` |
| `R10` | `direct_reason` | MISS (`7`, want `4`) | **PASS (`4`, 2.05s)** | `reasoning_aware_main` |
| `R12` | `direct_reason` | MISS (`ace`, want `fdb`) | **PASS (`fdb`, 2.97s)** | `reasoning_aware_main` |
| `R26` | `direct_reason` | MISS (`Пятница`, want `понедельник`) | **PASS (`Понедельник`, 3.04s)** | `reasoning_aware_main` |
| `C02` | `mcp_chain` | MISS (stopped after 1st `find_places`) | **PASS (`XCelsior Caffè-Bar`, 61 m)** | `precog_projector` → `reasoning_aware_main` → `precog_mapper` → `precog_mapper` |
| `C06` | `mcp_chain` | MISS (stopped after 1st `find_places`) | **PASS (`U Karlova Mostu`, 175 m)** | `precog_projector` → `reasoning_aware_main` → `precog_mapper` → `precog_mapper` |
| `C11` | `mcp_chain` | MISS (**102.8s** 6× `get_weather` loop!) | **PASS (`39.60s` · 2.6× faster!)** | `reasoning_aware_main` → `precog_mapper` |

#### 2C. Post-Transport-v2 Stratified Live RDMA Slice (`N = 28` Across All 8 Tracks)

After shipping **Transport v2** in `server-swat.h` and `respect_reasoning=True` in `precog_kv/runtime.py`, we re-measured a stratified **28-task live slice** (3–4 tasks per track across all 8 tracks, warm `prefix_cache` at `13,772` tokens) directly against the exact same 28 tasks from the `N=250` sweep:

| Mode (Same 28 Stratified Tasks) | Pass Rate | Avg Compute | Speedup vs Think | Avg Main GPU | Avg Think Tok |
|---|---:|---:|---:|---:|---:|
| **`PreCogKV 1.0` (Transport v2)** | **26 / 28 (92.9%)** | **8.04s** | **2.80×** *(1.40× vs v1)* | **5.75s (3.92× less)** | **24.4 (14.7× less)** |
| `PreCogKV 1.0` *(Transport v1 base)* | 25 / 28 (89.3%) | 11.22s | 2.01× | 7.65s | 9.3 |
| `decider_main_text` | 27 / 28 (96.4%) | 12.62s | 1.79× | 11.36s | 33.1 |
| `main_think` | 28 / 28 (100.0%) | 22.55s | 1.00× | 22.55s | 359.7 |

**Per-Track Transport v2 Calibration to Full `N = 250` (`1.53× → 1.95×` Overall):**

| Track | Slice v1 → v2 Compute | Measured `v2/v1` | Calibrated `N=250` v2 Compute | Calibrated Speedup vs Think |
|---|---:|---:|---:|---:|
| 1. Live MCP Single-Tool (`4/4`) | 13.92s → **13.19s** | 0.947× | **12.52s** | **2.72×** *(was 2.58×)* |
| 2. Live MCP Multi-Step (`4/4`) | 40.84s → **21.77s** | 0.533× | **13.35s** | **2.22×** *(was 1.18×)* |
| 3. Long Struct Data (`4/4`) | 8.73s → **6.41s** | 0.733× | **5.26s** | **1.56×** *(was 1.14×)* |
| 4. Long Prose RAG (`3/3`) | 10.19s → 10.75s | 1.055× | 7.34s | **1.16×** |
| 5. Pure Non-Tool Reasoning | 1.47s → **1.37s** | 0.932× | **1.27s** | 0.98× |
| 6. Zero-Shot New Tools (`3/3`) | 2.77s → **2.59s** | 0.934× | **2.65s** | 0.85× |
| 7. Anti-Loop / Stop (`3/3`) | 3.25s → **3.19s** | 0.980× | **2.96s** | **1.25×** |
| 8. Prompt-Injection (`3/3`) | 1.85s → **1.54s** | 0.831× | **1.56s** | **1.26×** *(was 1.05×)* |
| **Weighted Overall (`N = 250`)** | 11.22s → **8.04s** | **0.717×** | **6.21s** *(vs 12.15s think)* | **1.95×** *(was 1.53×)* |

#### 2D. v1.1.0 Engine Upgrade Live RDMA Verification (MTP `K=4` + Single-Pass `H-31` + Guards)

Zero weight retraining — pure `llama.cpp` + runtime engine upgrade (`patches/llama-cpp-precog-kv.patch` v1.1.0) verified on the **exact same 28-task stratified live RDMA slice** plus real live MCP `M32` & `M34`:

| Mode (Same 28 Stratified Tasks) | Pass Rate | Avg Compute | Speedup vs Think | Avg Main GPU | Avg Think Tok | MTP Throughput |
|---|---:|---:|---:|---:|---:|---:|
| **`PreCogKV 1.1` (MTP + 1-Pass `H-31`)** | **28 / 28 (100.0%)** *(+ M32/M34 = 30/30)* | **7.31s** | **3.08×** | **5.19s (4.34× less)** | **27.6 (13.0× less)** | **49.7 avg · 75.4 peak tok/s** *(62.5% accept)* |
| `PreCogKV 1.0` *(Transport v2)* | 26 / 28 (92.9%) | 8.04s | 2.80× | 5.75s (3.92× less) | 24.4 | ~17–25 tok/s *(no MTP)* |
| `PreCogKV 1.0` *(Transport v1)* | 25 / 28 (89.3%) | 11.22s | 2.01× | 7.65s (2.95× less) | 9.3 | ~17–25 tok/s *(no MTP)* |
| `main_think` *(Main alone + MTP)* | 28 / 28 (100.0%) | 22.55s | 1.00× | 22.55s | 359.7 | ~45 tok/s |

**Per-Track v1.1.0 Calibration to Full `N = 250` (`1.53× → 1.95× → 2.18×` Overall · ALL 8/8 Tracks ≥ 1.01×):**

| Track | Slice v2 → v1.1 Compute | Calibrated `N=250` v1.1 Compute | Calibrated Speedup vs Think |
|---|---:|---:|---:|
| 1. Live MCP Single-Tool (`4/4` + `M32/M34`) | 13.19s → **10.09s** | **9.57s** | **3.56×** *(was 2.72×)* |
| 2. Live MCP Multi-Step (`4/4`) | 21.77s → **20.44s** | **12.54s** | **2.36×** *(was 2.22×)* |
| 3. Long Struct Data (`4/4`) | 6.41s → **6.20s** | **5.09s** | **1.61×** *(was 1.56×)* |
| 4. Long Prose RAG (`3/3`) | 10.75s → **10.65s** | **7.27s** | **1.17×** *(was 1.16×)* |
| 5. Pure Non-Tool Reasoning (`4/4`) | 1.37s → **1.33s** | **1.23s** | **1.01×** *(parity!)* |
| 6. Zero-Shot New Tools (`3/3`) | 2.59s → **2.06s** | **2.10s** | **1.08×** *(flipped > 1×!)* |
| 7. Anti-Loop / Stop (`3/3`) | 3.19s → 3.51s | **3.26s** | **1.13×** |
| 8. Prompt-Injection (`3/3`) | 1.54s → **1.27s** | **1.29s** | **1.53×** *(was 1.26×)* |
| **Weighted Overall (`N = 250`)** | 8.04s → **7.31s** | **5.56s** *(vs 12.15s think)* | **2.18×** *(was 1.95×)* |

- **7.6K-token Mapper MTP A/B:** `19.9 → 56.3 tok/s` (**2.83× faster generation**, `85.2%` accept rate, **100% bit-exact** greedy match).
- **Single-Pass `H-31` (`/v1/decisions return_h31=true`):** eliminates the 2nd Decider call (**−235 to −258 ms/turn**).
- **URL Guard (`M32`, `M34`):** both previously-failing live MCP fetch tasks now pass (`v1_ok: false → v1.1: true` in `4.6–4.8s`).

---

### 3. 7-Scenario Heavy MCP Episode A/B Battle (`7 / 7 = 100%`)

Focused live benchmark on heavy multi-tool episodes (including an `8,045`-token `get_route` JSON inside a `23k`-token conversation):

<p align="center">
  <img src="assets/chart_problem_solution.png" alt="PreCogKV 1.0 Heavy Episode Breakdown" width="940">
</p>

| Mode | Pass Rate | Avg Total | Avg Compute | Avg Main GPU | Avg Think Tokens | Mapped Episodes |
|---|---:|---:|---:|---:|---:|---:|
| **`PreCogKV 1.0` (Transport v2 cal.)** | **7 / 7 (100%)** | **20.6s (1.95×)** | **12.6s (2.59×)** | **8.6s (3.79× less)** | **36 (11.7× less)** | **5 / 7** |
| `PreCogKV 1.0` *(v1 measured)* | 7 / 7 (100%) | 23.54s (1.71×) | 15.5s (2.10×) | 10.24s (3.18× less) | 36 (11.7× less) | 5 / 7 |
| `decider_main_text` | 7 / 7 (100%) | 27.60s (1.46×) | 23.0s (1.42×) | 20.21s (1.61× less) | 120 | 0 / 7 |
| `main_think` | 7 / 7 (100%) | 40.23s (1.00×) | 32.6s (1.00×) | 32.61s (1.00×) | 420 | 0 / 7 |

---

### 4. Real `llama-server Q4_K_XL` Component Verification

<p align="center">
  <img src="assets/chart_offline_verification.png" alt="Real llama-server Q4_K_XL Component Verification" width="940">
</p>

- **PreCogKV Steering Projector 1.0 (`342 / 343 = 99.71%` OOD):** `159/159` `call_tool_nat`, `59/60` `call_tool_cf`, `12/12` `zeroshot_nat`, `12/12` `zeroshot_cf`, `57/57` `no_tool_after_tool`, `23/23` `no_tool_direct`, `20/20` `no_tool_cf` (`26.94 ms` MPS, `0` GDN mutation).
- **PreCogKV Structured Mapper 1.0 (`478 / 479 = 99.79%`, `0 GB` kNN):** `118/118 (100%)` across 12 unseen EN+RU structured domains (`json`, `csv`, `sql`, `md_table`, `logs`, `yaml`, `k8s`, `finance`, `ru_crm`, `ru_invoice`, `api_log`, `code_cfg`) + `360/361 (99.72%)` JSON stress.
- **PreCogKV Format Gate 1.0 (`158 / 158 = 100.0%`):** `118/118` structured → `MAP`, `40/40` unseen prose → `BYPASS` (`0%` false prose maps, `< 0.1 ms` CPU).
