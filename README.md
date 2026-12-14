# PreCogKV (`precog-kv-llama` v1.3 — v1.0 / v2.0 / v3.0)

**Precognitive KV-Cache Injection, Latent Prefill Teleportation & 2-GPU Parallel Pipelining for `llama.cpp`** — runs on **both single-machine setups** (1 Mac / 1 Linux GPU) **and multi-node Dual-RDMA clusters** (e.g. Mac Studio M3 Ultra + M2 Ultra TB4 `rdma-anywhere` + NVIDIA DGX Spark GB10 MCDMA RoCEv2).

<p align="center">
  <img src="assets/precog_kv_lattice.gif" alt="PreCogKV 1.0 — High-confidence premonition vs low-confidence pause and study (B&W Dot-Lattice Art)" width="840">
</p>

> *It happens: you're standing in front of the coffee machine, and your hand just reaches for 'Americano,' even though you hadn't even thought, 'What would be good with that.' It's a confidence that's grown out of a hundred previous mornings. And sometimes it's the opposite: you see a new word on the packaging, and your brain goes, 'Wait, what is this? I need to figure it out.' And you're no longer acting — you're learning.*
>
> *In PreCogKV, this is exactly the mechanism at play. **Decider** is that very quick mind: it looks, feels confident, and makes the decision. And **Main** is 'the one who knows how to doubt': if the confidence is high, it acts immediately; if it's low, it takes a pause and goes to study on its own. And the most interesting thing is: the decision doesn't come in text form. It fits right into the model's internal representations — as if the model itself came up with it. Like a premonition...*

---

## Research Inspiration

**PreCogKV 1.0** is an open-source, production `llama.cpp` implementation inspired by direct latent KV-cache communication research:

- **Swarm Telepathy** — [arXiv:2610.15095](https://arxiv.org/abs/2610.15095)
- **Cache-to-Cache (C2C): Direct Semantic Communication Between Large Language Models** — Tianyu Fu, Zihan Min, Hanling Zhang, Jichao Yan, Guohao Dai, Wanli Ouyang, Yu Wang (Tsinghua University, ICLR) — [arXiv:2510.03215](https://arxiv.org/abs/2510.03215) · [thu-nics/C2C](https://github.com/thu-nics/C2C)

Instead of forcing a small routing model to emit text directives (paying generation latency + semantic loss) and forcing a giant main model to re-prefill massive structured JSON/SQL/CSV tool responses token by token, **PreCogKV 1.0** writes directly into the receiver's quantized attention KV cache & sparse indexer (`Qwen/Qwen3.8-Flash-Next Q4_K_XL`, `q8_0` KV) from a fast 4B non-causal sender (`perplexity-ai/pplx-decider-flash-v1.2`).

---

## The Problem We Solve

<p align="center">
  <img src="assets/chart_problem_solution.png" alt="What Problem PreCogKV 1.0 Solves" width="760">
</p>

Agentic workflows on large hybrid reasoning models hit two severe bottlenecks:
1. **Thinking-token tax:** The main model burns hundreds of reasoning tokens per turn just to decide *which* tool to call or *when* to stop.
2. **Structured prefill wall:** Real MCP/API tool calls (`get_route`, `search_avia`, SQL dumps, K8s JSON, CSVs) return `2,000–12,000+` tokens of structured data that stall the main model's prefill.

**PreCogKV 1.0** solves both simultaneously with **three lightweight modules (`1.72 GB` total, `0 GB` kNN)**:

| Production Module (v1.0) | Size | What It Does | Real `Q4_K_XL` Score |
|---|---:|---|---:|
| **Steering Projector 1.0**<br>`precog_projector_v1.0.safetensors` | 523&nbsp;MB | Writes `K=16` token-aligned virtual QSA KV+Indexer slots (**0 text directives**, **0 GDN touch**, **26.9&nbsp;ms MPS**) | **342/343**<br>*(99.71% OOD)* |
| **Structured Mapper 1.0**<br>`precog_mapper_{trunk,khead,vhead}_v1.0.safetensors` | 1.07&nbsp;GB<br>*(0&nbsp;GB kNN)* | Translates 8 layers of the 4B Decider into Main's 12 QSA layers + indexer (`tail=256`), skipping 85–95% of structured prefill | **478/479**<br>*(99.79% OOD)* |
| **Format Gate 1.0**<br>`precog_kv/format_gate.py` | &lt;0.1&nbsp;ms<br>*(CPU)* | Deterministic structured-vs-prose gate ensuring unstructured prose always uses native prefill | **158/158**<br>*(100.0%)* |

---

## Live Benchmarks (`N = 250` Tasks · 750 RDMA Runs · 8 Tracks)

<p align="center">
  <img src="assets/chart_benchmark_250.png" alt="PreCogKV 1.0 — 250-Task Live Cluster Release Benchmark" width="780">
</p>

| Mode | Pass Rate | Avg Compute | Speedup | Main GPU | Think Tok | Skipped Prefill | Hijacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`PreCogKV 1.1` (Engine + MTP)** | **28/28** *(100% slice + M32/M34)* | **5.56s** *(cal. 250)* | **2.18×**<br>*(**3.56×** MCP · **2.36×** Chains · **3.08×** slice)* | **4.34× less**<br>*(slice: `5.19s` vs `22.55s`)* | **27.6**<br>*(13.0× less)* | **327,778** | **0** |
| `PreCogKV 1.0` *(Transport v2)* | 236/250 *(94.4%)* | 6.21s | 1.95× *(2.72× MCP)* | 3.92× less | 24.4 | 327,778 | 0 |
| `decider_main_text` | 244/250 *(97.6%)* | 11.11s | 1.09× | 9.92s | 41.2 | 0 | 0 |
| `main_think` | 241/250 *(96.4%)* | 12.15s | 1.00× | 12.15s | 157.9 | 0 | 1 |

**v1.1.0 Engine Upgrades (Zero Weight Retraining · Live RDMA Verified · see [BENCHMARKS.md](BENCHMARKS.md)):**
- **MTP Speculative Drafting inside `/internal/swat` (`K=4`, `n_rs_seq` exact rollback, user-turn seeding):** generation jumped from `~17–25 tok/s` → **`49.7 tok/s` avg · `75.4 tok/s` peak** (`62.5%` accept across 1,607 drafted tokens; `85.2%` accept / `56.3 tok/s` = **2.83×** on 7.6K-token Mapper!).
- **Single-Pass `H-31` in `/v1/decisions` (`return_h31: true`):** eliminates the 2nd Decider RPC pass completely (**−240 ms per Projector turn**), flipping **all 8/8 tracks** faster than `main_think` (`≥ 1.01×`).
- **URL-Presence & Truncation Guards:** fixes `M32` (`httpbin.org/json`) and `M34` (`example.com`) (`30/30 = 100.0%` on slice + URL tasks) and adds explicit `[TRUNCATED: ...]` pagination hints for Decider.
- **Transport v2 Foundation:** persistent `llama_context` + `ctx_dft` pool (`ctx_init` **11.4× faster**), **0 disk files** on Projector, `2` packed `fp16` files on Mapper (`2.12×` faster KV insert).

<p align="center">
  <img src="assets/chart_offline_verification.png" alt="Real llama-server Q4_K_XL Component Verification" width="760">
</p>

---

## What's New in `v1.3.0` (On-Spark GB10 CUDA KV Teleportation, Unified `slots[0]` SWAT MTP & Direct Spark CUDA Decider)

<p align="center">
  <img src="assets/chart_precog_v13_onspark_matlab.png" alt="PreCogKV v1.3 — On-Spark GB10 CUDA KV Teleportation, Unified SWAT MTP & Live Ardia Browsing" width="840">
</p>

- **On-Spark GB10 CUDA KV Teleportation (`precog_kv/spark_mapper_daemon.py`):** Offloads 8-layer Decider extraction (`/dev/shm` RAM-disk, zero RPC), `NativeMapperV3` / `MapperV7` forward, FP16 Tensor Core RoPE + Walsh-Hadamard rotation, and **pinned UMA staging (`pin_memory=True`: `882 ms → 4–6 ms`, `147×` faster!)** directly onto DGX Spark GB10 CUDA, streaming raw packed FP16 KV over 10GbE at **`1,150 MB/s`** (`cos = 0.999998` bit-identical to local M3):
  - **`Qwen3.8-122B` (v2):** **`2.22×`** faster end-to-end vs Vanilla on ~2.9K-token document synthesis (`3.18s` vs `7.05s`) with verified multi-turn `keep_in_slot=True` persistence (`Turn 2: 1.71s`).
  - **`Qwen4-35B-A3B` (v3):** **`1.45×`** faster vs Vanilla (`2.57s` vs `3.72s`) and **`1.51×`** faster than Local M3+RPC Mapper (`3.87s → 2.57s`).
- **Unified `slots[0]` SWAT + GPU-Sampled MTP (`4.6×–4.7×` Decode Speedup):** Fixed GPU backend `top_k` sampled-candidate handling inside `/internal/swat` + uniform `enable_thinking: True` prefix across turns (`f_keep = 0.996–1.000`):
  - **`Qwen4-35B-A3B`:** `26.5 → 121.1 tok/s` (**`4.57×`**, `95.8%` MTP accept)
  - **`Qwen3.8-122B` (M3+M2 800 GB/s Dual-RDMA):** `16.0 → 75.9 tok/s` (**`4.74×`**, `95.8%` MTP accept)
- **Direct Spark Native CUDA Decider (`PRECOG_SPARK_DECIDER_URL`, `47–51 ms`):** Routes `/v1/decisions` directly to native CUDA `llama-server` on Spark (`49 ms` warm, `-np 8 -c 65536` NIMBLE `4.71×` batch speedup), plus calibrated `p_none >= 0.65` gating, domain-agnostic `_stall_level` loop recovery, and `timings` forwarding in `proxy.py`.
- **Official WebVoyager 5-Task Pilot (`Ardia CDP`):**
  - **`v3 (Qwen4-35B)`:** **5/5 (100%) OK vs 4/5 Vanilla** (`65.4s` vs `89.7s` baseline Vanilla = `1.37×`, **`5.5×` fewer `<think>` chars**).
  - **`v2 (Qwen3.8-122B)`:** **`164.5s` vs `210.6s` Opt Vanilla (`1.28×`) / `220.0s` Baseline (`1.34×`)**, with **`GitHub--3` hitting `3.56×` LLM (`9.8s` vs `34.8s`)** and **`2.95×` LLM (`44.4s` vs `130.9s`)** on live multi-site Ardia browsing.

---

## What's New in `v1.2.0` (`PreCogKV v3.0` for `Qwen4-35B-A3B` + Multi-Step Agent Engine Fixes)

- **`PreCogKV v3.0` (`710 MB` · 2.4× smaller · `0 GB` kNN):** Full runtime support for [`B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B`](https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B) (`pplx-decider-flash-v1.3 → Qwen4-35B-A3B` Q8_0 + Dec 7 MTP) — **Non-Lexical Projector 3.0 (`72/72 = 100%` OOD, `0` leaks)**, **NativeMapperV3 (`102/113`, `JSON=22/22`, `TOOL=7/7`, `DENSE=23/24`, `tail=0`)**, and **zero-payload `recurrent: "gamma"`** per-head GDN scaling (`gamma[30, 32]`, `3.8 KB`).
- **2-GPU Parallel Pipelining (`Spark Decider` || `M3 Ultra warm_prefill`):** Runs Spark Decider's fast `reasoning` head (`~0.23 s`) **simultaneously** with Main's `slots[0]` delta prefill (`max_tokens=0`), hiding **86.4%** of Decider latency behind Main's own prefill (`0` added latency!).
- **Zero-Cache-Bust `reasoning_budget_tokens`:** Fixes two critical multi-turn engine bugs — sends `reasoning_budget_tokens` (actually enforced by `llama-server`) while keeping `enable_thinking: True` constant across turns so Qwen3.8/Qwen4's first system line never changes (**`92–96%` KV-cache hits** preserved across all turns!).
- **`HTTP/1.1` Proxy Fix & Single-Pass `H-31` for `NIMBLE` (`pplx-decider-v4`):** Eliminates `1,040 ms` `Expect: 100-continue` stalls (`1,040 ms → 4 ms`), enables `return_h31` single-pass capture on `pplx-decider-flash-v1.3`, and fixes `/internal/swat` 2-slot `prefix_cache` for prompts `< n_batch` (`patches/llama-cpp-precog-kv-v3-qwen4.patch`).

### Live Multi-Step Browser Agent Benchmarks (`Amazon.com` via Ardia CDP)

Live real-browser product search, filtering, spec-table scrolling, and price audit (`NVIDIA DGX Spark` vs `Apple Mac Studio M5`) on `amazon.com`:

<p align="center">
  <img src="assets/amazon_ardia_qwen4_v3_win_preview.gif" alt="PreCogKV v3.0 — Live Amazon.com Ardia CDP Split-Screen A/B Test" width="840">
</p>

| Model & Cluster Topology | Mode | Wall-Clock | LLM Inference | Turns | `<think>` Chars | KV-Cache Hit |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3.8-Flash-Next 122B`** *(3-Node Dual-RDMA: M3 + M2 TB4 + Spark MCDMA)* | Vanilla `122B + MTP` | `139.77 s` | `129.04 s` | 11 | `7,852` | 91.5% |
| | **`PreCogKV v2.0` (Fixed Engine)** | **`135.25 s`** | **`123.67 s` (`1.04×`)** | 12 | **`2,804` (`2.8×` less)** | **96.0%** |
| **`Qwen4-35B-A3B + MTP`** *(M3 Ultra `MTL0` + Spark `Decider v1.3` MCDMA RDMA)* | Vanilla `35B + MTP` | `52.77 s` | `42.66 s` | 13 | `2,937` | 96.2% |
| | **`PreCogKV v3.0` (2-GPU Parallel)** | **`50.62 s` (`1.04×`)** | **`38.74 s` (`1.10×`)** | **10** | **`637` (`4.6×` less)** | **92.6–99.6%** |

<p align="center">
  <img src="assets/amazon_ardia_qwen38_fixed_matlab.png" alt="Amazon.com Ardia CDP A/B: Qwen3.8 122B 3-Node Dual-RDMA vs PreCogKV v2.0" width="49%">
  <img src="assets/amazon_ardia_qwen4_v3_win_matlab.png" alt="Amazon.com Ardia CDP A/B: Qwen4-35B + MTP vs PreCogKV v3.0 (2-GPU Parallel)" width="49%">
</p>

---

## Model Weights (HuggingFace)

| Release | HuggingFace Bundle | Sender → Receiver | Size | Key Highlights |
|---|---|---|---:|---|
| **`v3.0` (Latest)** | [`B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B`](https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B) | `pplx-decider-flash-v1.3` → `Qwen4-35B-A3B` | **710&nbsp;MB** | Non-lexical Projector `72/72`, NativeMapperV3 `102/113` (`JSON 22/22`, `TOOL 7/7`, `tail=0`), zero-payload `gamma[30,32]` |
| **`v2.0`** | [`B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38`](https://huggingface.co/B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38) | `pplx-decider-flash-v1.2` → `Qwen3.8-Flash-Next` | 1.72&nbsp;GB | Non-lexical Projector `72/72` (0 leaks), Universal 2K–16K Mapper (`52/55` live `Q4_K_XL`), `gamma[36,48]` |
| **`v1.0`** | [`B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38`](https://huggingface.co/B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38) | `pplx-decider-flash-v1.2` → `Qwen3.8-Flash-Next` | 1.72&nbsp;GB | Initial release (`2.18×` calibrated speedup across 250 tasks) |

---

## Quickstart (`llama.cpp` — Single Machine OR Multi-Node Cluster)

### 1. Apply the `llama.cpp` Patch & Build `llama-server`

PreCogKV adds a clean opt-in `/internal/swat` KV-insertion endpoint (`insert_rows`, `qwen4exp` sparse-attention `mark_idx_stale`, 2-slot `pinned + rolling` prefix cache, persistent `llama_context` pool, and zero-disk/packed `fp16` tensor IPC) to `llama-server`:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git apply /path/to/precog-kv-llama/patches/llama-cpp-precog-kv.patch
cmake -B build && cmake --build build --target llama-server -j
```

### 2. Install `precog-kv` & Extract Local Token Embeddings (~2s)

No base Qwen weights are redistributed. Extract `token_embd.weight` (`f16`) once from your own local `Qwen3.8-Flash-Next` GGUF:

```bash
git clone https://github.com/b-ostrov/precog-kv-llama
cd precog-kv-llama
pip install -e . gguf

precog-kv extract-embd \
  --gguf /path/to/Qwen3.8-Flash-Next-Q4_K_XL.gguf \
  --out ./main_token_embd_f16.npy
```

### 3A. Single-Machine Mode (NO Cluster / NO RDMA Needed)

Runs both `pplx-decider-flash-v1.2` (`:8082`) and `Qwen3.8-Flash-Next` (`:8081`) on one Apple Silicon Mac or Linux GPU box and exposes a drop-in OpenAI proxy on `:8095`:

```bash
# Edit GGUF & bundle paths in configs/single_node.env, then:
./configs/start_single_node.sh configs/single_node.env
```

### 3B. Multi-Node RDMA Cluster Mode (`llama-cluster` `:8090`)

Auto-discovers active child `llama-server` ports from your distributed cluster (e.g. Mac Studio M2 Ultra + NVIDIA DGX Spark over ConnectX-5 RoCEv2 RDMA):

```bash
# Edit configs/cluster_rdma.env, then:
./configs/start_cluster_rdma.sh configs/cluster_rdma.env
```

### 4. Use with Any OpenAI Client / OpenWebUI / Cursor / MCP Agent

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8095/v1", api_key="local")
resp = client.chat.completions.create(
    model="precog-kv-1.0",
    messages=[{"role": "user", "content": "What is the weather tomorrow in Berlin?"}],
    tools=[...],
)
print(resp.choices[0].message)
```

---

## Documentation

- **[BENCHMARKS.md](BENCHMARKS.md)** — Complete 250-task (`750`-run, 8-track, EN+RU) live cluster benchmark + Transport v2 micro-verification.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Deep dive into token-aligned KV projection, `q8_0` Hadamard rotation, `qwen4exp` DSA `k-pool` invalidation, and 2-slot prefix caching.
- **[ROADMAP.md](ROADMAP.md)** — Transparent audit of every failure mode & bottleneck plus our v2 engineering plan.

## Citation

```bibtex
@misc{precogkv2026,
  title  = {PreCogKV 1.0: Precognitive KV-Cache Injection and Latent Prefill Teleportation for llama.cpp},
  year   = {2026},
  url    = {https://github.com/b-ostrov/precog-kv-llama}
}

@article{swarmtelepathy2026,
  title   = {Swarm Telepathy},
  journal = {arXiv preprint arXiv:2610.15095},
  year    = {2026}
}

@inproceedings{fu2025c2c,
  title     = {Cache-to-Cache: Direct Semantic Communication Between Large Language Models},
  author    = {Fu, Tianyu and Min, Zihan and Zhang, Hanling and Yan, Jichao and Dai, Guohao and Ouyang, Wanli and Wang, Yu},
  booktitle = {ICLR},
  year      = {2026},
  eprint    = {2510.03215}
}
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
