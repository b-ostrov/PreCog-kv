---
name: precog-kv
description: >-
  Complete operational runbook, architecture reference, training/evaluation methodology,
  and research roadmap for the PreCogKV project (cross-model KV teleportation Mapper,
  conditional decision Projector, On-Spark GB10 CUDA daemon, and llama.cpp cluster integration
  for Qwen3.8 / Qwen4 + Perplexity Decider v1.2 / v1.3). Activate whenever working on
  PreCogKV code, weights, benchmarks, llama.cpp SWAT/router patches, M3/M2/Spark cluster
  services, Mapper/Projector training, or comparing PreCogKV with cross-model KV literature.
---

# PreCogKV Project Skill

PreCogKV accelerates multi-step tool-calling LLM agents by coupling a small **Decider** model
with a large **Main** model through two learned latent bridges:

1. **PreCogKV Projector** — injects a conditional decision representation (tool choice +
   reasoning effort + confidence) into Main's KV/hidden interface, eliminating wasted thinking
   tokens before tool calls and direct answers.
2. **PreCogKV Mapper** — translates Decider's prefill states of long tool outputs directly
   into Main's native cache space (including hybrid **GDN recurrent states** + **QSA sparse
   indexer `k_idx`** + **RoPE KV**) on DGX Spark GB10 CUDA (`~4–6 ms` pack, `1,150 MB/s`
   transport) with turn-level safe routing (`mapped` vs `native` fallback).

## Canonical Model Pairings (NEVER Cross-Wire)

| Track | Main Model(s) | Paired Decider | M3 UI Bridge | Spark CUDA Daemons |
| :--- | :--- | :--- | :--- | :--- |
| **PreCogKV v2** | `qwen3.8-flash-next-split-mtp`, `qwen3.8-flash-next-split` | `pplx-decider-flash-spark` (**v1.2**) | `:18096` (`m3-precogkv-uibridge`) | Decider `:18092`, Mapper `:18098` (`slot=v2`) |
| **PreCogKV v3** | `qwen4-35b-a3b-mtp`, `qwen4-35b-a3b-split-mtp` | `pplx-decider-flash-v1.3` (**v1.3**) | `:18097` (`m3-precogkv-v3-uibridge`) | Decider `:18093`, Mapper `:18098` (`slot=v3`) |

> **Strict rule:** `qwen4*` must ONLY hit Decider `v1.3`; `qwen3.8*` must ONLY hit Decider `v1.2`.
> Enforced in both `swat_live/.authorization.json` (`ui_routes` + `ui_deciders`) and
> `llama.cpp-v060/tools/server/server-models.cpp` (`ordered_deciders`).

## Key Repositories & Paths

- **PreCogKV repo (Mac Studio M2):** `/Users/macstudio/Documents/c2c-projector/release/precog-kv-llama`
- **Patched `llama.cpp` source (Mac Studio M2):** `/Users/macstudio/llama.cpp-v060` (build: `build-rdma-macos`)
- **Cluster Hub (Mac Studio M3, SSH `mu3` / `192.168.234.2`):**
  - Hub API & Web UI: `http://192.168.234.2:8090`
  - Binaries & libs: `/Users/mu3-denis/llama-rpc/` (`llama-server`, `libllama-server-impl.dylib`, `libllama-common.0.6.0.dylib`)
  - Cluster config & SWAT auth: `/Users/mu3-denis/llama-cluster/` (`swat_live/.authorization.json`, `cluster-models-user-overrides.ini`)
  - Deployed PreCogKV runtime: `/Users/mu3-denis/precog-kv/precog-kv-llama`
- **DGX Spark GB10 (SSH `denis-local@192.168.100.2`):**
  - Persistent `systemd --user` services: `precog-decider-v12.service` (`:18092`), `precog-decider-v13.service` (`:18093`), `precog-spark-mapper.service` (`:18098`), plus `llama-rpc-rdma.service`, `ace-node.service`, `ace-serve.service`.

## Standard Workflows (Read References Before Executing)

Choose the reference doc matching your task:

1. **Cluster ops, `llama.cpp` patching, deploying bridges/dylibs, debugging HTTP 500 / Jinja / Decider routing:**
   → Read [references/cluster-and-deploy.md](./references/cluster-and-deploy.md)
2. **Training/improving Mapper & Projector, DGX Spark GB10 UMA safety, WebVoyager & Exact-ID benchmarks:**
   → Read [references/training-and-eval.md](./references/training-and-eval.md)
3. **Comparing against literature (SwaT, Siyi Chen, CacheBridge, Residual Steering, IntentKV), R&D backlog (v3.5/v4), and academic outreach:**
   → Read [references/research-landscape.md](./references/research-landscape.md)

## Non-Negotiable Engineering Rules

1. **DGX Spark 121 GiB UMA Safety:** Before ANY GPU training/distillation/ablation on Spark, unload `:8090` models, stop `llama-rpc-rdma.service ace-node.service ace-serve.service`, verify `>= 105 GiB` free UMA, stream 1 doc at a time (`del` + `gc.collect()` + `torch.cuda.empty_cache()`), and restore services afterward.
2. **Never optimize solely for one benchmark:** All speed/quality improvements belong in the PreCogKV runtime, On-Spark mapper, or `llama.cpp` engine — never hardcoded per-site or per-task hacks.
3. **Always verify live after deploying:**
   - Check `/models` shows all 4 default models `loaded`.
   - Check both bridge health endpoints (`:18096/health`, `:18097/health`) return `main.ok=true` and `decider.ok=true`.
   - Verify strict `v1.2`/`v1.3` isolation (zero cross-hits in `cluster-m3-llama-hub.log` and Spark `journalctl`).
   - Do not run heavy local `ffmpeg` on M2 concurrently with 122B Split-MTP inference.
4. **Honest wall-clock reporting:** Measure end-to-end wall-clock latency (including KV mapping, network transport, and prefix-reuse native baseline) — never substitute estimated FLOPs for real serving latency.
5. **Visual defaults:** Static charts use Classic MATLAB style (`#F0F0F0` canvas, `#FFFFFF` boxed axes, inward ticks, `lines` palette); animated pipeline GIFs use pure B&W 5px dot-lattice with Desk-Buddy robots (`scripts/compose_sculpted_lattice.py`).
