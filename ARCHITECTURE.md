# PreCogKV architecture

PreCogKV uses direct KV-cache communication between a small **Sender** (the Decider) and a larger **Receiver** (the Main model). The Projector writes a small virtual attention block for steering. The Mapper predicts cache rows for eligible long inputs. The gate and runtime can choose native execution or a calibrated reasoning budget where it serves the task better.

The diagram and figures below describe the **original Qwen3.8 implementation** with `pplx-decider-flash-v1.2` and patched llama.cpp. Later bundles change the attention geometry, recurrent-state policy, and transport. See the [release matrix](CHANGELOG.md) for shipped versions, the [integration guide](docs/engine-integration.md) for the shared engine contract, and [model adaptation](docs/model-adaptation.md) for other architectures.

```
┌────────────────────────────────────────────────────────────────────────────┐
│  User Turn / Tool Return                                                   │
└─────────────────────────┬──────────────────────────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  1. Sender / Decider (pplx-decider-flash-v1.2 · 4B non-causal)             │
│     • Single forward pass -> {action, confidence, margin, reasoning}       │
│     • Also exposes layer-31 hidden state (H-31) / 8-layer states           │
└──────────────┬────────────────────────────────────────┬────────────────────┘
               │                                        │
   [Tool call OR short/prose turn]        [Large structured tool payload ≥512 tok]
               │                                        │
               ▼                                        ▼
┌───────────────────────────────────┐    ┌───────────────────────────────────┐
│  2A. Reasoning-Aware Policy       │    │  2B. Deterministic Format Gate    │
│   • high/medium reasoning ->      │    │   • JSON / truncated JSON / CSV / │
│     respect Main thinking budget  │    │     SQL / MD tables / logs -> MAP │
│   • confident fast path ->        │    │   • Natural prose -> BYPASS (100%)│
│     PreCogKV Projector (think=0)  │    └─────────────────┬─────────────────┘
└──────────────┬────────────────────┘                      │ MAP
               │                                           ▼
               ▼                            ┌────────────────────────────────┐
┌───────────────────────────────────┐       │  3B. Structured KV Mapper      │
│  3A. Steering Projector (1.0)     │       │   • 0 GB kNN (pure parametric) │
│   • K=16 token-aligned QSA slots  │       │   • Causal trunk + KHead/VHead │
│   • Branch 1: TokenKVBase (frozen)│       │   • Predicts 12 QSA K/V/Idx    │
│   • Branch 2: OverrideHead        │       │   • Generic GDN R/S + tail=256 │
│   • ZERO text directive           │       │   • Skips 85-95% of Main       │
│   • ZERO GDN layer mutation       │       │     prefill!                   │
│   • Transport v2: 0 disk files    │       │   • Transport v2: packed fp16  │
└──────────────┬────────────────────┘       └──────────────┬─────────────────┘
               │                                           │
               └─────────────────────┬─────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  4. llama.cpp Receiver / Main (Qwen3.8-Flash-Next · Q4_K_XL · q8_0 KV)     │
│     • 2-slot prefix_cache (pinned system+tools + rolling multi-turn)       │
│     • insert_rows() writes K/V/Indexer into 12 QSA layers (3,7,...,47)     │
│     • mark_idx_stale(0, begin) refreshes DSA k-pool sparse attention       │
│     • Suffix replay + generation                                           │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Steering Projector 1.0 (Token-Aligned Two-Branch KV Writer)

Earlier single-bottleneck query projectors collapsed to frequent training tools (`~47%` accuracy) because 16 blind learned queries cannot represent an open 248k-token vocabulary from sparse next-token cross-entropy alone.

**PreCogKV 1.0 Steering Projector** solves zero-shot generalization via a **two-branch token-aligned design**:

1. **1-to-1 Token Alignment (`K = 16` virtual slots):**
   - For tool calls (`is_tool = 1`), the 16 virtual slots are aligned to the exact Main tokenizer IDs of `<tool_call>\n<function={tool_name}>\n` (padded with `\n`).
   - For direct answers (`is_tool = 0`), they align to the `no_tool` suppression pattern.
2. **Branch 1 — `TokenKVBase` (`102.6M` params, frozen during Stage 2):**
   - Takes `main_emb[slot_ids] * 16.0` (`[B, 16, 2560]`) + `valid_mask` through a 4-layer bidirectional transformer (`d=1024`) **plus a direct linear skip connection** (`2560 → 12 × 2 × 256` K/V + `12 × 128` Indexer).
   - Distilled directly against Main's true 12-layer pre-RoPE K/V/Indexer tensors on 2,400 × 16 random identifier sequences sampled from 38,677 vocabulary pieces (`K_cos = 0.9245`, `V_cos = 0.8624`).
   - Frozen in Stage 2 to preserve the pretrained token-to-cache mapping. Generalization is evaluated with held-out tool names.
3. **Branch 2 — `OverrideHead` (`28.2M` params):**
   - Conditioned on `(h_base, dec_h31, scalars, valid_mask)`, predicts zero-initialized per-slot, per-layer, per-head multiplicative gains `g_k, g_v, g_i ∈ [1 - 3, 1 + 3]` and additive steering residuals `dK, dV, dIdx`.
   - Trained end-to-end with deconfounded `dec_vec` on counterfactuals and smooth `log1p(softplus(...))` margin loss for `no_tool_cf` suppression.
   - Leaves all 36 Gated DeltaNet (GDN) recurrent layers **100% untouched** (`recurrent=false`).
   - Verified at **`342/343 (99.71%)`** on real Mac `llama-server Q4_K_XL` (`q8_0` KV, `~27 ms` MPS), including **`12/12 (100%)`** zero-shot unseen counterfactual overrides.

---

## 2. Format Gate + Structured KV Mapper 1.0 (`0 GB` kNN)

Long tool outputs (JSON flight/route responses, SQL dumps, CSV reports, server logs, Markdown tables) dominate agentic prefill cost (`2,000–12,000` tokens).

- **Deterministic Format Gate (`< 0.1 ms` CPU):** Separates structured payloads (`≥ 512` tokens) from free-text prose with **`158/158 (100.0%)`** unseen OOD accuracy (`118/118` structured → `MAP`, `40/40` prose → `BYPASS`).
- **Structured KV Mapper (`0 GB` kNN):**
  - Extracts 8 hidden layers from the 4B non-causal Decider (`[3, 7, 11, 15, 19, 23, 27, 31]`) via `fp16` Transport v2.
  - Runs the causal transformer trunk + bidirectional residual heads (`KHead` & `VHead`) conditioned on raw 8-layer Decider states and Main's token embeddings (`token_embd.weight`).
  - Applies exact partial Neox RoPE (`θ = 1e7`, dims `0..63`) and orthonormal Walsh-Hadamard `q8_0` cache rotation (`K: 256`, `V: 64`).
  - Injects `N - 256` tokens directly into Main's 12 QSA layers, seeds the 36 GDN layers with generic `(R, S_mean)`, and replays only the final **`tail = 256`** tokens natively through Main.
  - Verified at **`478/479 (99.79%)`** on real Mac `Q4_K_XL` (`118/118 = 100%` across 12 unseen EN+RU structured domains + `360/361 = 99.72%` JSON).

---

## 3. Critical `llama.cpp` Engine Mechanics Discovered & Fixed

1. **Sparse-Attention Indexer Stale Invalidation (`qwen4exp` DSA `k-pool`):**
   - `Qwen3.8-Flash-Next` activates `k-pool` sparse attention (`top_k`) above `2,048` tokens.
   - `insert_rows()` must call `hi->mark_idx_stale(0, begin)` on `llama_memory_hybrid_idx` (not just the legacy GLM-5 `set_kpool_dirty()` flag) so `qwen4exp` re-pools the newly inserted block from `k_raw` (`< 0.1 ms`). Without this, inserted Projector slots are dropped from `top_k` on long prompts (`0/8 → 4/4 = 100%` instant fix).
2. **2-Slot `pinned + rolling` Prefix Cache Inside `do_insert()`:**
   - `pinned` caches the shared system+tools boundary (`prefix_at`, e.g. `13,772` tokens across 43 MCP tools) in RAM.
   - `rolling` snapshots the exact real conversation prefix up to `ib` (strictly *before* virtual slot insertion, preventing any virtual-slot leakage into subsequent turns) so multi-turn agent chains restore all prior turns in `~15 ms`.
3. **Transport v2 (Persistent `llama_context` Pool + Inline/Packed `fp16` IPC):**
   - Reuses a persistent `llama_context` keyed by `(model, n_ctx, n_batch, n_outputs_max, has_hook)` via `llama_memory_clear(mem, true)` (`~2–8 ms` vs `~30–130 ms` context re-allocation).
   - Projector turns use `last_token_only: true` (`10 KB` inline base64 `H-31`) + `inline_b64` `fp16` KV payload (**0 disk files**, remote-HTTP friendly).
   - Mapper turns use `dtype: "f16"` feature dumps + 2 packed `fp16` files (`raw_packed.f16` + `raw_recr.f16`) instead of 108 separate `.f32` files (`1.8×` faster KV insert, zero accuracy loss).
4. **16K Feature Capture for Decider:**
   - Raised `op == "features"` prompt limit from `8,192 → 16,384` to match `pplx-decider-flash-v1.2`'s `c = 16384`, enabling live mapping of `8k–15k` token JSON tool outputs (e.g., `get_route`, `search_avia`).
