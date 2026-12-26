---
name: precog-kv-training
description: >-
  Production engineering skill and paper-backed training playbook for building, distilling,
  debugging, exporting, and evaluating PreCogKV Cross-Model KV Mappers (NativeMapperV3) and
  Conditional Steering Projectors for any (Sender/Decider, Receiver/Main) LLM pair across
  llama.cpp, TensorFold (PCKV v1), vLLM/SGLang, and Apple Silicon ANE sidecars. Activate when
  training or fine-tuning a PreCogKV Mapper or Projector, adapting PreCogKV to a new model
  family (Dense GQA, Hybrid GDN+QSA, MLA+DSA, or cross-tokenizer), diagnosing exact-ID or
  cross-row binding failures, exporting CoreML ANE models, or designing honest KV benchmarks.
---

# PreCogKV Training & Adaptation Skill

Use this skill to train a high-accuracy **PreCogKV Steering Projector** and **Cross-Model KV Mapper (`NativeMapperV3`)** for any `(Small Sender / Decider, Large Receiver / Main)` pair without falling into the classic KV-distillation failure modes (RoPE leakage, norm shrinkage, background norm inflation on OOD, cross-row entity swaps, BPE space-prefix skew, or OOM on 80–128 GB GPUs / Unified Memory).

## 1. Non-Negotiable Engineering Invariants

1. **Validate a bit-exact cache round trip BEFORE training:** Never train a Mapper until an exact `capture -> splice` round trip through your target engine (`llama.cpp` SWAT or TensorFold `PCKV v1`) produces `EXACT_BIT_MATCH=True` on both dense and sparse prompts.
2. **Predict strictly Pre-RoPE (and pre-Hadamard / pre-quantization):** RoPE is a deterministic orthogonal rotation. Forcing a Mapper to learn $\cos(m\theta)$ destroys capacity and breaks whenever the injection offset `begin` shifts.
3. **Never hardcode GQA ratios or sequence lengths:**
   - Always compute `gqa = q_nat.shape[2] // k_pred.shape[2]` dynamically (e.g., `12` for `24/2`, `16` for `32/2`).
   - Always slice `h8[:, :ins]` and `main_emb[:, :ins]` before calling bidirectional `NativeMapperV3` so bidirectional RoPE length matches Stage 1 identically.
   - When stripping RoPE via `unapply_rope_k(...)`, slice `[0]` and assert `k_ora.shape == (ins, n_attn_layers, n_kv_heads, head_dim)`.
4. **Never train on closed prefix/schema lists:** Always use procedural domain randomization (fresh disjoint prefixes, random field names, multi-format JSON/CSV/YAML/MD/logfmt) with **0% prefix overlap** between train and held-out OOD validation.
5. **Never inflate background norms uniformly:** Removing MSE and driving `K_nr / I_nr -> 0.998` across *all* tokens boosts in-distribution dry validation while hurting unseen OOD (`background rows` drown rare unseen flags in Top-K sparse attention). Always gate checkpoint selection on **live zero-overlap unseen OOD + 1-char decoy tests**, never dry-val alone.
6. **Stream 1 document at a time:** Persist only needed tensors per document and immediately `del` + `gc.collect()` + `torch.cuda.empty_cache()` (never buffer multiple documents' recurrent states or full KV caches in RAM).
7. **Always benchmark honestly:** Compare against a **warm prefix-reusing native baseline** and report **end-to-end wall-clock latency** (Sender + Mapper + transfer + injection + Receiver decode), never estimated FLOPs.

## 2. Model-Pair Adaptation Matrix

Identify the Receiver cache geometry and tokenizer relationship first:

| Receiver Family | Examples | Pre-RoPE Mapped Targets | Special Handling |
| :--- | :--- | :--- | :--- |
| **Dense GQA** | Qwen3, Llama-3/4, Mistral, Gemma | `K`, `V` on all layers | Simplest baseline; optionally use `Head-Local` subsets (*CacheBridge*). |
| **Hybrid Linear/GDN + Sparse Attention (QSA)** | Qwen3.8-Flash-Next, Qwen4-35B-A3B | `K`, `V`, `k_idx` on full-attention QSA layers only | Never transfer giant GDN state matrices; learn per-`(layer, head)` retention gate $\gamma \in (0,1)^{L_{\text{recr}} \times H_v}$ (`~4–9 KB`) + optional native `tail` replay (`0–256` tok). |
| **MLA + Dynamic Sparse Attention (DSA)** | DeepSeek-V3/R1, GLM-5, Hydra | Low-rank latent `c_KV` + decoupled RoPE key `k_R` (+ indexer keys if sparse) | ~10–20× smaller wire payload than uncompressed K/V; pair linear layers with learned $\gamma$. |
| **Cross-Tokenizer Pair** | e.g., Gemma Sender → Qwen/GLM Receiver | Same Receiver targets at Receiver token positions | Replace 1:1 subsequence alignment with *SwaT* Sec. 3.2 midpoint-RoPE cross-attention (Receiver embeddings as `Q`, Sender states as `K/V`). |

**Sender selection rule:** Pick a fast `1.5B–4B` dense (or `2B–4B` active MoE) model that is `5×–15×` cheaper to prefill than Receiver, and tap **8 uniformly spaced layers** (e.g. `[3, 7, 11, 15, 19, 23, 27, 31]` on a 32L Sender) so early layers carry exact lexical characters and deep layers carry semantics.

## 3. End-to-End Execution Pipeline & Exit Gates

Follow these stages in order; do not advance past a stage until its gate passes:

| Stage | Goal | Key Recipe | Mandatory Exit Gate |
| :--- | :--- | :--- | :--- |
| **Stage 0** | Teacher extraction & cache contract | Fixed `n_batch`, pre-RoPE `(K, V, k_idx, q_nat)` + 8-layer Sender `h8`, stream 1 doc at a time, compute per-`(layer, head)` `mean/std`. | Engine round-trip `EXACT_BIT_MATCH=True` on dense + sparse prompts; `0` NaN/Inf. |
| **Projector S1** | `TokenKVBase` (lexical grounding) | 4L bidirectional Transformer (`d=1024`) + linear `E_main` skip on `2,400+` random 16-token sequences (`Cosine + Smooth-L1`). Freeze permanently. | Held-out per-layer KV cosine `>= 0.99`. |
| **Projector S2** | `OverrideHead` (conditional steering) | Zero-init gates/residuals, **50% counterfactuals**, non-lexical neutral slots + smooth margin suppression loss when `is_tool = 0`. | `>= 98%` routing on unseen tools & counterfactuals; **`0`** lexical phrase leaks. |
| **Mapper S1** | `NativeMapperV3` + `LLA` distillation | 6L `ConvBiRoPEBlock` + `main_emb` skip highways (`k_skip/v_skip/idx_skip`); 20 epochs needle-weighted KV + span contrastive + **Layer-Local Attention (`LLA`)** over cached `q_nat`. | `VAL LLA_cos >= 0.975`, `K_cos >= 0.82`, `Idx_cos >= 0.89`. |
| **Mapper S2** | Frozen-Receiver E2E (`SimPO + DecoyUL + QAT`) | Frozen Receiver (`BF16/FP8/NVFP4`), Top-64 native-oracle Logit-KL, targeted 1-char decoy Unlikelihood (`8×` diff-token boost), analytical `SimPO` margin, exact serving KV QAT (e.g., `Q8_0` Walsh-Hadamard STE), procedural 0%-overlap data + anchor replay. | Held-out `EXACT_VAL` + anchor split regression = `0`; **live zero-overlap 1-char decoy + OOD >= 90%**. |
| **ANE Export** *(optional)* | Single-Mac zero-GPU sidecar | Static power-of-two shapes, Split-Fast cached `TokenKVBase`, `C=16` Euler-Product GDN + `P^2 = P @ (I + P) - P`, `IOSurface` + 4 KiB seqlock. | `MLComputePlan --strict-ane`: `0` GPU / `0` CPU ops; live Metal ABBA slowdown **`< 2%`**. |

## 4. Deep Reference Playbooks (Read On Demand)

Load only the reference needed for your current step:

- **KV Mapper Architecture, Losses, Procedural Data & 6-Way Ablation Debugging:**
  → Read [references/mapper-training.md](references/mapper-training.md)
- **Non-Lexical Steering Projector Training & 100%-ANE CoreML Export:**
  → Read [references/projector-and-ane.md](references/projector-and-ane.md)
- **GPU / Unified Memory Hygiene, Quantized Serving QAT & Honest Evaluation Protocol:**
  → Read [references/memory-and-eval.md](references/memory-and-eval.md)

## 5. Key Codebase Anchors

- Reference runtime models (`PremonitionProjectorV21`, `NativeMapperV3`, `load_precog_bundle`): `precog_kv/models.py`
- RoPE / Walsh-Hadamard / subsequence alignment math: `precog_kv/kv_math.py`
- CUDA KV teleportation daemon (`/v1/teleport_kv` for `llama.cpp`, `/v1/teleport_pckv` for TensorFold): `precog_kv/spark_mapper_daemon.py`
- TensorFold OpenAI bridge (`spark` two-box + `ane` single-Mac): `precog_kv/tensorfold_bridge.py`
- Apple Silicon ANE exporters, Swift `ane_bridge`, and Exact-ID guard: `ane_sidecar/`
