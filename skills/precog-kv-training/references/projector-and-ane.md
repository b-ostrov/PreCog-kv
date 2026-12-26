# Steering Projector Training & 100%-ANE Apple Silicon Export

Complete recipe for training the two-branch non-lexical Steering Projector (`TokenKVBase` + `OverrideHead`) and exporting PreCogKV models to **100% Apple Neural Engine (ANE)** with `<2%` live Metal GPU contention.

---

## 1. Two-Branch Non-Lexical Steering Projector (`PremonitionProjectorV21`)

The Projector writes $K = 16$ temporary virtual KV (+ indexer) slots into Receiver's full-attention layers to steer tool choice and reasoning depth **without injecting text instructions** and **without mutating recurrent/GDN layers** (`recurrent = false`).

> **Why two branches?** Learning 16 blind query vectors from cross-entropy alone collapses to ~47% on unseen tools because 16 vectors cannot memorize a 150k-token vocabulary. Separating lexical grounding (`TokenKVBase`) from conditional steering (`OverrideHead`) yields **100% zero-shot generalization** to brand-new tool names.

### Stage 1: Distill `TokenKVBase` (Train Once, Freeze Forever)
- **Input:** Receiver scaled token embeddings $E_{\text{main}}[\text{slot\_ids}] \cdot s_{\text{emb}}$ for 16 slot tokens + `valid_mask`:
  - `is_tool = 1`: exact receiver token IDs of the tool-call opening (e.g., `<tool_call>\n<function={tool_name}>\n`).
  - `is_tool = 0`: **non-lexical** neutral tokens (e.g., `\n` with `valid_mask = [1, 1, 1, 1, 0, ..., 0]`). **Never** inject English control strings like `ANSWER_DIRECTLY`, or they will leak into user answers.
- **Architecture:** 4-layer Bidirectional Transformer (`d = 1024`) + direct linear projection from $E_{\text{main}}$ to pre-RoPE `K`, `V` (+ `k_idx` if sparse).
- **Data & Loss:** `2,400+` random 16-token vocabulary sequences distilled against Receiver's true pre-RoPE KV (+ indexer) with `Cosine + Smooth-L1`.
- **Freeze `TokenKVBase` permanently** after Stage 1.

### Stage 2: Train `OverrideHead` (Conditional Override + Suppression)
- **Input:** `(h_base, dec_h_last, scalars=[is_tool, conf, margin, suppress], valid_mask)`.
- **Initialization:** Zero-initialize additive residuals $(\Delta K, \Delta V, \Delta I)$ and initialize multiplicative gates $(g_k, g_v, g_i) = 1 + \alpha\tanh(\cdot)$ at identity (`1.0`).
- **Two mandatory training ingredients:**
  1. **50% Counterfactual Pairs:** In half of all training steps, feed a `dec_h_last` targeting a *different* tool or `no_tool` even when the prompt suggests otherwise. This forces the Receiver to obey the latent KV intervention.
  2. **Non-Lexical Suppression Loss:** When `is_tool = 0`, apply a smooth margin loss:
     $$\mathcal{L}_{\text{supp}} = \log\!\left(1 + \text{softplus}(\ell_{\text{tool\_start}} - \ell_{\text{text\_start}} + m)\right)$$
     so the Receiver answers directly with **0 lexical leakage**.
- **Calibration Gate:** Evaluate on `(in-domain tools, counterfactual overrides, unseen zero-shot tool names, direct answers)`. Require `>= 98%` routing accuracy and `0` leaked control phrases. Use $\log P(\text{<tool\_call>})$ (*Yuqi Chen et al.*, [arXiv:2608.25198](https://arxiv.org/abs/2608.25198)) as a cheap 1-pass proxy to calibrate runtime `p_none` thresholds.

---

## 2. Exporting PreCogKV to 100% Apple Silicon Neural Engine (ANE)

On Apple Silicon Mac Studios serving large models on Metal, the Neural Engine sits 100% idle while the GPU is memory-bandwidth pinned on decode. Follow these verified CoreML rules (`ane_sidecar/`) to guarantee **0 GPU and 0 CPU compute fallbacks**:

### Rule 1: Split-Fast `TokenKVBase` Caching (Hits 12–48 MB ANE SRAM Sweet Spot)
- `TokenKVBase` accounts for `77–78%` of Projector weights and depends **only** on discrete tool-name token IDs.
- Precompute and cache `(h_base, kb, vb, ib)` per tool name (`~500 KB` each) once at startup; export **only `OverrideHead`** to CoreML W8A16 (`26.6–28.4 MB`).
- Verified latency: **`0.735 ms` p50** (M3 Ultra) / **`0.881 ms` p50** (M2 Ultra), `99/99` ANE ops, FP32 cosine `0.9991–0.9999`.

### Rule 2: Strictly Static Power-of-Two Shapes
- Pad all sequence inputs to fixed static buckets (e.g., `T = 256` for Gatekeeper, `T = 512` for chunked Mapper) with explicit `valid_1d` and `attn_bias` (`0.0` / `-10000.0`) masks. Dynamic shapes trigger CoreML recompilation or CPU/GPU fallback.

### Rule 3: Exact Zero-Loop Gated DeltaNet on ANE (for 32L Deciders)
Apple's ANE compiler rejects dynamic `while` loops and certain 5D/large-dim0 tensor contractions. When porting `GatedDeltaNet` linear-attention layers (`ane_sidecar/export_decider_ane.py`):
1. **Zero-loop `C = 16` Euler-Product triangular inversion:** Replace sequential forward substitution for $(I + M)^{-1}$ (where $M$ is strictly lower-triangular $16 \times 16$) with the exact 4-step matrix product:
   $$(I + M)^{-1} = (I - M)(I + M^2)(I + M^4)(I + M^8)$$
   Exact to machine precision (`max_abs_err = 2.61e-8` in FP32, `cos = 0.99999` in FP16) with zero loops!
2. **Avoid ANE `P @ P` self-matmul rejection:** Express $P^2$ as `P @ (I + P) - P` (or distinct input views) so the ANE graph compiler never falls back to CPU/GPU.
3. **Pipeline into 4-layer `.mlpackage` stages (`8 × 4L` for 32L models, INT8 W8A16):** Keeps each compiled stage cleanly inside ANE compilation limits (`21,047 / 21,047` ANE ops, `0` fallbacks).

### Rule 4: Zero-Copy `IOSurface` + 4 KiB Atomic Seqlock + Native Swift Runner
- Respect `IOSurfaceGetBytesPerRow` stride alignment explicitly—never assume tightly packed contiguous rows (odd widths like `13` silently corrupt heads if stride is ignored).
- Publish outputs through a 4 KiB page-aligned atomic seqlock (`ane_sidecar/seqlock.h`) so Metal decode loops never stall on a command-buffer fence.
- Serve the multi-stage ANE Decider directly from native Swift (`ane_sidecar/ane_bridge.swift`, `decider-pipe` mode) with **single-pass multi-readout** (evaluating `reasoning` + `action` in one `~273 ms` ANE pass, zero `coremltools` or `torch` runtime dependency).

### Rule 5: Mandatory Verification Gates
1. **Strict op placement:** Run `ane_bridge inspect <model.mlpackage> --strict-ane` — fail if `gpu_ops > 0` or `cpu_ops > 0`.
2. **0-flip parity:** Compare ANE logits/choices against reference GPU Decider (`0` routing flips).
3. **Honest ABBA GPU contention (`OFF -> ON -> ON -> OFF`):** Pin Metal GPU on live receiver decode (`llama.cpp` or TensorFold) while continuously hammering the ANE sidecar; require **`< 2%` decode/TTFT delta** (canceling thermal drift via ABBA ordering).
