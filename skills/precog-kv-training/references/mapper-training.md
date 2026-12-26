# KV Mapper Training Playbook (`NativeMapperV3` + `LLA` + `SimPO/QAT`)

Complete architecture, loss specification, procedural anti-skew data rules, and causal debugging workflow for training a production cross-model KV Mapper.

---

## 1. Scientific Foundations

| Mechanism | Reference | Role in PreCogKV |
| :--- | :--- | :--- |
| Direct KV Communication | *Cache-to-Cache (`C2C`)* ([arXiv:2510.03215](https://arxiv.org/abs/2510.03215)) | Project small-model states directly into receiver KV space. |
| RoPE-Free Space & RMS Calibration | *Swarm Telepathy (`SwaT`)* ([arXiv:2610.15095](https://arxiv.org/abs/2610.15095)) | Predict strictly pre-RoPE; apply per-`(layer, head)` RMS calibration before restoring receiver RoPE; use char-span midpoint RoPE cross-attention for cross-tokenizer pairs. |
| Aware / Unaware Mixture | *See What I See, Know What I Think* ([arXiv:2606.13594](https://arxiv.org/abs/2606.13594)) | Stage-1 feature reconstruction → Stage-2 generation on a mix of context-unaware (mapped KV only) and multi-turn context-aware prompts. |
| Attention-Sensitive Weighting | *CacheBridge* ([arXiv:2609.00891](https://arxiv.org/abs/2609.00891)) | Weight per-token K/V loss by receiver causal attention sensitivity (`Attn-Repair`) so rare IDs/numbers outweigh boilerplate. |
| Top-K Native-Oracle Logit KL | *KV-Lingo* ([arXiv:2609.32610](https://arxiv.org/abs/2609.32610)), *DistillCache* ([arXiv:2608.08878](https://arxiv.org/abs/2608.08878)) | Distill receiver Top-64 native logits instead of pure KV MSE to prevent attention stealing and catastrophic forgetting. |
| Full-Record Bidirectional Binding | *Feng & Steinhardt* ([arXiv:2310.17191](https://arxiv.org/abs/2310.17191)) | Boost the **entire `{...}` record span** (not just the answer substring) and use **full bidirectional blocks** so end-of-row flags bind backward to start-of-row IDs. |
| Hard-Negative & Decoy Unlikelihood | *Welleck et al.* ([arXiv:1908.04319](https://arxiv.org/abs/1908.04319)) | Penalize $-\log(1 - p(v_{\text{wrong}}))$ on top-1 wrong logits and targeted 1-char decoy trap tokens (`8×` weight on exact diff positions, zero extra VRAM). |
| Analytical Sequence Margin | *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)) | Contrast $\log P(\text{gold})$ vs $\log P(\text{hardest 1-char decoy})$ through frozen Receiver; run decoy backward only when margin is threatened. |
| Rotated KV QAT | *QuaRot* ([arXiv:2404.00456](https://arxiv.org/abs/2404.00456)) | Straight-Through Estimator (STE) matching exact serving KV quantization (e.g., Walsh-Hadamard `Q8_0` in `llama.cpp` or FP8 in vLLM). |
| Checkpoint Blending | *Model Soups* ([arXiv:2203.05482](https://arxiv.org/abs/2203.05482)) | Blend complementary fine-tuned basins (`0.5 * ckpt_A + 0.5 * ckpt_B`) as warm-start or final model at zero inference cost. |

---

## 2. Recommended Architecture: `NativeMapperV3` (`precog_kv/models.py`)

Legacy causal-trunk mappers (`12` causal blocks without direct receiver embedding skips) hit an empirical ceiling around `K_cos ≈ 0.68`, `Idx_cos ≈ 0.72` because end-of-row flags cannot propagate backward inside the trunk and 1-character BPE clusters get compressed through the small Sender. Always prefer **`NativeMapperV3`** for new model pairs:

1. **Multi-Layer Sender Tap:** Per-layer `LayerNorm` + `Linear(dec_dim -> d_model)` + learned `softmax(layer_mix)` across **8 ascending Sender layers** (e.g. `[3, 7, 11, 15, 19, 23, 27, 31]`, raw FP16 `h8`).
2. **Direct Receiver Embedding Copy-Highways:** Inject Receiver `main_token_embd * s_emb` both at trunk input **and** via direct linear residual skips (`k_skip`, `v_skip`, `idx_skip`) so arbitrary verbatim 1-character BPE clusters bypass Sender compression.
3. **6 Full-Bidirectional `ConvBiRoPEBlock` Layers (`d = 1024`, `16` heads):** Each block combines a gated depthwise `Conv1d(k=5)` (sharp local character/delimiter binding), bidirectional 1D-RoPE SDPA (forward + backward cross-row binding), and SwiGLU FFN.
   - *Empirical lesson:* `6` layers (`~158M` params, `317 MB` BF16) generalized **better** on live zero-overlap OOD (`41/44 = 93.2%`) than `8` layers (`187M`, `40/44`) despite lower dry-val loss—keep the trunk compact.
4. **Hybrid Recurrent Gate:** For hybrid GDN/linear-attention Receivers, include a learned per-`(layer, head)` sigmoid decay vector `gamma_logit[N_recr, H_v]` (`~4–9 KB`) so giant recurrent state matrices never cross the network.

---

## 3. Stage 0: Deterministic Pre-RoPE Teacher Extraction

1. Pin exact Sender/Receiver weights, tokenizer, chat template, and fixed `n_batch` / `n_ubatch` for batch-invariant determinism.
2. Stream **1 document at a time** (`~360–400` diverse documents: `50%` procedural zero-schema, `17%` exact-ID, `17%` dense tables, `16%` general structured QA/prose).
3. Save per-document memmaps/files containing:
   - `h8`: `[T, 8, dec_dim]` FP16 unnormalized Sender states
   - `k_tgt`, `v_tgt`: pre-RoPE Receiver KV on target attention layers
   - `idx_tgt`, `idx_norm`: pre-RoPE sparse indexer keys (if Receiver uses QSA/DSA)
   - `q_nat`: `[Q, N_attn, N_q_heads, head_dim]` exact **post-RoPE** Receiver queries at answer/question boundary tokens (needed for Stage-1 `LLA`!)
   - `spans`: exact `(start, end)` token indices of the target record `{...}` and all competing decoy records
4. Compute dataset-wide per-`(layer, head)` `kv_mean / kv_std` and `idx_mean / idx_std` so high-variance attention-sink layers do not drown gradients.

---

## 4. Stage 1: Cached Feature + Layer-Local Attention (`LLA`) Distillation

Train `NativeMapperV3` for `20` epochs (`lr = 5e-4 -> 2e-5` cosine, `grad_accum = 2`, ~8 GB VRAM) over Stage-0 cached documents:

- **Needle/Decoy-Weighted KV + Indexer Loss:** Apply `10×` weight on target record spans and `6×` on competing decoy record spans (instead of uniform token loss).
- **Dense Span Contrastive Loss:** Push target record representations away from competing decoy records in both `K` and `Idx` spaces so softmax attention cannot be stolen by near-identical rows.
- **Exact Layer-Local Attention (`LLA`) Distillation (`w_lla_out = 0.60`, `w_lla_kl = 0.35`):**
  - Apply receiver RoPE to predicted `K_hat` and oracle `K_tgt`, compute exact multi-head attention against cached post-RoPE `q_nat` (`gqa = q_nat.shape[2] // k_pred.shape[2]`), and minimize both attention-output cosine/RMS-MSE and softmax attention-KL.
- **Gate to enter Stage 2:** `VAL LLA_cos >= 0.975`, `K_cos >= 0.82`, `Idx_cos >= 0.89`. Save `stage1_best.pt` permanently as your trunk anchor.

---

## 5. Stage 2: End-to-End Frozen-Receiver Distillation (`SimPO + DecoyUL + QAT`)

Freeze both Sender and Receiver (`BF16`, `FP8`, or `NVFP4`); inject mapped pre-RoPE KV at offset `ib`, apply receiver RoPE (+ exact serving KV quantization STE if serving quantized KV), replay the `tail` tokens (`0–256`) + question/answer suffix, and backpropagate through the frozen Receiver into the Mapper:

### Core Combined Objective
$$\mathcal{L} = \mathcal{L}_{\text{CE}}^{(3\times\text{ID})} + 0.55\,\mathcal{L}_{\text{KL}}^{(\text{top64},\,T=1.5,\,3\times\text{ID})} + 0.35\,\mathcal{L}_{\text{UL}}^{(3\times\text{ID})} + 0.50\,\mathcal{L}_{\text{DecoyUL}}^{(8\times\text{diff})} + 0.25\,\mathcal{L}_{\text{SimPO}} + 0.55\,\mathcal{L}_{\text{AttnRepair}} + 0.90\,\mathcal{L}_{\text{RowDiffCos}}^{(K)} + 0.50\,\mathcal{L}_{\text{IdxOra}} + 0.45\,\mathcal{L}_{\text{RowDiffCos}}^{(\text{idx})} + \lambda_{\text{anc}}\mathcal{L}_{\text{Anchor}}$$

### Six Mandatory Stage-2 Levers
1. **Top-64 Native-Oracle Logit KL (`w_kl = 0.55`, `T = 1.5`):** Clone the lightweight pre-suffix state once per document during the oracle pass, run `torch.no_grad()` over each QA suffix, and cache only `(top_idx [n_ans, 64], top_vals [n_ans, 64])` (`~12 KB`). Delivers 10× richer dark knowledge on confusing 1-char neighbors and acts as an anti-forgetting regularizer.
2. **Hard-Negative + Targeted Decoy Unlikelihood (`w_ul = 0.35`, `w_dec_ul = 0.50`):** Penalize both the top-1 wrong vocabulary token AND the exact differing token IDs from competing 1-char decoy rows with **`8×` diff-token boosting** at answer positions where gold and decoy diverge.
3. **Analytical `SimPO` Margin (`w_simpo = 0.25`, `β = 2.0`, `m = 1.0`):** Score the hardest 1-char decoy continuation through frozen Receiver only when margin is threatened, keeping extra VRAM at zero.
4. **Co-Train Sparse Indexer (`idx_head`):** Never leave `idx_head` frozen in Stage 2. Distill against native `indexer_keys` with span weighting (`8×` needle / `6×` decoy) plus indexer row-margin contrast.
5. **Exact Serving Quantization QAT (*QuaRot* STE):**
   - For `llama.cpp --cache-type-k/v q8_0` with Walsh-Hadamard: apply orthonormal `H256` (on `K`) and `H64` (on `V`) → symmetric per-32-element `Q8_0` STE → inverse Hadamard during both training and validation.
   - For pure BF16 serving (e.g., TensorFold `PCKV v1`): skip Hadamard/Q8_0 STE or validate BF16 parity directly—a `Q8_0`-trained `NativeMapperV3` also transfers directly to pure BF16 (`13/13` parity verified).
6. **Fresh Stage-2 LRs & Block Checkpointing:** Enable gradient checkpointing across all `ConvBiRoPEBlock`s; start with `lr_trunk = 3e-5`, `lr_heads = 6e-5`, `lr_gamma = 0.025`, light Stage-1 output anchor `w_anc = 0.002`, `grad_accum = 2`, 4-way balanced replay (`50%` procedural / `22%` exact / `18%` dense / `10%` general), `~200` docs (`100` updates).

---

## 6. Four Anti-Train-Serve-Skew Data Rules

1. **Zero Closed Prefix/Schema Lists:** Generate fresh random 3–5 letter prefixes (heavy on multi-BPE consonant clusters like `ZWPFG`, `SBXZT`), UUIDs, hex hashes, Cyrillic/Unicode codes, random field names, and multi-format payloads (minified JSON, pretty JSON, CSV, Markdown tables, YAML, `k=v` logfmt) with **0% prefix overlap** between train and held-out validation.
2. **Adversarial Identical-Memo 1-Char Decoys:** Place 2–4 decoys at `target - 3, target - 2, target - 1, target + 1` sharing the **exact same free-text `"note"` / `"memo"`** as the target row, differing by 1 character in ID/amount and differing only in a freshly generated unseen status/flag field. Forces exact field-value key matching instead of fuzzy prose shortcuts.
3. **Balanced `50/50` Direct vs Free-Form Prefixes + `3×` ID Token Weighting:** Mix `~50%` direct token-0 answers with `~50%` natural prose / `key: value` / JSON tool-argument formats to eliminate BPE leading-space splits (`" TH"` vs `"TH"`). Apply `3.0×` loss weight on tokens containing digits, uppercase letters, hyphens, slashes, or decimals.
4. **Deep Needles (`68–90%` depth) + Long Tier (`25%` at `8K–10.5K` tokens):** Match production document lengths so RoPE extrapolation and sparse Top-K retrieval are exercised during training.

---

## 7. Critical Post-Stage-2 Pitfall: Dry-Val vs Live-OOD Norm Calibration

- Standard `k_mse + v_mse` shrinks predicted KV norms (`K_nr ≈ 0.91`, `V_nr ≈ 0.93`), giving unmapped native tail tokens (`K_nr = 1.00`) a softmax logit advantage on very long tables.
- **Trap:** Replacing MSE with cosine-only + uniform norm inflation (`K_nr / I_nr -> 0.998` everywhere) pushes in-distribution dry validation toward `99%` of native, **but hurts unseen OOD** because loud background rows crowd out rare unseen status tokens in sparse Top-K attention.
- **Rule:** Never select a checkpoint on dry-val alone. Always validate on **live zero-overlap unseen OOD + 1-char decoy suites**. If calibrating norms post-Stage-2, boost **needle/high-entropy spans only** while keeping background `I_nr` quiet.

---

## 8. 6-Way Causal Ablation (When Accuracy Stalls)

Before guessing which layer or loss to adjust on failing examples, swap **one oracle tensor at a time** at inference:

1. `+idx_oracle` only → isolates sparse Top-K retrieval drops.
2. `+K_oracle` only → isolates key-addressing / cross-row binding swaps.
3. `+V_oracle` only → isolates verbatim character readout / `v_skip` deficits.
4. `+KV_oracle` with mapped `idx` + mapped `gamma` → proves whether `idx` and `gamma` are innocent.
5. `+gamma_oracle` only → isolates hybrid recurrent decay error.
6. Direct vs free-form prompt test → immediately exposes BPE leading-space train-serve skew.
