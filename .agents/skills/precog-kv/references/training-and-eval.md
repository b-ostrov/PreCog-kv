# PreCogKV Training, Runtime Architecture & Evaluation Guide

## 1. Current Production Architecture (`v1.3.0`)

- **PreCogKV Projector**: Maps Decider's decision hidden state into Main's conditional KV slots (16 slots + H-31 alignment) to steer tool selection & reasoning depth without wasting Main think tokens.
- **PreCogKV Mapper (On-Spark GB10 CUDA)**:
  - Runs in `precog_kv/spark_mapper_daemon.py` (`:18098`) holding both `v3` (`Qwen4-35B`) and `v2` (`Qwen3.8-122B`) weights hot in GPU memory.
  - Uses pre-allocated `pin_memory=True` UMA staging + zero-copy `memoryview` serialization (`pack 882 ms -> 4–6 ms`, `cos = 0.999998`, `1,150 MB/s` wire transfer).
  - Supports **hybrid receiver architectures**: maps Decider hidden states to Main's QSA attention K/V + sparse indexer keys (`k_idx`) while respecting GDN recurrent state boundaries.
  - Tuned v2/v3 reasoning budgets in `precog_kv/runtime.py` (`low_b = 128`, `med_b = 192`, `p_none >= 0.78` for v2) achieving `5/5` on WebVoyager for both v2 and v3.

## 2. Training Pipeline & Multi-Family Recipes

Full multi-engine & multi-family design reference:
`/Users/macstudio/.gemini/antigravity/brain/fc703313-fd5e-479a-b395-d388dd8913b0/precog_kv_engine_and_training_guide.md`

### Standard 2-Stage Mapper Training
1. **Stage 1 (Representation Reconstruction — RoPE-free content space):**
   - Extract Decider states and Main native K/V (+ `k_idx` for hybrid Qwen3.8/Qwen4, or compressed latent `c_KV` for DeepSeek/GLM-5 MLA) per document, stripping RoPE before matching.
   - Match RMS per `(layer, head)` + cosine/MSE loss.
   - **Upgrade from CacheBridge (`2609.00891`):** Apply **Attention-Aligned Calibration (`Attn-Repair`)** weights — weight per-token K/V MSE by receiver causal attention Jacobian sensitivity so high-attention needle tokens (IDs, prices, URLs, JSON keys) get much higher gradient weight than boilerplate.
   - **Upgrade from SwaT (`2610.15095`):** Apply per-`(layer, head)` calibrated RMS rescaling on predicted K and V before restoring receiver RoPE.
2. **Stage 2 (Generation-Oriented Communication / Distillation):**
   - Freeze both Decider and Main; backprop next-token KL/CE loss through Main on top of mapped KV.
   - **Upgrade from Siyi Chen (`2606.13594`):** Train on a **mixture of context-unaware** (receiver sees ONLY mapped KV for the tool output) **and context-aware** (receiver also sees follow-up turns / local context) prompts so the Mapper stays strong for both final synthesis and intermediate multi-step actions (`keep_in_slot=True`).
   - **Multi-document / parallel tool outputs:** Map each tool output independently in RoPE-free space, concatenate along sequence dimension, and apply consecutive receiver RoPE positions once.

### Target Architecture Families
- **Qwen3.8 / Qwen4 (Hybrid GDN + QSA Sparse Indexer):** Map attention K/V + `k_idx`; respect GDN recurrent state (`pre_s` ~1.35 GB/doc — stream 1 doc at a time!).
- **DeepSeek-V3 / R1 / GLM-5 (MLA + DSA):** Map directly into low-rank latent `c_KV` (much smaller payload than full K/V!) + decoupled `k_R` (RoPE key).
- **GLM-4.5 / 4.7 / Dense GQA (Qwen3, Llama, Mistral):** Standard RoPE-free K/V mapping; consider `Head-Local` support (`CacheBridge`) for $8\times$–$12\times$ smaller mappers.
- **Cross-Family Tokenizers (e.g., Mistral/Gemma/Llama <-> Qwen):** Use character-span midpoint RoPE alignment in cross-attention (`SwaT`, Sec 3.2) when tokenizers differ.

## 3. DGX Spark GB10 Safety Protocol (121 GiB UMA)

ALWAYS run before any Spark GPU training or heavy ablation:
1. Unload all models on M3 `:8090` (`POST /models/unload`).
2. Stop competing GPU services on Spark:
   ```bash
   ssh denis-local@192.168.100.2 'systemctl --user stop llama-rpc-rdma.service ace-node.service ace-serve.service'
   ```
   (Stop `precog-decider-*` and `precog-spark-mapper` too if full 105+ GiB UMA is needed.)
3. Confirm via `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader` and `free -h` that **>= 105 GiB** UMA is free and swap is clean.
4. Stream **1 document at a time** — never hold multiple docs' `pre_s` (~1.35 GB/doc) or full KV caches in RAM simultaneously (`del` + `gc.collect()` + `torch.cuda.empty_cache()`).
5. Restore all stopped `systemd --user` services once training/tests finish.

## 4. Evaluation Benchmarks & Metrics

Always evaluate BOTH **accuracy** and **real end-to-end wall-clock speed** against a **prefix-reusing native baseline** (not cold full-prefill-every-turn!):

1. **WebVoyager Multi-Step Browser Suite (5 tasks, CDP Ardia + browser-use):**
   - Track: task completion (`5/5`), total wall-clock time, pure LLM time, think-token reduction (`2.4×`–`3.7×`), tool-selection latency, tok/s.
2. **Exact-ID / Dense Table Stress Benchmark (Cross-Paper Standard):**
   - Sender (Decider) reads a long JSON/HTML table containing multiple visually similar / neighboring IDs.
   - Receiver (Main) operates in **context-unaware mode** (receives ONLY mapped state, never raw text of the table) and must:
     1. Extract the exact target ID on Turn $t$.
     2. Pass that exact ID as a tool argument on Turn $t+1$.
   - Report separately for **final synthesis** vs **intermediate tool action**:
     - Exact ID accuracy (plain docs vs dense neighboring-ID tables separately!)
     - Tool argument exact-match accuracy
     - Fallback-to-native rate (%)
     - End-to-end wall-clock time (including map + transport + decode)
   - Compare 4 baselines:
     1. Native text + warm prefix reuse (`llama.cpp` / SGLang RadixAttention style)
     2. Linear Ridge / `CacheBridge` (`Head-Local` + `Attn-Repair`) baseline
     3. Dense cross-model Transformer Mapper (`SwaT` / `Chen` style)
     4. Full **PreCogKV** (Mapper + Projector + turn-level safe routing)
