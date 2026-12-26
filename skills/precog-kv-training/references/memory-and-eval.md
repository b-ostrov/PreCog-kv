# Memory Hygiene & Honest Evaluation Protocol

Practical memory discipline for training large receivers (`35B–122B+`) on single `80–128 GB` GPUs or Unified Memory Architecture (UMA) systems, plus the mandatory evaluation protocol for publishing trustworthy PreCogKV results.

---

## 1. Memory Hygiene for Large Receivers (`80–128 GB` GPU / UMA)

1. **Stream 1 document at a time:**
   - Never cache multiple documents' recurrent GDN states (`~1.35 GB` per doc on 122B) or full KV caches in CPU/GPU RAM simultaneously.
   - Process 1 document → evaluate/backward → immediately `del` + `gc.collect()` + `torch.cuda.empty_cache()`.
2. **Keep shadow / anchor / EMA models on CPU during Receiver backward:**
   - Move `trunk_ref`, `trunk_ema`, `k_ref`, `v_ref`, `k_ema`, `v_ema` to CPU before running frozen-Receiver backward (`0 MiB` extra VRAM).
   - In the Mapper update phase, compute the `torch.no_grad()` reference forward and offload `ref` models back to CPU + `empty_cache()` **before** constructing the trainable autograd graph (~4 GiB lower peak VRAM on `10K` docs).
3. **Slice `logits_to_keep = n_ans + 1` with `use_cache=True`:**
   - Never materialize `[seq_len, vocab_size]` logits across the full prompt suffix.
4. **Selectively evict memmap OS page cache:**
   - On UMA systems where OS file cache competes directly with GPU memory, call `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` on Stage-0 training memmap files before Receiver backward and after Mapper update.
5. **Recursive `DynamicCache` cloning:**
   - Hybrid HF models may store `conv_states` / `recurrent_states` as nested `dict`s or `list`s of tensors. Always write a recursive `_clone_state(obj)` helper when cloning pre-suffix states for Top-64 Oracle KL.
6. **UMA allocator warning:**
   - On Unified Memory CUDA hosts (e.g., GB10 121 GiB UMA), **do not** set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128`—it can inflate PyTorch's caching allocator by `+10–15 GiB`. Keep `PYTORCH_CUDA_ALLOC_CONF` unset, stop competing inference daemons before training, and confirm `>= 105 GiB` free UMA before launching 70–85 GB model runs.
7. **Rolling checkpoints with persisted `best_score`:**
   - Save every `20` documents and store `best_score` inside the checkpoint metadata; restore `best_score` on resume (`--start-doc > 0`) so a noisy mid-run eval never overwrites an earlier champion.

---

## 2. Production Bundle & Deployment Gates

Before declaring a new Projector or Mapper checkpoint production-ready:

1. **Exactness & Regression Gate:**
   - Held-out `EXACT_VAL` ≥ target under production KV quantization (`Q8_0` Hadamard or pure BF16).
   - General anchor split (`DENSE24` / prose & QA) shows `0` regression.
   - Live unseen zero-overlap `Set-1 + Set-2 + OOD` (1-char decoys, multi-format CSV/YAML/UUID/Unicode, `3K–12.5K` tokens) passes `>= 90%` without relying on memorized prefixes.
2. **Engine Contract Verification:**
   - **`llama.cpp` (SWAT):** Verify Walsh-Hadamard + `Q8_0` packed cosine parity (`>= 0.99999` vs reference), `keep_in_slot=True` multi-turn reuse, and GPU-sampled MTP acceptance rate.
   - **TensorFold (`PCKV v1` BF16):** Verify `EXACT_BIT_MATCH=True` round-trip (`capture -> splice`) on both dense (`< 2048` QSA) and sparse (`> 2048` QSA) prompts in single-lane (`--parallel 1`) and multi-lane (`--parallel 2`), plus concurrent 2-lane isolation (`spliced + native` in parallel) and zero shared prompt-cache pollution.
3. **Sync all artifacts:**
   - Always ship the complete versioned bundle (`mapper`, `projector`, `consts`, `config.json`, `SHA256SUMS.txt`) and record exact Sender/Receiver revisions and template hashes.

---

## 3. Honest Evaluation Protocol

Never evaluate PreCogKV using estimated FLOPs or against a cold-prefill baseline.

### Mandatory Rules
- **Warm prefix-reusing native baseline:** Always compare against the Receiver with its native prefix cache enabled (`llama.cpp` slot reuse, TensorFold prompt cache, or SGLang RadixAttention).
- **Real end-to-end wall-clock time:** Include Sender prefill + Mapper forward + wire transfer + KV injection + Receiver tail replay + Receiver decode.
- **Separate LLM compute from external tool latency:** When testing agentic tool-use loops, report tool-selection / LLM compute time separately from external API / browser runtime.

### Required Benchmark Tracks
1. **Unseen 1-Char-Decoy Exact-ID & Tool-Handoff Stress Test (Context-Unaware):**
   - Long structured payloads (`2K`, `4K`, `8K`, `12K+` tokens) containing brand-new IDs next to decoys differing by 1 character (`ORD-7842-K7` vs `ORD-7842-C7`), evaluated with `PRECOG_EXACT_ID_GUARD=0` (blind mapping) and with the `<80 µs` lexical guard enabled.
   - Measure both free-form prose extraction and next-turn structured tool-argument handoff.
2. **Multi-Format OOD Generalization:**
   - Unseen JSON, CSV, Markdown tables, YAML, `k=v` logs, UUIDs, and non-ASCII/Cyrillic registries.
3. **Recommended 4-Way Comparison Table (for papers & releases):**
   1. Native Receiver + warm prefix reuse
   2. Linear Ridge / *CacheBridge* baseline
   3. Dense Cross-Model Mapper (*SwaT* / *Siyi Chen* baseline)
   4. Full **PreCogKV** (`NativeMapperV3` + Non-Lexical Projector + turn-level safe routing / Exact-ID Guard)
