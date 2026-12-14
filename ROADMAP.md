# PreCogKV roadmap

## Open work

| Area | Next contribution | Validation |
| --- | --- | --- |
| Reproducible llama.cpp build | Publish the exact compatible engine revision and integrated patch set for the benchmark path. | Clean-checkout build, exact-cache round trip, and one smoke test per documented pair. |
| Exact intermediate actions | Evaluate the Mapper on real tool names, structured arguments, and DOM references. Prototype on-policy distillation and retain native fallback for low-confidence turns. | Compare exact action accuracy, task success, and latency against the native receiver on held-out multi-turn tasks. [Training guide](docs/training.md#stage-25--on-policy-distillation-experiment) |
| Engine ports | Start with exact KV transfer on one worker in vLLM, SGLang, or MLX. | Compare logits and greedy decode across insertion offsets and subsequent turns before adding learned cache inputs. [Engine guide](docs/engine-integration.md) |
| Model ports | Specify the receiver geometry for an MLA, GQA, or sliding-window model and select a tokenizer-compatible sender. | Publish capture points, oracle parity, training settings, and quality on precision-sensitive tasks. [Model adaptation](docs/model-adaptation.md) |
| Routing and transport | Measure the Mapper break-even threshold, transport overhead, and tail replay cost per engine and accelerator. | Report end-to-end latency with mapped coverage and fallback rate. |

See the [release history](CHANGELOG.md) for shipped features.

## Historical 250-task failure audit

In the full `N = 250` live benchmark (`PreCogKV 1.0` pre-policy baseline: `229/250 = 91.6%`, `1.53×` compute speedup, `2.42×` less Main GPU, `15.6×` fewer thinking tokens, `327,778` skipped prefill tokens, `0` hijacked tools), every single miss out of the 21 non-exact runs were analyzed alongside infrastructure bottlenecks in the following audit:

| # | Area | Observed in Live 250-Task Battle | Root Cause | Status at the time |
|---|---|---|---|---|
| **P1** | **Forced `think=0` on reasoning-heavy turns** (`8` misses) | `direct_reason` math/string/logic (`R06`, `R10`, `R12`, `R26`) and complex multi-step chains (`C02`, `C06`, `C11` 102.8s loop, `M25`). | Even when Decider explicitly flagged `reasoning = low / medium / high`, the v1 benchmark wrapper forced `enable_thinking=False`. | **Fixed in v1.0 (`respect_reasoning=True`, verified in live micro-check)** |
| **P2** | **Per-request `llama_init_from_model` & 108-file SSD IPC** | ~30–130 ms context re-allocation per call + 108 separate `.f32` files per Mapper turn + 20–160 MB `H-31.f32` dump on Projector turns. | Research-era `/internal/swat` allocated a fresh `llama_context` per request and exchanged tensors as separate `.f32` files. | **Fixed in Transport v2 (`ctx_init` 10× faster, `0` disk files on Projector, `2` packed `fp16` files on Mapper, `1.8×–2.1×` faster KV insert)** |
| **P3** | **No MTP speculative drafting inside `/internal/swat`** | Generation in `/internal/swat` decoded 1 token/step (~17–25 tok/s) vs ~38–45 tok/s with MTP. | `server-swat.h::op=generate` ran a single-token loop without `ctx_dft`. | **Shipped in v1.1.0 (`49.7 avg / 75.4 peak tok/s`, `62.5%` accept, `2.83×` on Mapper)** |
| **P4** | **Two-pass Decider on Projector turns (`decide` + `H-31`)** | On Projector turns, Decider ran `/v1/decisions` (~0.35s) plus a second `op=features` pass (~0.24s) for `H-31[-1]`. | `/v1/decisions` did not return `l_out-31` alongside decision probabilities. | **Shipped in v1.1.0 (`return_h31: true`, −240 ms/turn)** |
| **P5** | **URL tool-suppression on `http_fetch` (`M32`, `M34`)** | On 2 live URL-fetching tasks (`httpbin.org/json`, `example.com`), Decider chose `no_tool` and Main answered from parametric memory. | Missing URL-presence guard + truncation marker in `_decider_context()`. | **Shipped in v1.1.0 (`M32` & `M34` PASS live)** |
| **P6** | **Dense-table neighbor slips on Mapper (`S21`, `S45`, `S53`, `S55`)** | 4/55 unseen 12-domain structured docs (`92.7%` exact-match, `55/55` mapped) picked an adjacent row/value (e.g., `209` instead of `200`, neighboring endpoint path). | Pure parametric `0 GB` kNN `K`-head occasionally blurs adjacent identical-schema rows in ultra-dense API logs (`tail=256`). | **v2.0 (dense-table contrastive K-head loss + optional `tail=512`)** |
| **P7** | **`no_tool` slot phrase leakage (`P01`) & universal unanswerable misses (`P03`, `P06`, `C17`)** | On 1/30 unanswerable SQuAD2 prose tasks (`P01`), Main echoed *"provide direct answer without tools"*. (On `P20`/`P25`, answers were semantically exact Russian inflections missed only by strict substring matching.) | Natural-language English tokens in the `no_tool` slot template `"ANSWER_DIRECTLY_WITHOUT_TOOLS\n"` can surface when the prompt has no grounded answer. | **v2.0 (non-lexical special control tokens for `no_tool`)** |
| **P8** | **Short-document break-even threshold** | At 512–1,500 tokens, Decider 8-layer extraction + Mapper forward (~1.8s) roughly breaks even with Main prefill (~2.0s); the biggest win (`2.5×–3.5×`) is at `2,500–15,000+` tokens. | 2-hop transfer of 8 hidden layers (`20,480`-dim/token). | **Improved in Transport v2 (`fp16` + persistent ctx); full win in v2.1 zero-copy shm/RDMA** |
