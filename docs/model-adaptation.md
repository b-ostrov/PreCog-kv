# Adapt PreCogKV to a new model pair

Start with the receiver's model configuration and the engine's actual cache implementation. The same model can use different in-memory cache layouts across engines. The published bundles target Qwen on patched llama.cpp. The DeepSeek, GLM, and Inkling recipes below are proposals to validate.

## Porting checklist

1. **Select the sender.** Prefer a compact model with the receiver's tokenizer. Verify vocabulary IDs, special tokens, templates, and spans around real JSON, numbers, IDs, and tool-call delimiters. With different tokenizers, define an explicit byte/span alignment and measure its effect on exact-match tasks. A same-family sender with LoRA is another starting point. Tune target modules, rank, and learning rate on the selected pair. [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
2. **Write a cache specification.** Record cache type and layer order, per-layer dimensions, positions and RoPE settings, normalization points, layout and cache dtype, auxiliary indexer caches and ownership, recurrent or sliding-window state, and template stability. Derive these fields from the pinned checkpoint and engine source.
3. **Verify exact insertion.** Round-trip native teacher state at multiple positions and lengths, with a follow-up turn and native fallback. Follow the [engine checklist](engine-integration.md#validate-an-exact-cache-insertion-first).
4. **Train and evaluate.** Follow the [Projector and Mapper recipe](training.md). Establish feature-space and end-to-end baselines, including precision-sensitive intermediate actions and retained multi-turn payloads.
5. **Publish measured results.** Include runtime, model, and engine revisions, hardware, prefill and decode settings, routing coverage and fallback behavior, wall-clock time, receiver time, and task quality. Compare matched native runs before reporting a speedup.

## Qwen · Reference family

| Weight generation | Sender | Receiver | Cache targets |
| --- | --- | --- | --- |
| v1.0 / v2.0 | `pplx-decider-flash-v1.2` | Qwen3.8-Flash-Next 122B | K/V and indexer keys for 12 QSA layers. The Qwen3.8 path uses a native tail and recurrent state handling. |
| v3.0 | `pplx-decider-flash-v1.3` | Qwen4-35B-A3B | K/V and indexer keys for 10 QSA layers, with `gamma[30,32]` for Mapper recurrence and a configured tail of zero. |

The reference K and V tensors use two KV heads of width 256 in each QSA layer. Predict canonical K/V and sparse indexer keys. Apply the partial NeoX RoPE transform at the actual insertion positions, then the required cache transform. The reference configurations use rotary dimensions 0–63 with theta `1e7`, and Walsh–Hadamard blocks of 256 for K and 64 for V on the rotated `q8_0` cache path. Refresh the sparse index pool after inserting rows. Verify all parameters against the chosen bundle and receiver. See the [runtime math](../precog_kv/kv_math.py) and [bundle configurations](../CHANGELOG.md#weight-bundles).

## DeepSeek · MLA and sparse attention

- For V3/R1-class MLA and V3.2, a compressed-cache backend can consume a normalized latent `c_KV` (512 coordinates in the V3 reference) and a separate unrotated positional key `k_R` (64 coordinates). Predict them with separate outputs, rotate `k_R` at insertion, and pack both according to the engine's MLA layout. The latent skips the direct RoPE transform but still depends on the original context.
- For V3.2, add an indexer head for Lightning Indexer keys and score it with teacher queries and head weights. Measure retrieval overlap around the configured top-k cutoff as well as downstream accuracy. For Projector slots, measure their selection rate at short and long lengths before tuning indexer gains.
- Start with a compatible sender or an explicit span bridge. Benchmark exact row or ID retrieval before treating mapped prefill as suitable for tool actions. [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), [DeepSeek-V3.2 report](https://arxiv.org/abs/2512.02556)

## GLM · GQA and MLA variants

- For GLM-4.5/4.7-style GQA, predict per-layer K/V, with K captured after key normalization where the checkpoint uses it and before RoPE. Profile the larger full-attention payload. Test a factorized output head, and benchmark FP8 transport or layer weighting as separate ablations. [GLM-4.7 configuration](https://huggingface.co/zai-org/GLM-4.7/blob/main/config.json)
- For GLM-5-class MLA and sparse attention, start with the DeepSeek-style latent, positional key, and indexer contract. In IndexShare variants such as GLM-5.2, derive the owner and reuse pattern from the exact model configuration. Emit indexer targets for owner layers and validate that each sharing layer consumes the expected selection. Measure quality before claiming transport gains from quantization or index reuse. [GLM-5.2 model card](https://huggingface.co/zai-org/GLM-5.2)

## Inkling · Global and sliding-window attention

Inkling interleaves sliding-window and global attention at a 5:1 ratio and uses relative positional embeddings. A prototype can predict global KV and restore local windows with a native tail. Measure how much replay is needed to recover local state and its interaction with the global layers. The absence of a RoPE insertion step leaves context dependence and relative attention offsets to validate at each destination. Start with text parity. For multimodal inputs, add explicit alignment for image or audio positions and evaluate each modality independently. [Inkling architecture](https://thinkingmachines.ai/news/introducing-inkling/)
