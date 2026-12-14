# Integrate PreCogKV into an inference engine

PreCogKV's runtime chooses among native execution, Steering Projector insertion, and KV Mapper insertion. The reference implementation uses patched llama.cpp. The integration contract below also applies to engines that allocate cache pages or use model-specific cache objects.

```mermaid
flowchart LR
    A["Request or tool result"] --> B["Format gate and Decider"]
    B --> C["Native prefill and reasoning budget"]
    B --> D["Steering Projector"]
    B --> E["Sender hidden states and KV Mapper"]
    D --> F["Write receiver attention and indexer state"]
    E --> F
    F --> G["Replay suffix and any native tail"]
    C --> H["Decode and stream"]
    G --> H
```

## Insertion contract

Use logical token positions throughout the interface. For an insertion at `begin` with `count` slots, retain the prefix at `[0, begin)`, write `[begin, begin + count)`, then replay the suffix at the resulting positions. For a mapped payload, replay any reserved tail through the receiver before decoding the suffix. Page IDs and physical row offsets belong to the engine adapter.

Before writing, validate the request and sequence ownership, model revision, cache layout, position range, layer order, shapes, dtypes, and byte counts. Reserve state and wait for transfers to complete before making inserted rows visible to attention. A failed insertion should restore the previous cache state or discard the affected sequence state and replay natively from a clean prefix.

| Concern | Engine behavior to validate |
| --- | --- |
| **Stable prefix** | Keep the rendered system and tool prefix stable across turns. In the reference Qwen setup, keep `enable_thinking` constant and vary `reasoning_budget_tokens`. Compare rendered token IDs when porting a template. |
| **Key representation** | Train against canonical receiver targets. At insertion, apply the cache's positional transform at the actual destination, then the engine's cache-specific basis change, quantization, and packing in the required order. For MLA, rotate the positional component according to the model's convention. |
| **Sparse indexer** | Write the required indexer keys and invalidate or rebuild derived state from the insertion boundary. In the original llama.cpp Qwen path, `mark_idx_stale(0, begin)` refreshes the sequence-0 index pool. Validate above the sparse selector's activation length. |
| **Recurrent or local state** | Keep GDN or Mamba state intact for Projector turns. A Mapper needs a validated state strategy for the affected layers. The Qwen reference uses per-head decay (`recurrent: "gamma"` in the applicable engine build) and can replay a native tail. For sliding windows, also restore the live window contents and eviction offsets. |
| **Speculative decoding** | Synchronize the target and draft positions after insertion, including any initial draft offset. Verify candidate extraction on the actual sampling backend, rollback after rejected drafts, and restoration of per-request MTP flags. Establish parity with speculation disabled before enabling it. |
| **Cache lifetime** | For Projector turns, snapshot the rolling prefix before the virtual slots so steering stays local to one turn. For Mapper turns, retain reusable mapped content only for the owning conversation and matching prefix. The reference path uses `keep_in_slot=True` for this behavior. |
| **Transport** | Measure the full path from sender capture through receiver insertion. The Spark runtime uses pinned host staging and a binary frame containing a little-endian 32-bit metadata length, UTF-8 JSON metadata, packed FP16 KV rows, and FP16 indexer rows. Check the implementation for buffer order and format. Profile batching, copies, and transfer before considering an RDMA or FP8 variant. |
| **Reproducibility** | Record engine settings and cache dtype. Fix batch and microbatch sizes and isolate the request, or use supported batch-invariant kernels. Measure native run-to-run variation before assigning parity tolerances. [Batch-invariant inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) |

The pinned and rolling snapshots within the llama.cpp insertion implementation serve different prefix lifetimes. They are separate from the active server sequence, which can remain in `slots[0]` across turns in the benchmark build. See the [reference architecture](../ARCHITECTURE.md) and the [setup guide](llama-cpp.md).

## Engine entry points

| Engine | Integration path | First port to validate |
| --- | --- | --- |
| **llama.cpp** | The reference runtime calls patched `/internal/swat` for feature capture and generation, and `/v1/decisions` for Decider output. | Reproduce Qwen cache layout, partial RoPE, index-pool refresh, and suffix replay before adding MTP or Spark transport. [Setup and patch availability](llama-cpp.md) |
| **vLLM V1** | Prototype a custom connector around scheduler and worker hooks in `KVConnectorBase_V1`. Use engine-owned block allocation and per-layer caches. NIXL is a candidate transport for a disaggregated prefill producer. | Start with a single worker and exact-copy injection into a private request. Add block ownership, parallel ranks, hybrid cache groups, and sparse indexer transfer as needed. [Connector interface](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py), [NIXL guide](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/) |
| **SGLang** | Explore the prefill/decode handoff and request-owned KV pools. Evaluate Mooncake or NIXL for transport and HiCache if reuse is needed. | Verify request-to-token and token-to-cache mappings and auxiliary indexer state. Keep approximate KV private until the cache key distinguishes it from native prefill and identifies the Mapper checkpoint. [PD disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx) |
| **MLX / mlx-lm** | Adapt the model's cache objects returned by `make_cache()`. For a first adapter, use a single machine and test ordinary attention layers before rotating or recurrent caches. | Check offsets, layer-specific cache state, lazy materialization, and sliding-window rollover. Measure memory traffic on the target machine. [Cache implementations](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py) |

A disaggregated implementation can treat the Sender and Mapper as an approximate prefill producer. The connector transfers bytes, while the adapter owns cache semantics, allocation, and rollback. Pin the engine revision alongside every port.

## Validate an exact-cache insertion first

1. Run the receiver on a fixed prompt and capture the true cache at the intended insertion boundary. Include auxiliary state used at decode time.
2. Starting from the same prefix, reinsert the captured cache, replay the suffix, then compare the next-token distribution, greedy decode, and per-layer cache with the native run. Test a nonzero insertion offset and exercise lengths such as 500, 4,000, and 12,000 tokens within the model's supported context.
3. Repeat on the next turn with persistence enabled. Verify that temporary Projector slots disappear from the restored rolling prefix. Exercise a failed or interrupted insert and the native fallback.
4. Establish tolerances with repeated native runs on the same backend. For a deterministic same-dtype test, start with identical greedy tokens, cosine similarity of at least `0.9999`, and absolute NLL drift below `0.001` as diagnostic targets.
5. Run the gate and trained modules only after the exact-cache test passes. Benchmark Mapper quality on final synthesis separately from intermediate tool names, arguments, and exact references. Compare native, Projector, Mapper, and hybrid routing under the same engine settings.

Continue with the [model porting checklist](model-adaptation.md) and the [training guide](training.md).
