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
| **TensorFold** | Add a request-local injection path to the native Qwen4 lane adapter. | Round-trip the receiver's native state at a prefill boundary on one Metal lane. [Proposed port](#tensorfold) |

A disaggregated implementation can treat the Sender and Mapper as an approximate prefill producer. The connector transfers bytes, while the adapter owns cache semantics, allocation, and rollback. Pin the engine revision alongside every port.

## TensorFold

The proposed first receiver is **Qwen4-35B-A3B on TensorFold's native Zig/Metal engine**, with one text request at a time, serial decoding, and BF16 cache rows. This model has the same family and attention geometry as the PreCogKV v3.0 receiver. A candidate checkpoint is TensorFold's **TFQ 4.60** pack at `ecc9af0`. Pin the pack and verify its native loader, tokenizer and chat template before collecting targets. Different weight quantization and capture points can change the teacher tensors even when dimensions agree. The implementation references below are pinned to TensorFold commit [`1ce28b9`][tf-rev]. [TensorFold checkpoint card][tf-model] · [PreCogKV v3.0 bundle][tf-weights]

### Existing engine hooks

| TensorFold code | Role in the proposed port |
| --- | --- |
| **Qwen4 lane adapter** | `step` owns the seam between committed prefill chunks. It advances `lane.filled` and publishes `fill_at` after the backend drains. `restore` checks the saved prefix against the actual rendered tokens and restores last logits when the snapshot has them. Put the insertion hook here, after an admitted lane owns the state. [Lane adapter][tf-adapter] |
| **Qwen4 state and snapshots** | `state_layout.zig` separates BF16 K/V, raw and pooled QSA index keys, Gated DeltaNet convolution and recurrent state, and PLE convolution/history. The snapshot copies committed state and associates it with the real token history. Use its save/restore path for the exact-cache test and as the rollback boundary. [State layout][tf-layout] · [Snapshot][tf-snap] · [Lane snapshot hooks][tf-hooks] |
| **QSA planning and Metal attention** | The planner derives completed blocks and causal visibility from the current position. The Metal backend pools raw index keys before sparse scoring. Reuse that pooling operation after writing affected complete blocks, including a block shared with the retained prefix. Let native tail or suffix replay complete any still-open block. [Attention plan][tf-plan] · [Metal attention][tf-metal] |

### Port sequence

1. **Add Gatekeeper-only routing.** Keep the existing Decider and format gate outside TensorFold. Send native requests through the ordinary HTTP API and confirm that the selected backend advertises and enforces positive `thinking_budget` values. TensorFold's internal `think_budget = 0` is unlimited, and an HTTP zero can select the server default. To skip reasoning while retaining prefix reuse, compare rendered token IDs and verify a close suffix or a dedicated per-turn close operation against the chosen template. [TensorFold chat handling][tf-chat] · [Engine request][tf-request]
2. **Prove exact insertion at the chunk boundary.** Split a real rendered prompt into a retained prefix, a document span, and a nonempty suffix. Capture native state at the end of the document with the intended chunk cuts. Restore it into a private lane as an initial control. Then exercise the actual splice path: restore the prefix, copy native rows for the document into its original positions, and restore the document-end auxiliary state from the teacher run. Keep the same real token IDs and positions. Recompute affected completed index blocks and decode from the replayed suffix so the first logits belong to the injected state. Compare against native prefill with the same cuts.
3. **Train and test the Mapper on final synthesis.** Pass receiver-space K/V and raw index keys to the adapter, before destination-dependent RoPE and cache packing. Verify the normalization point for each head. The adapter applies the receiver's positional transforms and stores the rows in TensorFold's layout. Use TensorFold teacher captures to test the v3.0 bundle and recalibrate or train if needed. Compare native tail lengths and learned recurrent decay against a teacher-state control. Account for the DeltaNet convolution state and PLE history explicitly. A learned decay of the recurrent matrix does not supply those histories. Use native prefill for unsupported spans and precision-sensitive intermediate tool calls. [Training workflow](training.md)
4. **Add Projector steering after Mapper parity.** Projector slots have no corresponding prompt tokens. Prototype request-local attention rows with an explicit position and visibility policy, leaving the real token ledger and DeltaNet/PLE state untouched by the synthetic rows. The current lane couples prefill progress to real token IDs and derives sparse visibility from that progress. An overlay needs its own attention metadata, including how virtual rows enter sparse selection. Discard its state at the end of the turn. If a later turn needs a reusable native snapshot, rebuild it from the original prefix and real output tokens. On Apple Silicon Macs, the [Dormant-ANE Sidecar](../ane_sidecar/README.md) provides a verified `0.735 ms` W8A16 `OverrideHead` Projector (`99/99` ANE ops, `0%` live Metal GPU slowdown) and a plain C-ABI 4 KiB atomic seqlock ([`ane_sidecar/seqlock.h`](../ane_sidecar/seqlock.h)) designed for direct Zig `@cImport` ([ANE benchmark report](ane-sidecar-bench.md)).
5. **Enable drafts and concurrency separately.** Extend each admitted lane's state and cache accounting first. Rebuild or seed MTP/DFlash2 state before comparing draft-assisted decode with serial decode from the same injected target state. Add CUDA only after its storage layout and pooling are verified. TensorFold's Flash Next CUDA code illustrates a separate cache-write and pooling boundary for the larger Qwen3.8 model. Treat it as a reference when implementing the corresponding Qwen4 CUDA adapter. [Flash Next CUDA cache path][tf-cuda]

### Adapter contract and acceptance checks

- **Validate before mutation.** Carry the rendered prefix identity, receiver and Mapper revisions, tokenizer/template digest, destination span, layer descriptors, dtype, and tensor sizes. TensorFold owns allocation, cursor changes and queue ordering. Publish the new position only after writes and pooling complete. Roll back to the native prefix on failure or discard the lane and restart natively before streaming output.
- **Keep approximate state request-local initially.** Avoid publishing it through the ordinary exact prompt-cache hooks, including on cancel or background saves. If reuse is added, use a conversation-scoped identity that distinguishes the source prefix, model, Mapper revision and insertion span. Test interleaved requests with identical text and different injection plans.
- **Exercise QSA boundaries.** Test nonzero offsets, mid-block starts and ends, and prompts below and above the actual dense-to-sparse transition (`floor(live_tokens / ratio) > top` in the reviewed planner). Compare K/V and raw and pooled keys, selected blocks, the first distribution after replay, and greedy continuations. Test cancellation after staging and failure after enqueue, with a clean native follow-up.
- **Measure the end-to-end trade-off.** Compare cold and warm native prefill, exact-copy insertion and learned insertion with the same checkpoint, chunk cuts and draft settings. Measure sender, Mapper, copies, pooling, replay, time to first token and task quality. At 10 QSA layers, 2 KV heads of width 256 and a 128-wide raw index key, BF16 K/V and index keys alone cost **22.5 KiB per mapped token**. A 4,096-token span is **90 MiB** before metadata and any auxiliary state. Establish the break-even point on one host before testing a Spark sender/Mapper with a Mac receiver. Reuse the Decider capture path where compatible and transfer canonical tensors instead of the llama.cpp-specific packed cache.

[tf-rev]: https://github.com/ashhart/TensorFold/tree/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e
[tf-model]: https://huggingface.co/TensorFold/Qwen4-35B-A3B-TFQ-4.60/tree/ecc9af014a43f7fe9d2774f008dae816544dfce4
[tf-weights]: https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B
[tf-adapter]: https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/families/qwen4/lanes_adapter.zig#L117-L177
[tf-layout]: https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/families/qwen4/state_layout.zig#L35-L52
[tf-snap]: https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/families/qwen4/snapshot.zig#L57-L101
[tf-hooks]: https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/families/qwen4/lane_snapshots.zig#L34-L60
[tf-plan]: https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/families/qwen4/attention_plan.zig#L16-L28
[tf-metal]: https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/families/qwen4/metal_attention.zig#L236-L257
[tf-chat]: https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/server/chat.zig#L431-L445
[tf-request]: https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/core/engine_request.zig#L52-L55
[tf-cuda]: https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/families/flashnext/cuda_batch_cache.zig#L9-L32

## Validate an exact-cache insertion first

1. Run the receiver on a fixed prompt and capture the true cache at the intended insertion boundary. Include auxiliary state used at decode time.
2. Starting from the same prefix, reinsert the captured cache, replay the suffix, then compare the next-token distribution, greedy decode, and per-layer cache with the native run. Test a nonzero insertion offset and exercise lengths such as 500, 4,000, and 12,000 tokens within the model's supported context.
3. Repeat on the next turn with persistence enabled. Verify that temporary Projector slots disappear from the restored rolling prefix. Exercise a failed or interrupted insert and the native fallback.
4. Establish tolerances with repeated native runs on the same backend. For a deterministic same-dtype test, start with identical greedy tokens, cosine similarity of at least `0.9999`, and absolute NLL drift below `0.001` as diagnostic targets.
5. Run the gate and trained modules only after the exact-cache test passes. Benchmark Mapper quality on final synthesis separately from intermediate tool names, arguments, and exact references. Compare native, Projector, Mapper, and hybrid routing under the same engine settings.

Continue with the [model porting checklist](model-adaptation.md) and the [training guide](training.md).
