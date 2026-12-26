# Train a PreCogKV Projector and Mapper

> **Using a coding agent (Antigravity, Claude Code, Codex, Cursor)?** Load the self-contained production skill at [skills/precog-kv-training/SKILL.md](../skills/precog-kv-training/SKILL.md) (with deep playbooks for `NativeMapperV3` + `LLA` + `SimPO/QAT`, non-lexical Projector + 100%-ANE export, and memory hygiene/evaluation).

The Projector and Mapper are trained separately for a sender/receiver pair. The Projector learns a short attention-cache intervention for a decision. The Mapper learns a document-length cache approximation. The public repository contains the [runtime model definitions](../precog_kv/models.py) and [weight bundles](../CHANGELOG.md#weight-bundles). This guide describes the capture and training workflow for contributors implementing a trainer for a new pair.

## Stage 0 · Capture teacher targets

1. Pin the model, tokenizer and template revisions, the engine revision, the target layer list, and the exact token positions to capture. Record special-token behavior and the input format for both models.
2. First validate an [exact-cache round trip](engine-integration.md#validate-an-exact-cache-insertion-first). Dump teacher targets in the model's canonical representation, after any key normalization required at the capture point and before RoPE and engine-specific layout, basis changes, or quantization. For MLA, save the compressed latent and unrotated positional key separately. Include sparse indexer keys and, for score-based supervision, the relevant teacher queries and head weights.
3. Capture sender features aligned to receiver token positions. The Qwen Mapper uses eight layers of a 32-layer Decider (`3, 7, 11, 15, 19, 23, 27, 31`). Verify token boundaries in context. Identical tokenizers can still tokenize document edges differently after rendering the template. The reference [alignment helper](../precog_kv/kv_math.py) handles a small boundary mismatch. Reject ambiguous training spans or supervise them under an explicit alignment policy.
4. Stream one document at a time for large models. Persist only needed tensors and release each document's intermediates before the next capture. Reproduce the teacher run with fixed batch settings or supported batch-invariant kernels. Store tensor names, shapes, normalization points, positions, token IDs, and capture settings with the data.

## Steering Projector

The reference design uses 16 virtual slots. Its two branches separate the receiver's token-aligned KV geometry from the sender's decision signal.

### Stage 1 · Distill TokenKVBase

- For tool decisions, use the receiver tokenizer IDs for the actual tool-call opening, such as `<tool_call>\n<function={name}>\n` on the reference template. For direct answers, use neutral slot tokens and a valid mask, as in the non-lexical design.
- Train `TokenKVBase` on the receiver's scaled token embeddings and the validity mask. The reference uses a four-layer bidirectional Transformer with a direct linear projection from the embeddings to the KV and indexer outputs.
- Distill canonical teacher K, V, and indexer tensors using cosine distance and Smooth L1. The original reference used roughly 2,400 sequences of 16 sampled vocabulary pieces. Include held-out token pieces and report per-layer errors. Freeze the base at the end of this stage.

### Stage 2 · Learn OverrideHead

- Condition `OverrideHead` on the base features, the sender's final-layer feature, decision scalars (including tool indicator, confidence, margin, and suppression), and the validity mask. Initialize residual outputs at zero and multiplicative gains at one.
- Use counterfactual pairs where the same prompt is paired with a different tool decision or a direct answer. The receiver should respond to the intended latent intervention in the presence of conflicting prompt cues. Train against the desired continuation and use a smooth margin on tool-start versus answer-start scores to teach non-lexical suppression.
- Keep the receiver and base branch frozen and preserve recurrent state on insertion. Evaluate unseen tool names, counterfactual overrides, direct answers, and any leakage of control text. Report counts and splits alongside accuracy.

## KV Mapper

### Stage 1 · Match cache features

Train a trunk and heads to predict the model-specific targets defined in [model adaptation](model-adaptation.md). For K/V, start with a weighted sum of cosine distance and Smooth L1 on normalized targets. Compute means and scales per layer and channel on training data. Log the norm error and cosine for each head so high-variance layers cannot mask degraded ones. For sparse attention, add an indexer-key loss and evaluate retrieval overlap using real teacher queries. A score or ranking loss can target important positions near the top-k boundary.

### Stage 2 · Distill receiver behavior

1. Run native receiver prefill to obtain teacher continuation logits. Run the same prefix and continuation with the Mapper's cache inserted and the deploy-time suffix and tail replayed. Match token positions and answer masks in both runs.
2. Train the Mapper on the resulting token-level KL divergence or supervised NLL. Freeze receiver parameters while retaining gradients through the receiver forward to the inserted tensors. Serve the teacher remotely if needed, and keep a differentiable student-side insertion in the training process.
3. Where the reference model uses recurrent decay, learn per-head `gamma` in this stage. Include the same replay and state updates as planned for inference, and validate with the target quantization and cache dtype.
4. A starting data mixture from the engineering guide is 50% short structured QA (1K–4K tokens), 30% long documents (8K–16K), and 20% multi-turn chains. Tune it against held-out exact-match QA, neighboring rows and IDs, long-context retrieval, and cached follow-up turns. Include the prompt format that production will supply. The Qwen v3 Mapper was trained with a question suffix, and the runtime restores that suffix on its mapped path.

### Stage 2.5 · On-policy distillation experiment

The release evidence covers final synthesis and a hybrid execution policy. Exact intermediate tool calls, such as choosing between two similar DOM references, require their own evaluation.

1. Roll out a student request with mapped KV. Save the prompt, sampled continuation and token IDs, action outcome, and Mapper checkpoint.
2. Score every sampled continuation position with native teacher prefill and the same continuation prefix. Align token IDs and masks, including tool names, arguments, and references. Capture full logits for exact vocabulary KL or choose and report an estimator that matches the available log probabilities.
3. Recompute the student distributions on those same prefixes with a differentiable Mapper insertion. Update the Mapper while keeping the receiver frozen. Refresh trajectories from the current Mapper as training progresses.
4. Compare against the offline Mapper and native receiver on held-out trajectories. Report exact tool and argument accuracy, task success, mapped coverage, fallback rate, and latency. Keep eligible final-synthesis cases in the evaluation to catch regressions.

[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) and the [Tinker distillation recipe](https://tinker-docs.thinkingmachines.ai/cookbook/recipes/distillation/) describe the training pattern. Confirm that the teacher service exposes the score format required by your loss. The Mapper insertion and differentiable forward are specific to the Precog trainer.

## Publish a reproducible bundle

Record the sender and receiver revisions, tokenizer and template identifiers, layer geometry, capture points, state handling, and target cache formats. Publish the preprocessing and training recipe, data split or generation procedure, checkpoint checksums, and metrics with hardware and runtime versions. The [release matrix](../CHANGELOG.md#weight-bundles) links examples of bundle manifests and checksums.
