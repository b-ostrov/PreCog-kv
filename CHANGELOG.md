# PreCogKV releases

GitHub tags identify versions of the Python runtime. Hugging Face bundle versions identify trained Projector and Mapper weights. Use the exact Git tag when reproducing a release and select weights for the matching sender and receiver.

## Runtime releases

| Runtime | Weight bundles reported for this release | What shipped |
| --- | --- | --- |
| [v1.5.0](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.5.0) | v3 (`Qwen3.8`), v3.0 (`Qwen4`) | TensorFold v1.4.10+ OpenAI bridge (`precog_kv/tensorfold_bridge.py`) with two-box `PCKV v1` pure-BF16 KV teleportation (`/v1/teleport_pckv`) and single-Mac zero-Spark ANE Gatekeeper (`ane_bridge decider-pipe` single-pass multi-readout, zero `coremltools`/`torch`), unified `NativeMapperV3-6L` support for `Qwen3.8-Flash-Next` (`316.7 MB`, `41/44` unseen, `13/13` TensorFold parity). |
| [v1.4.0](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.4.0) | v2.0, v3.0 | Apple Silicon Dormant-ANE sidecar (`0.735 ms` Split-Fast Steering Projector, 100%-ANE 32L `pplx-decider-flash-v1.3` via exact Euler-Product Gated DeltaNet, `IOSurface` + 4 KiB C/Zig seqlock), `O(1)` Exact-ID lexical guard, and runtime proxy/pruning fixes. |
| [v1.3.0](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.3.0) | v2.0, v3.0 | On-Spark CUDA Mapper with binary transport, direct CUDA Decider, and the shared-slot/GPU-sampled MTP benchmark path. |
| [v1.2.1](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.2.1) | v2.0, v3.0 | HTTP keep-alive, first-turn overlap, and restored query suffix for NativeMapperV3. |
| [v1.2.0](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.2.0) | v3.0 introduced | Qwen4-35B support, NativeMapperV3, overlapped prefill, and reasoning budgets that preserve the rendered prefix. |
| [v1.1.0](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.1.0) | v1.0 | SWAT MTP drafting, single-pass H-31 capture, and URL and truncation guards. |
| [v1.0.0](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.0.0) | v1.0 | Initial Projector, Structured Mapper, format gate, and llama.cpp integration. |

The v1.2.1 and v1.3.0 tag snapshots both declare Python package version `1.2.0`. The package version inside those snapshots is therefore insufficient to identify which runtime was installed. Use the Git tag or commit when reporting results.

## Weight bundles

| Weights | Sender | Receiver | Artifacts |
| --- | --- | --- | --- |
| v3 (`NativeMapperV3-6L`) | `pplx-decider-flash-v1.2` | `Qwen3.8-Flash-Next` | [Bundle](https://huggingface.co/B-ostrov/PreCogKV-Qwen3.8-Next-Flash-Decider-Flash-1.2), [config](https://huggingface.co/B-ostrov/PreCogKV-Qwen3.8-Next-Flash-Decider-Flash-1.2/blob/main/config.json), [checksums](https://huggingface.co/B-ostrov/PreCogKV-Qwen3.8-Next-Flash-Decider-Flash-1.2/blob/main/SHA256SUMS.txt) |
| v3.0 | `pplx-decider-flash-v1.3` | `Qwen4-35B-A3B` | [Bundle](https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B), [config](https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B/blob/main/config.json), [checksums](https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B/blob/main/SHA256SUMS.txt) |
| v2.0 | `pplx-decider-flash-v1.2` | `Qwen3.8-Flash-Next` | [Bundle](https://huggingface.co/B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38), [config](https://huggingface.co/B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38/blob/main/config.json), [checksums](https://huggingface.co/B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38/blob/main/SHA256SUMS.txt) |
| v1.0 | `pplx-decider-flash-v1.2` | `Qwen3.8-Flash-Next` | [Bundle](https://huggingface.co/B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38), [config](https://huggingface.co/B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38/blob/main/config.json), [checksums](https://huggingface.co/B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38/blob/main/SHA256SUMS.txt) |

## Engine artifacts

- **v1.3.0** ships the [legacy SWAT patch](https://github.com/b-ostrov/PreCog-kv/blob/v1.3.0/patches/llama-cpp-precog-kv.patch) and [Qwen4 integration patch](https://github.com/b-ostrov/PreCog-kv/blob/v1.3.0/patches/llama-cpp-precog-kv-v3-qwen4.patch) in the source archive. The same paths are present at v1.2.0 and v1.2.1.
- **v1.1.0** includes a [downloadable SWAT patch](https://github.com/b-ostrov/PreCog-kv/releases/download/v1.1.0/llama-cpp-precog-kv-v1.1.0.patch). **v1.0.0** includes the [initial SWAT patch](https://github.com/b-ostrov/PreCog-kv/blob/v1.0.0/patches/llama-cpp-precog-kv.patch) in the source archive.

Treat these as patches for compatible engine trees. See [engine build requirements](docs/llama-cpp.md#choose-a-matched-runtime-and-engine-build) before using them.

## Unreleased

- None yet.

### Shipped in v1.5.0
- Added production OpenAI proxy bridge for TensorFold v1.4.10+ (`precog_kv/tensorfold_bridge.py`) supporting both streaming and non-streaming `/v1/chat/completions`, exact chat-template `begin`-offset resolution, `thinking_budget` clamping against `max_tokens`, `<80 us` Exact-ID lexical guard, and automatic temp `.pckv` cleanup across two modes:
  - `--decider-mode spark`: Two-box Gatekeeper + `NativeMapperV3` pure post-RoPE BF16 `PCKV v1` teleportation (`precog_kv/spark_mapper_daemon.py` `/v1/teleport_pckv`, paired with upstream [ashhart/TensorFold#12032](https://github.com/ashhart/TensorFold/pull/12032)).
  - `--decider-mode ane`: Single-Mac zero-Spark mode running the full 32-layer Gatekeeper on Apple Neural Engine (`0` GPU/CPU ops) via native Swift `ane_bridge decider-pipe` with single-pass multi-readout (`~273 ms` p50, zero `coremltools`/`torch` runtime dependency).
- Upgraded `precog_kv/models.py`, `runtime.py`, and `spark_mapper_daemon.py` to support the unified `NativeMapperV3-6L` architecture (`316.7 MB` BF16) for `Qwen3.8-Flash-Next` (`B-ostrov/PreCogKV-Qwen3.8-Next-Flash-Decider-Flash-1.2`) alongside `Qwen4-35B-A3B`.
- Verified live on TensorFold v1.4.10 (`--parallel 2`, Apple M2 Ultra): `EXACT_BIT_MATCH=True` round-trip parity (dense & sparse), `13/13 (100%)` parity on unseen structured/OOD tasks (`2.67x` LAN / `~3.44x` est. 100GbE), and `<2%` single-Mac ANE ABBA contention (`+1.36%` projector / `-1.87%` full 32L continuous loop).
- Bumped `precog_kv.__version__` to `1.5.0`.

### Shipped in v1.4.0
- Added `ane_sidecar/` with static-shape CoreML exporters (`export_coreml.py` for 13 v2/v3 Projector & Mapper variants; `export_decider_ane.py` for all 32 layers of `pplx-decider-flash-v1.3` using exact zero-loop `C=16` Euler-Product Gated DeltaNet and `P^2 = P @ (I + P) - P`), Swift `MLComputePlan` + stride-safe `IOSurface` bridge (`ane_bridge.swift`), universal C/C++/Zig/Swift 4 KiB atomic seqlock (`seqlock.h`), end-to-end live Metal parity verifier (`run_full_ane_pipeline.py`), and honest ABBA contention harness (`bench_abba.py`).
- Added bounded `O(1)` lexical Exact-ID guard (`ane_sidecar/exact_id_guard.py`) routing high-entropy exact-ID / dense-numeric tables to native prefill (`Set-1: 15→16/16`, `Set-2: 10→13/16` vs Native `8/16`, `0` regressions).
- Hardened `precog_kv/runtime.py`, `proxy.py`, and `transport.py`: restricted aggressive DOM pruning to actual browser snapshots (protecting prose RAG docs), scoped `redundant_same_tool` to `same_tool_streak >= 2` (preserving 2-entity tool chains), forwarded `finish_reason`, `usage`, and `timings` cleanly, and added `max_tokens == 0` prefill passthrough.
- Added English guides for engine ports, model adaptation, Projector/Mapper training, and the standalone exact-ID stress benchmark (`docs/ane-sidecar-bench.md`, `BENCHMARKS.md#runtime-v140`).
- Aligned `precog_kv.__version__` (`1.4.0`) and `pyproject.toml` SPDX `Apache-2.0` metadata.

## Documenting a release

Record the Python runtime tag and version, exact engine base revision or fork commit, any additional patches and their application order, and the exact sender/receiver and weight bundle revisions. Include a clean-checkout build check, an inference smoke test for each supported pair, and the settings and baseline for any benchmark claim. Link those artifacts from the GitHub release and compatibility matrix.
