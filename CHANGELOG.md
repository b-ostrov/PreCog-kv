# PreCogKV releases

GitHub tags identify versions of the Python runtime. Hugging Face bundle versions identify trained Projector and Mapper weights. Use the exact Git tag when reproducing a release and select weights for the matching sender and receiver.

## Runtime releases

| Runtime | Weight bundles reported for this release | What shipped |
| --- | --- | --- |
| [v1.3.0](https://github.com/b-ostrov/precog-kv-llama/releases/tag/v1.3.0) | v2.0, v3.0 | On-Spark CUDA Mapper with binary transport, direct CUDA Decider, and the shared-slot/GPU-sampled MTP benchmark path. |
| [v1.2.1](https://github.com/b-ostrov/precog-kv-llama/releases/tag/v1.2.1) | v2.0, v3.0 | HTTP keep-alive, first-turn overlap, and restored query suffix for NativeMapperV3. |
| [v1.2.0](https://github.com/b-ostrov/precog-kv-llama/releases/tag/v1.2.0) | v3.0 introduced | Qwen4-35B support, NativeMapperV3, overlapped prefill, and reasoning budgets that preserve the rendered prefix. |
| [v1.1.0](https://github.com/b-ostrov/precog-kv-llama/releases/tag/v1.1.0) | v1.0 | SWAT MTP drafting, single-pass H-31 capture, and URL and truncation guards. |
| [v1.0.0](https://github.com/b-ostrov/precog-kv-llama/releases/tag/v1.0.0) | v1.0 | Initial Projector, Structured Mapper, format gate, and llama.cpp integration. |

The v1.2.1 and v1.3.0 tag snapshots both declare Python package version `1.2.0`. The package version inside those snapshots is therefore insufficient to identify which runtime was installed. Use the Git tag or commit when reporting results.

## Weight bundles

| Weights | Sender | Receiver | Artifacts |
| --- | --- | --- | --- |
| v3.0 | `pplx-decider-flash-v1.3` | `Qwen4-35B-A3B` | [Bundle](https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B), [config](https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B/blob/main/config.json), [checksums](https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B/blob/main/SHA256SUMS.txt) |
| v2.0 | `pplx-decider-flash-v1.2` | `Qwen3.8-Flash-Next` | [Bundle](https://huggingface.co/B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38), [config](https://huggingface.co/B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38/blob/main/config.json), [checksums](https://huggingface.co/B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38/blob/main/SHA256SUMS.txt) |
| v1.0 | `pplx-decider-flash-v1.2` | `Qwen3.8-Flash-Next` | [Bundle](https://huggingface.co/B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38), [config](https://huggingface.co/B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38/blob/main/config.json), [checksums](https://huggingface.co/B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38/blob/main/SHA256SUMS.txt) |

## Engine artifacts

- **v1.3.0** ships the [legacy SWAT patch](https://github.com/b-ostrov/precog-kv-llama/blob/v1.3.0/patches/llama-cpp-precog-kv.patch) and [Qwen4 integration patch](https://github.com/b-ostrov/precog-kv-llama/blob/v1.3.0/patches/llama-cpp-precog-kv-v3-qwen4.patch) in the source archive. The same paths are present at v1.2.0 and v1.2.1.
- **v1.1.0** includes a [downloadable SWAT patch](https://github.com/b-ostrov/precog-kv-llama/releases/download/v1.1.0/llama-cpp-precog-kv-v1.1.0.patch). **v1.0.0** includes the [initial SWAT patch](https://github.com/b-ostrov/precog-kv-llama/blob/v1.0.0/patches/llama-cpp-precog-kv.patch) in the source archive.

Treat these as patches for compatible engine trees. See [engine build requirements](docs/llama-cpp.md#choose-a-matched-runtime-and-engine-build) before using them.

## Unreleased

- Added English guides for engine ports, model adaptation, and Projector and Mapper training.
- Aligned the package version declaration with runtime v1.3.0 on the default branch and made the import and build metadata use a single value. Updated packaging metadata to declare the Apache-2.0 SPDX identifier.
- Updated the setup and release documentation with the available engine artifacts and the prerequisites for reproducing the benchmark setup.

## Documenting a release

Record the Python runtime tag and version, exact engine base revision or fork commit, any additional patches and their application order, and the exact sender/receiver and weight bundle revisions. Include a clean-checkout build check, an inference smoke test for each supported pair, and the settings and baseline for any benchmark claim. Link those artifacts from the GitHub release and compatibility matrix.
