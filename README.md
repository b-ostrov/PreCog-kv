# PreCogKV

**Latent KV-cache steering and mapped prefill for language models.**

PreCogKV lets a small sender steer a larger receiver's next action or predict its KV cache for a long input. The reference runtime uses patched **llama.cpp** with published **Qwen** weight bundles, on a single machine or across a cluster.

[Run PreCogKV](docs/llama-cpp.md) · [Apple Silicon ANE sidecar](ane_sidecar/README.md) · [Port to another engine](docs/engine-integration.md) · [Train new weights](docs/training.md) · [Releases](CHANGELOG.md)

## How it works

<p align="center">
  <img src="assets/precog_kv_lattice.gif" alt="PreCogKV animation showing how a confident decision steers the receiver and an uncertain decision leaves room for reasoning" width="840">
</p>

The **Steering Projector** writes a small block of temporary KV slots to steer tool selection or direct answering. The **KV Mapper** predicts the receiver's cache for eligible long inputs to reduce native prefill. The **Gatekeeper** selects the route and can give the receiver a reasoning budget for turns that need native execution.

## Run the reference implementation

Use the [llama.cpp setup guide](docs/llama-cpp.md) with a compatible patched engine build, or run the [Apple Silicon Dormant-ANE sidecar](ane_sidecar/README.md) on M2/M3 Ultra. The [release matrix](CHANGELOG.md) links runtime tags, engine patches, and Hugging Face bundles. Runtime [v1.4.0](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.4.0) was benchmarked with **v2.0** weights for Qwen3.8 and **v3.0** weights for Qwen4.

## Reported results

The v1.3.0 release measured end-to-end latency for synthesis over a roughly 2.9K-token input with the Mapper on DGX Spark:

| Receiver | Native | PreCogKV | Speedup |
| --- | ---: | ---: | ---: |
| Qwen3.8-122B | 7.05 s | 3.18 s | **2.22×** |
| Qwen4-35B-A3B | 3.72 s | 2.57 s | **1.45×** |

The v1.4.0 release adds a 100%-ANE Apple Silicon sidecar (`0` GPU / `0` CPU compute fallbacks via `MLComputePlan`) verified on M3 Ultra alongside live `Qwen4-35B-A3B` Metal decode:

| ANE Component (M3 Ultra) | Placement | p50 Latency | Live Metal GPU Contention |
| --- | --- | ---: | ---: |
| Steering Projector (`OverrideHead` W8A16, `26.6 MB`) | `99 / 99` ANE ops | **`0.735 ms`** | `+0.13%` TTFT (`0%` decode loss) |
| Full 32L Gatekeeper (`pplx-decider-flash-v1.3`, `3.59 GB`) + Projector | `21,047 / 21,047` ANE ops | **`241.7 ms`** (`0` flips) | `+0.34%` prefill (continuous loop) |
| Chunked KV Mapper (`NativeMapperV3` `T=512`, `144 MB`) | `360 / 360` ANE ops | **`21.2 ms`** (`24.1K tok/s`) | One-shot burst recommended |

[Benchmark workloads, baselines, and ANE ABBA results](BENCHMARKS.md#runtime-v140) · [Full ANE sidecar report](docs/ane-sidecar-bench.md)

## Extend PreCogKV

- **Integrate an engine.** Validate cache insertion, sparse indexes, and cache ownership. The guide covers the llama.cpp reference and proposes integration points for vLLM, SGLang, and MLX. [Engine integration](docs/engine-integration.md)
- **Adapt a model pair.** Inspect the receiver's cache geometry and choose a sender and alignment strategy. The guide covers Qwen and proposed ports for DeepSeek, GLM, and Inkling. [Model adaptation](docs/model-adaptation.md)
- **Train the Projector and Mapper.** Capture teacher tensors, tune against receiver outputs, and evaluate on-policy distillation for exact tool calls. [Training workflow](docs/training.md)

```mermaid
flowchart TD
    S["Sender · decision and hidden states"]
    S --> P["Projector · virtual KV slots"]
    S --> M["Mapper · KV for long inputs"]
    P --> R["Receiver · replay and decode"]
    M --> R
```

[Reference architecture](ARCHITECTURE.md) · [Roadmap](ROADMAP.md)

## Research and license

PreCogKV builds on work on direct model-to-model communication through KV caches. [Cache-to-Cache](https://arxiv.org/abs/2510.03215) · [Swarm Telepathy](https://arxiv.org/abs/2610.15095)

```bibtex
@misc{precogkv2026,
  title = {PreCogKV: Precognitive KV-Cache Injection and Latent Prefill Teleportation},
  year  = {2026},
  url   = {https://github.com/b-ostrov/PreCog-kv}
}
```

[Apache 2.0](LICENSE)
