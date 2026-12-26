# PreCogKV

**Latent KV-cache steering and mapped prefill for language models.**

PreCogKV lets a small sender steer a larger receiver's next action or predict its KV cache for a long input. The reference runtime supports patched **llama.cpp** (SWAT / Q8_0 Hadamard KV), **TensorFold** (`PCKV v1` pure BF16 Metal splice, [PR #12032](https://github.com/ashhart/TensorFold/pull/12032)), and **single-Mac Apple Silicon ANE** operation (zero external GPU required).

[Run PreCogKV](docs/llama-cpp.md) · [Apple Silicon ANE sidecar](ane_sidecar/README.md) · [Port to another engine](docs/engine-integration.md) · [Train new weights](docs/training.md) · [Training Agent Skill](skills/precog-kv-training/SKILL.md) · [Releases](CHANGELOG.md)

## How it works

<p align="center">
  <img src="assets/precog_kv_lattice.gif" alt="PreCogKV animation showing how a confident decision steers the receiver and an uncertain decision leaves room for reasoning" width="840">
</p>

The **Steering Projector** writes a small block of temporary KV slots to steer tool selection or direct answering. The **KV Mapper** predicts the receiver's cache for eligible long inputs to reduce native prefill. The **Gatekeeper** selects the route and can give the receiver a reasoning budget for turns that need native execution.

## Run the reference implementation

Use the [llama.cpp setup guide](docs/llama-cpp.md) with a compatible patched engine build, connect to **TensorFold** via `precog_kv/tensorfold_bridge.py` (`--decider-mode spark` or single-Mac `--decider-mode ane`), or run the [Apple Silicon Dormant-ANE sidecar](ane_sidecar/README.md) on M2/M3 Ultra. The [release matrix](CHANGELOG.md) links runtime tags, engine patches, and Hugging Face bundles. Runtime [v1.5.0](https://github.com/b-ostrov/PreCog-kv/releases/tag/v1.5.0) ships unified **v3 (`NativeMapperV3-6L`)** weights for [Qwen3.8-Flash-Next](https://huggingface.co/B-ostrov/PreCogKV-Qwen3.8-Next-Flash-Decider-Flash-1.2) alongside **v3.0** weights for [Qwen4-35B-A3B](https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B).

## Reported results

<p align="center">
  <img src="assets/chart_precog_v3_qwen38_matlab.png" alt="PreCogKV v3 production benchmarks across llama.cpp 44Q unseen suite, TensorFold v1.4.10 13-task shootout, and Single-Mac ANE ABBA contention" width="840">
</p>

### Unified `NativeMapperV3-6L` (`Qwen3.8-Flash-Next`, `316.7 MB` BF16 — 3.3× smaller than v2)

| Benchmark | Native `Qwen3.8-122B` | PreCogKV v2 (`1.05 GB`) | **PreCogKV v3 (`316.7 MB`)** |
| --- | ---: | ---: | ---: |
| Unseen 0%-overlap stress suite (`44` cases, `llama.cpp`, no guard) | `23/44` (`52.3%`) | `33/44` (`75.0%`) | **`41/44` (`93.2%`, `+40.9 pp`)** |
| Live TensorFold v1.4.10 Metal shootout (`13` unseen tasks, `3.1K–12.6K` tok) | `13/13` · `273.9s` | — | **`13/13` · `102.6s` (`2.67×` LAN / `~3.44×` 100GbE)** |

### Single-Mac Apple Silicon Dormant-ANE Sidecar (`0` GPU / `0` CPU ops)

| Target Engine & ANE Component | Placement | p50 Latency | Live Metal ABBA Delta (`OFF → ON`) |
| --- | --- | ---: | ---: |
| TensorFold v1.4.10 (`Qwen3.8`) · Projector `sidecar-loop` | `99 / 99` ANE ops | **`0.881 ms`** | Decode **`+1.36%`**, TTFT **`+0.54%`** |
| TensorFold v1.4.10 (`Qwen3.8`) · Full 32L Decider + Proj (`100%` loop) | `21,146` ANE ops | **`272.9 ms`** | Decode **`-1.87%`**, TTFT **`+0.69%`** |
| `llama.cpp` (`Qwen4-35B-A3B`) · Projector `sidecar-loop` (M3 Ultra) | `99 / 99` ANE ops | **`0.735 ms`** | Decode **`+2.05%`**, TTFT **`+0.13%`** |

[Benchmark workloads, baselines, and ABBA results](BENCHMARKS.md#runtime-v150) · [Full ANE sidecar report](docs/ane-sidecar-bench.md)

## Extend PreCogKV

- **Integrate an engine.** Validate cache insertion, sparse indexes, and cache ownership. The guide covers the llama.cpp reference and proposes integration points for vLLM, SGLang, and MLX. [Engine integration](docs/engine-integration.md)
- **Adapt a model pair.** Inspect the receiver's cache geometry and choose a sender and alignment strategy. The guide covers Qwen and proposed ports for DeepSeek, GLM, and Inkling. [Model adaptation](docs/model-adaptation.md)
- **Train the Projector and Mapper.** Capture teacher tensors, tune against receiver outputs, and evaluate on-policy distillation for exact tool calls. [Training workflow](docs/training.md) · [Agent Skill (`skills/precog-kv-training`)](skills/precog-kv-training/SKILL.md) — ready to load into Antigravity, Claude Code, Codex, or Cursor (`cp -r skills/precog-kv-training ~/.agents/skills/`).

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
