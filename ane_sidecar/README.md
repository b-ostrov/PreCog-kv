# PreCogKV Apple Silicon Dormant-ANE Sidecar

Runs PreCogKV's **Steering Projector**, **KV Mapper**, **Exact-ID Guard**, and full **32-layer `pplx-decider-flash-v1.3` Gatekeeper/Sender (`Qwen3.5-4B` Gated DeltaNet)** on Apple Silicon's idle Neural Engine (ANE) via static-shape CoreML, page-aligned `IOSurface`, and a 4 KiB lock-free atomic seqlock — without competing with the Metal GPU decode loop.

Full benchmark methodology and raw M2 Ultra / M3 Ultra measurements: [docs/ane-sidecar-bench.md](../docs/ane-sidecar-bench.md).

## Key Results (M3 Ultra, Zero GPU Ops)

- **Split-Fast Steering Projector (`v3_qwen4_projector_override_int8`, `26.6 MB`):** `99/99` ANE ops (100%), **`0.735 ms`** p50, **`0.9991`** FP32 cosine (`0.999999` in FP16), **`+0.13%` TTFT / `0%` decode slowdown** under live `Qwen4-35B-A3B` Metal load.
- **Full 32-Layer Gatekeeper (`pplx-decider-flash-v1.3` 4.84B Gated DeltaNet + FullAttn + Readout, `8 × 4L` W8A16):** **`21,047 / 21,047` ANE ops (100%)**, **`240.92 ms`** p50 (`241.74 ms` E2E with Projector, `0.2 ms` p90 jitter), **`6/6` exact match (`0` routing flips)** vs live Metal `pplx-decider-flash-v1.3-Q8_0`, and **`0.34%`** deterministic Metal GPU prefill contention under continuous 100%-duty-cycle hammering.
- **One-Shot Chunked KV Mapper (`NativeMapperV3` `T=512` W8A16, `144 MB`):** `360/360` ANE ops (100%), **`21.2 ms`** (`24.1K tok/s`).
- **Exact-ID Lexical Guard (`exact_id_guard.py`):** `< 2 µs` on prose (`0.04 µs` short chat); lifts unseen 1-char decoy Set-1 `15 → 16/16 (100%)` and Set-2 `10 → 13/16` (vs Native `8/16`, `0` regressions).

## Requirements

- macOS 15+ on Apple Silicon (tested on M2 Ultra and M3 Ultra) with Swift CLI tools (`swiftc`)
- Python 3.11+ with `coremltools>=9.0`, `torch>=2.5`, `safetensors`, `numpy`, `tokenizers`
- Downloaded Hugging Face bundles:
  - [`B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B`](https://huggingface.co/B-ostrov/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B)
  - [`B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38`](https://huggingface.co/B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38)
  - `perplexity-ai/pplx-decider-flash-v1.3` (for full 32-layer ANE Decider export)

## Quickstart

### 1. Build the Native Swift IOSurface + Seqlock Bridge

```bash
cd ane_sidecar
swiftc -O -import-objc-header seqlock.h ane_bridge.swift \
  -framework CoreML -framework IOSurface -framework CoreVideo -framework Foundation \
  -o ane_bridge
```

`seqlock.h` exposes a plain C ABI (`__atomic_load_n` / `__atomic_store_n`, 4 KiB page-aligned struct) ready for direct import in `llama.cpp` C/C++ or TensorFold Zig (`@cImport`).

### 2. Export Projectors & KV Mappers to Static-Shape CoreML

```bash
python3 export_coreml.py \
  --v3-bundle /path/to/PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B \
  --v2-bundle /path/to/PreCogKV-v2.0-Decider4B-Qwen38
```

Verify 100% ANE placement (`--strict-ane` fails on any CPU/GPU fallback) and benchmark latency:

```bash
./ane_bridge inspect models/v3_qwen4_projector_override_int8.mlpackage --strict-ane
./ane_bridge bench   models/v3_qwen4_projector_override_int8.mlpackage --unit ane --iters 200
```

### 3. Export & Verify the Full 32-Layer ANE Decider v1.3 (`GatedDeltaNet`)

```bash
python3 export_decider_ane.py --mode full32 --quant int8 --seq-len 256
./ane_bridge inspect models_decider/decider_v13_s7_L28_32_T256_int8.mlpackage --strict-ane
./ane_bridge chain-bench models_decider \
  --proj models/v3_qwen4_projector_override_int8.mlpackage \
  --seq-len 256 --iters 15
```

Run end-to-end decision parity against a live `llama-server` Metal Decider v1.3:

```bash
python3 run_full_ane_pipeline.py --metal-decider-url http://127.0.0.1:54682
```

### 4. Reproduce the Honest Live Metal ABBA Contention Benchmark

```bash
# SRAM-resident Steering Projector (26.6 MB) vs live Metal Qwen4-35B-A3B
python3 bench_abba.py \
  --base-url http://127.0.0.1:8090 --model qwen4-35b-a3b-mtp \
  --ane-bridge ./ane_bridge \
  --ane-model models/v3_qwen4_projector_override_int8.mlpackage \
  --out abba_qwen4_proj_int8.json

# Full 32-layer ANE Decider + Projector 100% continuous loop vs live Metal Qwen4-35B-A3B
python3 bench_abba.py \
  --base-url http://127.0.0.1:8090 --model qwen4-35b-a3b-mtp \
  --ane-bridge ./ane_bridge --ane-model models_decider \
  --sidecar-mode chain-loop \
  --chain-proj models/v3_qwen4_projector_override_int8.mlpackage \
  --out abba_m3_qwen4_decider32L_proj.json
```

## Files

- [`seqlock.h`](seqlock.h) — 4 KiB page-aligned lock-free C/C++/Zig/Swift seqlock header + exact-ID flag bitmask.
- [`ane_bridge.swift`](ane_bridge.swift) — Native CoreML `MLComputePlan` verifier, stride-safe `IOSurface` harness, latency bench, and continuous sidecar/chain stress loops.
- [`export_coreml.py`](export_coreml.py) — Exports all 13 static-shape FP16/W8A16 Projectors and KV Mappers (`v2` Qwen3.8 + `v3` Qwen4-35B).
- [`export_decider_ane.py`](export_decider_ane.py) — Exports all 32 layers of `pplx-decider-flash-v1.3` using exact Euler-Product `C=16` Gated DeltaNet + `P^2 = P@(I+P)-P`.
- [`run_full_ane_pipeline.py`](run_full_ane_pipeline.py) — End-to-end 32L ANE Gatekeeper + ANE Steering Projector runner and live Metal parity verifier.
- [`exact_id_guard.py`](exact_id_guard.py) — Bounded `O(1)` head+tail lexical Exact-ID / dense-numeric guard.
- [`bench_abba.py`](bench_abba.py) — Strict `OFF → ON → ON → OFF` live Metal GPU contention benchmark harness + saved M3 Ultra raw JSON results (`abba_*.json`).
