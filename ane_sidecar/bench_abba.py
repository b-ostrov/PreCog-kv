#!/usr/bin/env python3
"""Honest ABBA Contention Benchmark (Test B) & Single-Box vs Native Benchmark (Test C) on M3 Ultra.

Pins M3 Ultra's Metal GPU on live llama-server Qwen4-35B-A3B (and/or Qwen3.8) decode while
firing the Dormant-ANE sidecar continuously (IOSurface + 4 KiB atomic seqlock) in strict
OFF -> ON -> ON -> OFF (ABBA) order to cancel thermal drift. Zero Spark traffic!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

SYNTH_PROMPT_2900 = (
    "You are a systems architect analyzing a distributed GPU/Metal cluster telemetry dump.\n"
    "<document>\n"
    + "\n".join(
        f'{{"ts":"2026-12-22T10:{i//60:02d}:{i%60:02d}Z","node":"mac-ultra-{(i%4)+1}","lane":{i%8},'
        f'"qsa_layers":10,"gdn_layers":30,"kv_bytes_per_tok":23040,"decode_tps":{68.4 + (i%7)*0.3:.1f},'
        f'"ane_util_pct":0.0,"mem_bw_gbps":{742 + (i%19)},"status":"{"WARN" if i%29==0 else "OK"}",'
        f'"note":"steady state synthesis window sample {i}"}}'
        for i in range(62)
    )
    + "\n</document>\n"
    "Synthesize the key bottleneck patterns across all nodes, explain how memory bandwidth saturation "
    "affects decode throughput, and propose a concrete 4-point optimization plan in concise bullets."
)


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 180) -> dict[str, Any]:
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def run_decode_burst(base_url: str, model_id: str, n_reqs: int, max_tokens: int, prompt: str) -> list[dict[str, Any]]:
    rows = []
    for i in range(n_reqs):
        # Slightly vary prefix salt so KV prefix cache does NOT short-circuit prefill -> measures real prefill + decode!
        p = f"[run-{i}-{time.monotonic_ns()%100000}]\n" + prompt
        t0 = time.monotonic()
        resp = http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": p}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        wall_ms = (time.monotonic() - t0) * 1000.0
        tim = resp.get("timings") or {}
        usage = resp.get("usage") or {}
        rows.append({
            "req": i,
            "prompt_tokens": int(tim.get("prompt_n") or usage.get("prompt_tokens") or 0),
            "predicted_tokens": int(tim.get("predicted_n") or usage.get("completion_tokens") or 0),
            "prompt_ms": round(float(tim.get("prompt_ms") or 0.0), 2),
            "prompt_tps": round(float(tim.get("prompt_per_second") or 0.0), 2),
            "decode_ms": round(float(tim.get("predicted_ms") or 0.0), 2),
            "decode_tps": round(float(tim.get("predicted_per_second") or 0.0), 2),
            "wall_ms": round(wall_ms, 2),
        })
    return rows


def run_abba(
    base_url: str,
    model_id: str,
    ane_bridge: str,
    ane_model: str,
    n_reqs: int = 5,
    max_tokens: int = 192,
    sidecar_mode: str = "sidecar-loop",
    chain_proj: str = "",
    chain_seq_len: int = 256,
) -> dict[str, Any]:
    # Warmup 1 request
    _ = run_decode_burst(base_url, model_id, 1, 32, SYNTH_PROMPT_2900[:1200])

    phases = [("A1_OFF", False), ("B1_ON", True), ("B2_ON", True), ("A2_OFF", False)]
    phase_results: dict[str, Any] = {}

    for pname, ane_on in phases:
        proc = None
        if ane_on:
            if sidecar_mode == "chain-loop":
                cmd = [
                    ane_bridge, "chain-loop", ane_model,
                    "--proj", chain_proj,
                    "--seq-len", str(chain_seq_len),
                    "--duration", "180",
                ]
            else:
                cmd = [ane_bridge, "sidecar-loop", ane_model, "--duration", "120"]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if sidecar_mode == "chain-loop":
                # Wait until all 8x4L ANE stages + projector finish loading & warmup!
                assert proc.stderr is not None
                for line in proc.stderr:
                    if "CHAIN_READY" in line:
                        break
            else:
                time.sleep(1.0)  # allow warmup inside sidecar-loop to finish before Metal burst begins

        t0 = time.monotonic()
        burst = run_decode_burst(base_url, model_id, n_reqs, max_tokens, SYNTH_PROMPT_2900)
        burst_s = time.monotonic() - t0

        ane_info = None
        if proc is not None:
            # Wait briefly or read final summary if short; better: launch fixed-duration matching burst!
            proc.terminate()
            try:
                out, err = proc.communicate(timeout=3)
            except Exception:
                proc.kill()
                out, err = proc.communicate()
            ane_info = {"terminated_after_s": round(burst_s, 2), "stdout": out.strip()[-200:]}

        mean_dec = sum(r["decode_tps"] for r in burst) / len(burst)
        mean_pref = sum(r["prompt_tps"] for r in burst) / len(burst)
        mean_ttft = sum(r["prompt_ms"] for r in burst) / len(burst)
        phase_results[pname] = {
            "ane_on": ane_on,
            "mean_decode_tps": round(mean_dec, 2),
            "mean_prompt_tps": round(mean_pref, 2),
            "mean_ttft_ms": round(mean_ttft, 2),
            "reqs": burst,
            "ane": ane_info,
        }
        print(
            f"[ABBA {pname:6s}] model={model_id} | decode={mean_dec:6.2f} tok/s | "
            f"prefill={mean_pref:7.1f} tok/s | TTFT={mean_ttft:6.1f} ms",
            flush=True,
        )

    off_dec = 0.5 * (phase_results["A1_OFF"]["mean_decode_tps"] + phase_results["A2_OFF"]["mean_decode_tps"])
    on_dec = 0.5 * (phase_results["B1_ON"]["mean_decode_tps"] + phase_results["B2_ON"]["mean_decode_tps"])
    dec_delta_pct = (on_dec - off_dec) / max(1e-6, off_dec) * 100.0

    off_ttft = 0.5 * (phase_results["A1_OFF"]["mean_ttft_ms"] + phase_results["A2_OFF"]["mean_ttft_ms"])
    on_ttft = 0.5 * (phase_results["B1_ON"]["mean_ttft_ms"] + phase_results["B2_ON"]["mean_ttft_ms"])
    ttft_delta_pct = (on_ttft - off_ttft) / max(1e-6, off_ttft) * 100.0

    summary = {
        "metal_model": model_id,
        "ane_model": Path(ane_model).name,
        "off_mean_decode_tps": round(off_dec, 2),
        "on_mean_decode_tps": round(on_dec, 2),
        "decode_delta_pct": round(dec_delta_pct, 2),
        "off_mean_ttft_ms": round(off_ttft, 2),
        "on_mean_ttft_ms": round(on_ttft, 2),
        "ttft_delta_pct": round(ttft_delta_pct, 2),
        "passes_lt_2pct_target": abs(dec_delta_pct) < 2.0,
        "phases": phase_results,
    }
    print(
        f"\n[ABBA SUMMARY] {model_id} + {Path(ane_model).name}: "
        f"decode OFF={off_dec:.2f} vs ON={on_dec:.2f} tok/s ({dec_delta_pct:+.2f}%) | "
        f"TTFT OFF={off_ttft:.1f} vs ON={on_ttft:.1f} ms ({ttft_delta_pct:+.2f}%) | "
        f"PASS(<2%)={summary['passes_lt_2pct_target']}\n",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8090")
    ap.add_argument("--model", default="qwen4-35b-a3b-mtp")
    ap.add_argument("--ane-bridge", required=True)
    ap.add_argument("--ane-model", required=True)
    ap.add_argument("--n-reqs", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--sidecar-mode", default="sidecar-loop", choices=["sidecar-loop", "chain-loop"])
    ap.add_argument("--chain-proj", default="")
    ap.add_argument("--chain-seq-len", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res = run_abba(
        args.base_url, args.model, args.ane_bridge, args.ane_model,
        args.n_reqs, args.max_tokens,
        sidecar_mode=args.sidecar_mode, chain_proj=args.chain_proj, chain_seq_len=args.chain_seq_len,
    )
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
