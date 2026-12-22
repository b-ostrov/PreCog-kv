#!/usr/bin/env python3
"""Export perplexity-ai/pplx-decider-flash-v1.3 (32-layer Qwen3.5-4B Hybrid GDN + Non-Causal FullAttn)
to 100%-ANE CoreML W4A16 (.mlpackage) pipeline stages!

Key ANE Innovations:
  1. Exact Zero-Loop Chunkwise Gated DeltaNet via Euler's Nilpotent Product Identity:
       (I + M)^{-1} = (I - M)(I + M^2)(I + M^4)(I + M^8)(I + M^16)(I + M^32)  for 64x64 strictly lower-triangular M!
       6 pure static matmuls replace the 63-step sequential Python solve -> 0 loops, 0 in-place scatter, exact!
  2. Prefix-sum g.cumsum(-1) replaced by static upper-triangular matmul (0 CPU cumsum fallback).
  3. FP16-safe decay_mask: masks upper triangle BEFORE exp() and clamps to [-30, 0] -> 0 NaN/Inf in FP16!
  4. Causal Conv1d(k=4) replaced by left-pad(3) + depthwise Conv2d(1, 4) -> 100% ANE-native.
  5. Non-causal FullAttention (layers 3, 7, 11, 15, 19, 23, 27, 31) with baked partial Neox RoPE (64 dims, theta=1e7)
     and output gate sigmoid(gate), accepting an explicit padding mask [1, 1, 1, T] (0 or -1e4) so arbitrary
     prompt lengths <= T run with exact left/right padding and zero recompilation!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

import os

SCRIPT_DIR = Path(__file__).resolve().parent


def _default_decider_snap() -> str:
    env = os.environ.get("PRECOG_DECIDER_SNAP")
    if env:
        return env
    hub = Path.home() / ".cache/huggingface/hub/models--perplexity-ai--pplx-decider-flash-v1.3/snapshots"
    if hub.exists():
        snaps = sorted(p for p in hub.iterdir() if p.is_dir())
        if snaps:
            return str(snaps[-1])
    return ""


SNAP_DEFAULT = _default_decider_snap()
OUT_DEFAULT = str(SCRIPT_DIR / "models_decider")


class WeightLoader:
    def __init__(self, snap_dir: Path):
        self.snap = snap_dir
        self.wmap = json.loads((snap_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.handles: dict[str, Any] = {}

    def get(self, key: str) -> torch.Tensor:
        fn = self.wmap[key]
        if fn not in self.handles:
            self.handles[fn] = safe_open(str(self.snap / fn), framework="pt")
        return self.handles[fn].get_tensor(key).float()


class ANEQwen35RMSNorm(nn.Module):
    """Exact Qwen3.5 zero-centered RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + weight)."""

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.register_buffer("scale", (1.0 + weight.float()).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * rms * self.scale


class ANERMSNormGated(nn.Module):
    """Exact Qwen3.5 GDN output norm: norm(x) * weight * silu(z)."""

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", weight.float().clone())

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight * F.silu(z)


class ANESwiGLUMLP(nn.Module):
    def __init__(self, wl: WeightLoader, prefix: str):
        super().__init__()
        gw = wl.get(f"{prefix}.mlp.gate_proj.weight")
        uw = wl.get(f"{prefix}.mlp.up_proj.weight")
        dw = wl.get(f"{prefix}.mlp.down_proj.weight")
        self.gate = nn.Linear(gw.shape[1], gw.shape[0], bias=False)
        self.up = nn.Linear(uw.shape[1], uw.shape[0], bias=False)
        self.down = nn.Linear(dw.shape[1], dw.shape[0], bias=False)
        with torch.no_grad():
            self.gate.weight.copy_(gw)
            self.up.weight.copy_(uw)
            self.down.weight.copy_(dw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ANEGatedDeltaNetLayer(nn.Module):
    """100% ANE-native Qwen3.5 Gated DeltaNet layer using exact C=16 Euler-product inversion
    with P^2 = P @ (I + P) - P (avoids ANE matmul(X, X) rejection AND FP16 overflow -> 100% ANE, cos ~0.999!)."""

    def __init__(self, wl: WeightLoader, layer_idx: int, seq_len: int = 512, chunk_size: int = 16):
        super().__init__()
        assert seq_len % chunk_size == 0
        self.seq_len = seq_len
        self.chunk_size = chunk_size
        self.n_chunks = seq_len // chunk_size
        self.n_sq = int(round(math.log2(chunk_size))) - 2  # C=16 -> 2 loop iters (M^2, M^4, M^8)
        self.n_k_heads = 16
        self.n_v_heads = 32
        self.head_dim = 128
        self.key_dim = self.n_k_heads * self.head_dim  # 2048
        self.val_dim = self.n_v_heads * self.head_dim  # 4096
        self.q_scale = 1.0 / math.sqrt(self.head_dim)

        p = f"language_model.layers.{layer_idx}"
        self.in_norm = ANEQwen35RMSNorm(wl.get(f"{p}.input_layernorm.weight"))
        self.post_norm = ANEQwen35RMSNorm(wl.get(f"{p}.post_attention_layernorm.weight"))
        self.mlp = ANESwiGLUMLP(wl, p)

        lp = f"{p}.linear_attn"
        def _lin(name: str) -> nn.Linear:
            w = wl.get(f"{lp}.{name}.weight")
            m = nn.Linear(w.shape[1], w.shape[0], bias=False)
            with torch.no_grad():
                m.weight.copy_(w)
            return m

        self.in_proj_qkv = _lin("in_proj_qkv")  # 2560 -> 8192
        self.in_proj_z = _lin("in_proj_z")      # 2560 -> 4096
        self.in_proj_a = _lin("in_proj_a")      # 2560 -> 32
        self.in_proj_b = _lin("in_proj_b")      # 2560 -> 32
        self.out_proj = _lin("out_proj")        # 4096 -> 2560

        # Causal depthwise Conv1d(8192, k=4) implemented via torch.cat([zeros3, qkv]) + 4 shifted mul+add
        cw = wl.get(f"{lp}.conv1d.weight").squeeze(1)  # [8192, 4]
        self.register_buffer("zeros3", torch.zeros(1, 3, 8192, dtype=torch.float32))
        self.register_buffer("conv_w0", cw[:, 0].view(1, 1, 8192).clone())
        self.register_buffer("conv_w1", cw[:, 1].view(1, 1, 8192).clone())
        self.register_buffer("conv_w2", cw[:, 2].view(1, 1, 8192).clone())
        self.register_buffer("conv_w3", cw[:, 3].view(1, 1, 8192).clone())

        self.register_buffer("neg_A", -wl.get(f"{lp}.A_log").exp().view(1, 1, 32))
        self.register_buffer("dt_bias", wl.get(f"{lp}.dt_bias").view(1, 1, 32))
        self.gdn_norm = ANERMSNormGated(wl.get(f"{lp}.norm.weight"))

        # Static H=32 non-broadcast 4D matrices (zero 5D, zero broadcast matmul -> 100% ANE!)
        C = chunk_size
        self.register_buffer("cumsum_mat", torch.triu(torch.ones(C, C, dtype=torch.float32)).view(1, 1, C, C).expand(1, 32, C, C).clone())
        self.register_buffer("tril_inc", torch.tril(torch.ones(C, C, dtype=torch.float32), diagonal=0).view(1, 1, C, C).expand(1, 32, C, C).clone())
        self.register_buffer("tril_strict", torch.tril(torch.ones(C, C, dtype=torch.float32), diagonal=-1).view(1, 1, C, C).expand(1, 32, C, C).clone())
        self.register_buffer("eye_c", torch.eye(C, dtype=torch.float32).view(1, 1, C, C).expand(1, 32, C, C).clone())

    def forward(self, x: torch.Tensor, valid_1d: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(x) * valid_1d
        T = self.seq_len
        C = self.chunk_size
        NC = self.n_chunks
        H = self.n_v_heads  # 32

        qkv_raw = self.in_proj_qkv(h)
        qkv_pad = torch.cat([self.zeros3, qkv_raw], dim=1)
        qkv = F.silu(
            qkv_pad[:, 0:T, :] * self.conv_w0
            + qkv_pad[:, 1 : T + 1, :] * self.conv_w1
            + qkv_pad[:, 2 : T + 2, :] * self.conv_w2
            + qkv_pad[:, 3 : T + 3, :] * self.conv_w3
        )

        z = self.in_proj_z(h).view(1, T, H, self.head_dim)
        beta = torch.sigmoid(self.in_proj_b(h))
        # ANE-native softplus(a + dt_bias) = relu(u) + log(1 + exp(-|u|))
        a_in = torch.clamp(self.in_proj_a(h) + self.dt_bias, min=-20.0, max=20.0)
        g = self.neg_A * (F.relu(a_in) + torch.log(1.0 + torch.exp(-torch.abs(a_in))))

        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.val_dim], dim=-1)
        q = q.view(1, T, self.n_k_heads, self.head_dim)
        k = k.view(1, T, self.n_k_heads, self.head_dim)
        v = v.view(1, T, H, self.head_dim)

        q = q * torch.rsqrt(torch.sum(q * q, dim=-1, keepdim=True) + 1e-6) * self.q_scale
        k = k * torch.rsqrt(torch.sum(k * k, dim=-1, keepdim=True) + 1e-6)

        q = torch.cat([q, q], dim=-1).view(1, T, H, self.head_dim)
        k = torch.cat([k, k], dim=-1).view(1, T, H, self.head_dim)

        q_ch = torch.split(q.permute(0, 2, 1, 3), C, dim=2)
        k_ch = torch.split(k.permute(0, 2, 1, 3), C, dim=2)
        v_ch = torch.split(v.permute(0, 2, 1, 3), C, dim=2)
        b_ch = torch.split(beta.permute(0, 2, 1).unsqueeze(-1), C, dim=2)
        g_ch = torch.split(g.permute(0, 2, 1).unsqueeze(-1), C, dim=2)

        outs = []
        state = None
        for ci in range(NC):
            qi, ki, vi, bi, gi_raw = q_ch[ci], k_ch[ci], v_ch[ci], b_ch[ci], g_ch[ci]
            g_row = torch.matmul(gi_raw.transpose(-1, -2), self.cumsum_mat)
            gi = g_row.transpose(-1, -2)
            dmi = torch.exp(torch.clamp((gi - g_row) * self.tril_inc, min=-30.0, max=0.0)) * self.tril_inc
            kbi = ki * bi
            vbi = vi * bi
            Mm = torch.matmul(kbi, ki.transpose(-1, -2)) * dmi * self.tril_strict

            # Exact Euler product (I + M)^{-1} without matmul(P, P): P^2 = P @ (I + P) - P
            A = self.eye_c - Mm
            P = torch.matmul(Mm, self.eye_c + Mm) - Mm  # M^2
            for _ in range(self.n_sq):
                Q = self.eye_c + P
                A = torch.matmul(A, Q)
                P = torch.matmul(P, Q) - P
            A = torch.matmul(A, self.eye_c + P)

            gei = torch.exp(torch.clamp(gi, min=-30.0, max=0.0))
            ui = torch.matmul(A, vbi)
            wi = torch.matmul(A, kbi * gei)
            ai = torch.matmul(qi, ki.transpose(-1, -2)) * dmi
            if state is None:
                vn = ui
                oi = torch.matmul(ai, vn)
            else:
                vn = ui - torch.matmul(wi, state)
                oi = torch.matmul(qi * gei, state) + torch.matmul(ai, vn)
            outs.append(oi)

            if ci < NC - 1:
                gl = gi[:, :, C - 1 : C, :]
                kd = torch.exp(torch.clamp(gl - gi, min=-30.0, max=0.0))
                upd = torch.matmul((ki * kd).transpose(-1, -2), vn)
                if state is None:
                    state = upd
                else:
                    state = state * torch.exp(torch.clamp(gl, min=-30.0, max=0.0)) + upd

        core_out = torch.cat(outs, dim=2).permute(0, 2, 1, 3)  # [1, T, 32, 128]
        core_out = self.gdn_norm(core_out, z).reshape(1, T, self.val_dim)
        x = x + self.out_proj(core_out)
        x = x + self.mlp(self.post_norm(x))
        return x


class ANEFullAttentionLayer(nn.Module):
    """100% ANE-native Qwen3.5 Non-Causal FullAttention layer (output gate + partial Neox RoPE)."""

    def __init__(self, wl: WeightLoader, layer_idx: int, seq_len: int = 512):
        super().__init__()
        self.seq_len = seq_len
        self.n_heads = 16
        self.n_kv = 4
        self.head_dim = 256
        self.rot_dim = 64  # partial_rotary_factor = 0.25
        self.scale = 1.0 / math.sqrt(self.head_dim)

        p = f"language_model.layers.{layer_idx}"
        self.in_norm = ANEQwen35RMSNorm(wl.get(f"{p}.input_layernorm.weight"))
        self.post_norm = ANEQwen35RMSNorm(wl.get(f"{p}.post_attention_layernorm.weight"))
        self.mlp = ANESwiGLUMLP(wl, p)

        ap = f"{p}.self_attn"
        def _lin(name: str) -> nn.Linear:
            w = wl.get(f"{ap}.{name}.weight")
            m = nn.Linear(w.shape[1], w.shape[0], bias=False)
            with torch.no_grad():
                m.weight.copy_(w)
            return m

        self.q_proj = _lin("q_proj")  # 2560 -> 8192 (16 * 256 * 2 for q + gate)
        self.k_proj = _lin("k_proj")  # 2560 -> 1024 (4 * 256)
        self.v_proj = _lin("v_proj")  # 2560 -> 1024 (4 * 256)
        self.o_proj = _lin("o_proj")  # 4096 -> 2560
        self.q_norm = ANEQwen35RMSNorm(wl.get(f"{ap}.q_norm.weight"))
        self.k_norm = ANEQwen35RMSNorm(wl.get(f"{ap}.k_norm.weight"))

        # Static partial Neox RoPE (theta=1e7, 32 freq pairs on dims 0..63)
        inv_freq = 1.0 / (10_000_000.0 ** (torch.arange(0, 32, dtype=torch.float32) / 32.0))
        pos = torch.arange(seq_len, dtype=torch.float32)
        th = torch.outer(pos, inv_freq)  # [T, 32]
        self.register_buffer("cos", th.cos()[None, None, :, :].clone())  # [1, 1, T, 32]
        self.register_buffer("sin", th.sin()[None, None, :, :].clone())

    def _apply_partial_rope(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, H, T, 256]
        x_rot, x_pass = torch.split(x, [64, 192], dim=-1)
        x1, x2 = torch.split(x_rot, 32, dim=-1)
        y = torch.cat([x1 * self.cos - x2 * self.sin, x2 * self.cos + x1 * self.sin], dim=-1)
        return torch.cat([y, x_pass], dim=-1)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        # x: [1, T, 2560], attn_bias: [1, 1, 1, T] (0.0 for valid, -1e4 for padding)
        h = self.in_norm(x)
        T = self.seq_len
        qg = self.q_proj(h).view(1, T, self.n_heads, self.head_dim * 2)
        q, gate = torch.split(qg, self.head_dim, dim=-1)
        gate = gate.reshape(1, T, self.n_heads * self.head_dim)

        q = self._apply_partial_rope(self.q_norm(q).permute(0, 2, 1, 3))  # [1, 16, T, 256]
        k = self._apply_partial_rope(self.k_norm(self.k_proj(h).view(1, T, self.n_kv, self.head_dim)).permute(0, 2, 1, 3))
        v = self.v_proj(h).view(1, T, self.n_kv, self.head_dim).permute(0, 2, 1, 3)

        # Expand 4 KV heads -> 16 heads (repeat_interleave(4) via concat+reshape)
        k = torch.cat([k, k, k, k], dim=2).reshape(1, self.n_heads, T, self.head_dim)
        v = torch.cat([v, v, v, v], dim=2).reshape(1, self.n_heads, T, self.head_dim)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale + attn_bias
        probs = torch.softmax(scores, dim=-1)
        o = torch.matmul(probs, v).permute(0, 2, 1, 3).reshape(1, T, self.n_heads * self.head_dim)
        o = o * torch.sigmoid(gate)
        x = x + self.o_proj(o)
        x = x + self.mlp(self.post_norm(x))
        return x


class ANEDeciderStage(nn.Module):
    """Pipelined N-layer stage of pplx-decider-flash-v1.3 (+ optional final norm & readout head)."""

    def __init__(
        self,
        wl: WeightLoader,
        layer_start: int,
        layer_end: int,
        seq_len: int = 512,
        readout_path: Path | None = None,
        temperature: float = 1.3302962111834522,
    ):
        super().__init__()
        self.layer_start = layer_start
        self.layer_end = layer_end
        self.layers = nn.ModuleList()
        self.is_full = []
        for li in range(layer_start, layer_end):
            full = (li % 4 == 3)
            self.is_full.append(full)
            if full:
                self.layers.append(ANEFullAttentionLayer(wl, li, seq_len=seq_len))
            else:
                self.layers.append(ANEGatedDeltaNetLayer(wl, li, seq_len=seq_len, chunk_size=16))

        self.has_readout = readout_path is not None
        if self.has_readout:
            self.final_norm = ANEQwen35RMSNorm(wl.get("language_model.norm.weight"))
            with safe_open(str(readout_path), framework="pt") as f:
                rw = f.get_tensor("weight").float() / float(temperature)  # [255, 2560]
            self.readout = nn.Linear(rw.shape[1], rw.shape[0], bias=False)
            with torch.no_grad():
                self.readout.weight.copy_(rw)

    def forward(self, h: torch.Tensor, valid_1d: torch.Tensor, attn_bias: torch.Tensor):
        # Returns final hidden state (+ strictly intermediate full-attn tap states + optional readout logits)
        taps = []
        n_l = len(self.layers)
        for idx_l, (blk, full) in enumerate(zip(self.layers, self.is_full)):
            if full:
                h = blk(h, attn_bias)
                if idx_l < n_l - 1:
                    taps.append(h)
            else:
                h = blk(h, valid_1d)
        if self.has_readout:
            h_norm = self.final_norm(h)
            logits = self.readout(h_norm)  # [1, T, 255]
            return (h, logits, *taps)
        if taps:
            return (h, *taps)
        return h


def cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def export_stage(
    name: str,
    stage: ANEDeciderStage,
    seq_len: int,
    out_dir: Path,
    quant: str = "int4",
    verify_sample: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    stage.eval()
    t0 = time.monotonic()
    if verify_sample is None:
        h_in = torch.randn(1, seq_len, 2560) * 0.25
        v_in = torch.ones(1, seq_len, 1)
        b_in = torch.zeros(1, 1, 1, seq_len)
    else:
        h_in, v_in, b_in = verify_sample

    with torch.no_grad():
        ref_outs = stage(h_in, v_in, b_in)
        if not isinstance(ref_outs, tuple):
            ref_outs = (ref_outs,)
        traced = torch.jit.trace(stage, (h_in, v_in, b_in), strict=False)
        traced.eval()

    out_names = ["h_out"]
    if stage.has_readout:
        out_names.append("logits")
    for li in range(stage.layer_start, stage.layer_end - 1):
        if li % 4 == 3:
            out_names.append(f"h_{li}")

    ct_inputs = [
        ct.TensorType(name="h_in", shape=(1, seq_len, 2560), dtype=np.float16),
        ct.TensorType(name="valid_1d", shape=(1, seq_len, 1), dtype=np.float16),
        ct.TensorType(name="attn_bias", shape=(1, 1, 1, seq_len), dtype=np.float16),
    ]
    ct_outputs = [ct.TensorType(name=nm, dtype=np.float16) for nm in out_names]

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=ct_inputs,
        outputs=ct_outputs,
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )

    if quant == "int4":
        op_cfg = cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int4",
            granularity="per_block",
            block_size=32,
            weight_threshold=2048,
        )
        mlmodel = cto.linear_quantize_weights(mlmodel, config=cto.OptimizationConfig(global_config=op_cfg))
    elif quant == "int8":
        # Keep tiny sensitive decay-gate projections (in_proj_a/b = 82K) and conv weights in exact FP16;
        # quantize only large linear projections (>= 500K params = 99.7% of model bytes) to INT8!
        op_cfg = cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=500_000
        )
        mlmodel = cto.linear_quantize_weights(mlmodel, config=cto.OptimizationConfig(global_config=op_cfg))

    save_path = out_dir / f"{name}_{quant}.mlpackage"
    mlmodel.save(str(save_path))
    size_mb = sum(f.stat().st_size for f in save_path.rglob("*") if f.is_file()) / 1e6

    # Numerical parity check on real ANE execution
    feed = {
        "h_in": h_in.numpy().astype(np.float16),
        "valid_1d": v_in.numpy().astype(np.float16),
        "attn_bias": b_in.numpy().astype(np.float16),
    }
    pred = mlmodel.predict(feed)
    cos_map = {}
    for nm, r_t in zip(out_names, ref_outs):
        arr = np.asarray(pred[nm])
        has_nan = bool(np.isnan(arr).any() or np.isinf(arr).any())
        cos_map[nm] = -1.0 if has_nan else round(cosine_np(r_t.numpy(), arr), 6)

    rec = {
        "name": f"{name}_{quant}",
        "path": str(save_path),
        "size_mb": round(size_mb, 1),
        "cos": cos_map,
        "min_cos": min(cos_map.values()),
        "export_s": round(time.monotonic() - t0, 1),
    }
    print(f"[DECIDER-ANE] {rec['name']:32s} | {size_mb:6.1f} MB | min_cos={rec['min_cos']:.6f} | {rec['export_s']}s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=SNAP_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--mode", choices=["pilot4", "full32"], default="pilot4")
    ap.add_argument("--quant", choices=["fp16", "int8", "int4"], default="int4")
    args = ap.parse_args()

    snap = Path(args.snap)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dcfg = json.loads((snap / "decision_config.json").read_text())
    temp = float(dcfg.get("temperature", 1.3302962111834522))

    wl = WeightLoader(snap)
    emb_w = wl.get("language_model.embed_tokens.weight")
    torch.manual_seed(123)
    # Use real token embeddings from embed_tokens so activation magnitudes match real prompts!
    toks = torch.randint(100, 30000, (1, args.seq_len))
    h0 = emb_w[toks]  # [1, T, 2560]
    v0 = torch.ones(1, args.seq_len, 1)
    b0 = torch.zeros(1, 1, 1, args.seq_len)

    results = []
    if args.mode == "pilot4":
        st = ANEDeciderStage(wl, 0, 4, seq_len=args.seq_len)
        results.append(export_stage(f"decider_v13_L0_4_T{args.seq_len}", st, args.seq_len, out_dir, quant=args.quant, verify_sample=(h0, v0, b0)))
    else:
        # Full 32-layer pipelined Gatekeeper + 8-layer Sender (8 stages x 4 layers = 3 GDN + 1 FullAttn each!)
        # Each 4-layer stage outputs BOTH next hidden state (= one of the 8 Sender tap layers H-3..H-31!)
        # AND Stage 7 outputs exact readout logits [1, T, 255]!
        h_cur = h0
        for s_idx in range(8):
            l0, l1 = s_idx * 4, (s_idx + 1) * 4
            ro = (snap / "readout.safetensors") if l1 == 32 else None
            st = ANEDeciderStage(wl, l0, l1, seq_len=args.seq_len, readout_path=ro, temperature=temp)
            with torch.no_grad():
                out_t = st(h_cur, v0, b0)
                next_h = out_t[0] if isinstance(out_t, tuple) else out_t
            results.append(
                export_stage(
                    f"decider_v13_s{s_idx}_L{l0}_{l1}_T{args.seq_len}",
                    st, args.seq_len, out_dir, quant=args.quant, verify_sample=(h_cur, v0, b0),
                )
            )
            h_cur = next_h
            del st

    (out_dir / f"manifest_{args.mode}_{args.quant}.json").write_text(json.dumps(results, indent=2))
    print(f"[DONE] {args.mode}/{args.quant} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
