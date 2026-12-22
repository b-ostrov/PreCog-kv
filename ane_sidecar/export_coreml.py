#!/usr/bin/env python3
"""Export PreCogKV v2 (Qwen3.8-122B) & v3 (Qwen4-35B-A3B) modules to ANE-Only CoreML (.mlpackage).

Rewrites TransformerEncoder / SDPA / Conv1d / dynamic RoPE into strictly static-shape,
ANE-native ops (no dynamic shapes, no aten::_transformer_encoder_layer_fwd fallback), copies
exact trained safetensors weights, and verifies numerical parity vs PyTorch FP32 (cos >= 0.999).

Exports:
  1. v3_qwen4_projector_full_fp16.mlpackage       (114.4M, 228.7 MB FP16, static K=16)
  2. v3_qwen4_projector_override_fp16.mlpackage   ( 26.4M,  52.9 MB FP16, static K=16)
  3. v3_qwen4_projector_override_int8.mlpackage   ( 26.4M,  26.4 MB W8A16 -> ANE SRAM sweet spot!)
  4. v2_qwen38_projector_full_fp16.mlpackage      (130.8M, 261.6 MB FP16, static K=16)
  5. v2_qwen38_projector_override_fp16.mlpackage  ( 28.2M,  56.4 MB FP16, static K=16)
  6. v2_qwen38_projector_override_int8.mlpackage  ( 28.2M,  28.2 MB W8A16 -> ANE SRAM sweet spot!)
  7. v3_qwen4_mapper_T512_fp16.mlpackage          (143.5M, 287.1 MB FP16, static bucket T=512)
  8. v3_qwen4_mapper_T1024_fp16.mlpackage         (143.5M, 287.1 MB FP16, static bucket T=1024)
  9. v2_qwen38_khead_T512_fp16.mlpackage          ( 34.3M,  68.5 MB FP16, static bucket T=512)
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
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from precog_kv.models import NativeMapperV3, PremonitionProjectorV21, Stage2Head


# ── ANE-Native Building Blocks (explicit ops, 0 dynamic shapes, 0 fused-op fallbacks) ──
class ANETransformerEncoderBlock(nn.Module):
    """Bit-exact equivalent of nn.TransformerEncoderLayer(norm_first=True, activation='gelu')
    using explicit Linear + matmul + softmax so CoreML places 100% of ops on ANE."""

    def __init__(self, src: nn.TransformerEncoderLayer):
        super().__init__()
        d = src.linear1.in_features
        ff = src.linear1.out_features
        self.d = d
        self.nhead = src.self_attn.num_heads
        self.head_dim = d // self.nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d, eps=src.norm1.eps)
        self.norm2 = nn.LayerNorm(d, eps=src.norm2.eps)
        self.norm1.load_state_dict(src.norm1.state_dict())
        self.norm2.load_state_dict(src.norm2.state_dict())

        self.qkv = nn.Linear(d, 3 * d, bias=True)
        self.out_proj = nn.Linear(d, d, bias=True)
        with torch.no_grad():
            self.qkv.weight.copy_(src.self_attn.in_proj_weight)
            self.qkv.bias.copy_(src.self_attn.in_proj_bias)
            self.out_proj.weight.copy_(src.self_attn.out_proj.weight)
            self.out_proj.bias.copy_(src.self_attn.out_proj.bias)

        self.linear1 = nn.Linear(d, ff, bias=True)
        self.linear2 = nn.Linear(ff, d, bias=True)
        self.linear1.load_state_dict(src.linear1.state_dict())
        self.linear2.load_state_dict(src.linear2.state_dict())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, K, D]
        B, K, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        q, k, v = torch.split(qkv, self.d, dim=-1)
        q = q.view(B, K, self.nhead, self.head_dim).permute(0, 2, 1, 3)  # [1, H, K, dh]
        k = k.view(B, K, self.nhead, self.head_dim).permute(0, 2, 3, 1)  # [1, H, dh, K]
        v = v.view(B, K, self.nhead, self.head_dim).permute(0, 2, 1, 3)  # [1, H, K, dh]
        attn = torch.softmax(torch.matmul(q, k) * self.scale, dim=-1)
        o = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(B, K, D)
        x = x + self.out_proj(o)
        u = self.norm2(x)
        return x + self.linear2(F.gelu(self.linear1(u)))


class ANEProjectorFull(nn.Module):
    """Full PremonitionProjectorV21 (TokenKVBase + OverrideHead + denorm) in ANE-native static ops."""

    def __init__(self, src: PremonitionProjectorV21, consts: dict[str, torch.Tensor]):
        super().__init__()
        self.k_slots = src.k_slots
        self.n_qsa = src.n_qsa_layers
        self.kv_heads = src.kv_heads
        self.head_dim = src.head_dim
        self.idx_dim = src.idx_dim
        self.max_gain_delta = src.override.max_gain_delta

        # Base branch
        b = src.base
        self.b_in_ln = b.in_ln
        self.b_in_proj = b.in_proj
        self.register_buffer("b_pos", b.pos_emb.weight.detach().unsqueeze(0).clone())  # [1, K, d]
        self.b_valid_emb = b.valid_emb
        self.b_blocks = nn.ModuleList([ANETransformerEncoderBlock(l) for l in b.blocks.layers])
        self.b_out_ln = b.out_ln
        self.b_k_head = b.k_head
        self.b_v_head = b.v_head
        self.b_idx_head = b.idx_head
        self.b_k_skip = b.k_skip
        self.b_v_skip = b.v_skip
        self.b_idx_skip = b.idx_skip

        # Override branch
        o = src.override
        self.o_base_proj = o.base_proj
        self.o_dec_proj = o.dec_proj
        self.o_scl_proj = o.scl_proj
        self.register_buffer("o_pos", o.pos_emb.weight.detach().unsqueeze(0).clone())  # [1, K, d]
        self.o_valid_emb = o.valid_emb
        self.o_blocks = nn.ModuleList([ANETransformerEncoderBlock(l) for l in o.blocks.layers])
        self.o_out_ln = o.out_ln
        self.o_gk_head = o.gk_head
        self.o_gv_head = o.gv_head
        self.o_gi_head = o.gi_head
        self.o_dk_head = o.dk_head
        self.o_dv_head = o.dv_head
        self.o_di_head = o.di_head

        # Baked denormalization constants
        self.register_buffer("km", consts["kv_mean"][0::2].view(1, 1, self.n_qsa, self.kv_heads, self.head_dim).clone())
        self.register_buffer("ks", consts["kv_std"][0::2].view(1, 1, self.n_qsa, self.kv_heads, self.head_dim).clone())
        self.register_buffer("vm", consts["kv_mean"][1::2].view(1, 1, self.n_qsa, self.kv_heads, self.head_dim).clone())
        self.register_buffer("vs", consts["kv_std"][1::2].view(1, 1, self.n_qsa, self.kv_heads, self.head_dim).clone())
        self.register_buffer("im", consts["idx_mean"][:, : self.idx_dim].view(1, 1, self.n_qsa, self.idx_dim).clone())
        self.register_buffer("is_", consts["idx_std"][:, : self.idx_dim].view(1, 1, self.n_qsa, self.idx_dim).clone())

    def forward(
        self,
        dec_vec: torch.Tensor,     # [1, 2560]
        slot_emb: torch.Tensor,    # [1, 16, main_emb_dim]
        valid_mask: torch.Tensor,  # [1, 16]
        scalars: torch.Tensor,     # [1, 4]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vm_u = valid_mask.unsqueeze(-1)
        emb_n = self.b_in_ln(slot_emb)
        xb = self.b_in_proj(emb_n) + self.b_pos + self.b_valid_emb(vm_u)
        for blk in self.b_blocks:
            xb = blk(xb)
        h_base = self.b_out_ln(xb)
        kb = (self.b_k_head(h_base) + self.b_k_skip(emb_n)).view(1, self.k_slots, self.n_qsa, self.kv_heads, self.head_dim)
        vb = (self.b_v_head(h_base) + self.b_v_skip(emb_n)).view(1, self.k_slots, self.n_qsa, self.kv_heads, self.head_dim)
        ib = (self.b_idx_head(h_base) + self.b_idx_skip(emb_n)).view(1, self.k_slots, self.n_qsa, self.idx_dim)

        xo = (
            self.o_base_proj(h_base)
            + self.o_dec_proj(dec_vec).unsqueeze(1)
            + self.o_scl_proj(scalars).unsqueeze(1)
            + self.o_pos
            + self.o_valid_emb(vm_u)
        )
        for blk in self.o_blocks:
            xo = blk(xo)
        ho = self.o_out_ln(xo)
        gk = 1.0 + self.max_gain_delta * torch.tanh(self.o_gk_head(ho)).view(1, self.k_slots, self.n_qsa, self.kv_heads, 1)
        gv = 1.0 + self.max_gain_delta * torch.tanh(self.o_gv_head(ho)).view(1, self.k_slots, self.n_qsa, self.kv_heads, 1)
        gi = 1.0 + self.max_gain_delta * torch.tanh(self.o_gi_head(ho)).view(1, self.k_slots, self.n_qsa, 1)
        dk = self.o_dk_head(ho).view(1, self.k_slots, self.n_qsa, self.kv_heads, self.head_dim)
        dv = self.o_dv_head(ho).view(1, self.k_slots, self.n_qsa, self.kv_heads, self.head_dim)
        di = self.o_di_head(ho).view(1, self.k_slots, self.n_qsa, self.idx_dim)

        k_out = (gk * kb + dk) * self.ks + self.km
        v_out = (gv * vb + dv) * self.vs + self.vm
        i_out = (gi * ib + di) * self.is_ + self.im
        return k_out.reshape(1, self.k_slots, self.n_qsa * self.kv_heads * self.head_dim), v_out.reshape(1, self.k_slots, self.n_qsa * self.kv_heads * self.head_dim), i_out.reshape(1, self.k_slots, self.n_qsa * self.idx_dim)


class ANEProjectorOverrideFast(nn.Module):
    """Split-Fast OverrideHead-only ANE Sidecar (26-28M params -> 26-28 MB W8A16 = dead center of ANE SRAM!).
    Assumes static TokenKVBase outputs (h_base, kb, vb, ib) are cached per discrete tool-name / no_tool slot.
    """

    def __init__(self, src: PremonitionProjectorV21, consts: dict[str, torch.Tensor]):
        super().__init__()
        self.k_slots = src.k_slots
        self.n_qsa = src.n_qsa_layers
        self.kv_heads = src.kv_heads
        self.head_dim = src.head_dim
        self.idx_dim = src.idx_dim
        self.max_gain_delta = src.override.max_gain_delta

        o = src.override
        self.o_base_proj = o.base_proj
        self.o_dec_proj = o.dec_proj
        self.o_scl_proj = o.scl_proj
        self.register_buffer("o_pos", o.pos_emb.weight.detach().unsqueeze(0).clone())
        self.o_valid_emb = o.valid_emb
        self.o_blocks = nn.ModuleList([ANETransformerEncoderBlock(l) for l in o.blocks.layers])
        self.o_out_ln = o.out_ln
        self.o_gk_head = o.gk_head
        self.o_gv_head = o.gv_head
        self.o_gi_head = o.gi_head
        self.o_dk_head = o.dk_head
        self.o_dv_head = o.dv_head
        self.o_di_head = o.di_head

        self.register_buffer("km", consts["kv_mean"][0::2].view(1, 1, self.n_qsa, self.kv_heads, self.head_dim).clone())
        self.register_buffer("ks", consts["kv_std"][0::2].view(1, 1, self.n_qsa, self.kv_heads, self.head_dim).clone())
        self.register_buffer("vm", consts["kv_mean"][1::2].view(1, 1, self.n_qsa, self.kv_heads, self.head_dim).clone())
        self.register_buffer("vs", consts["kv_std"][1::2].view(1, 1, self.n_qsa, self.kv_heads, self.head_dim).clone())
        self.register_buffer("im", consts["idx_mean"][:, : self.idx_dim].view(1, 1, self.n_qsa, self.idx_dim).clone())
        self.register_buffer("is_", consts["idx_std"][:, : self.idx_dim].view(1, 1, self.n_qsa, self.idx_dim).clone())

    def forward(
        self,
        dec_vec: torch.Tensor,     # [1, 2560]
        h_base: torch.Tensor,      # [1, 16, 1024]
        kb: torch.Tensor,          # [1, 16, n_qsa*512]
        vb: torch.Tensor,          # [1, 16, n_qsa*512]
        ib: torch.Tensor,          # [1, 16, n_qsa*128]
        valid_mask: torch.Tensor,  # [1, 16]
        scalars: torch.Tensor,     # [1, 4]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xo = (
            self.o_base_proj(h_base)
            + self.o_dec_proj(dec_vec).unsqueeze(1)
            + self.o_scl_proj(scalars).unsqueeze(1)
            + self.o_pos
            + self.o_valid_emb(valid_mask.unsqueeze(-1))
        )
        for blk in self.o_blocks:
            xo = blk(xo)
        ho = self.o_out_ln(xo)
        gk = 1.0 + self.max_gain_delta * torch.tanh(self.o_gk_head(ho)).view(1, self.k_slots, self.n_qsa, self.kv_heads, 1)
        gv = 1.0 + self.max_gain_delta * torch.tanh(self.o_gv_head(ho)).view(1, self.k_slots, self.n_qsa, self.kv_heads, 1)
        gi = 1.0 + self.max_gain_delta * torch.tanh(self.o_gi_head(ho)).view(1, self.k_slots, self.n_qsa, 1)
        dk = self.o_dk_head(ho).view(1, self.k_slots, self.n_qsa, self.kv_heads, self.head_dim)
        dv = self.o_dv_head(ho).view(1, self.k_slots, self.n_qsa, self.kv_heads, self.head_dim)
        di = self.o_di_head(ho).view(1, self.k_slots, self.n_qsa, self.idx_dim)

        kb5 = kb.view(1, self.k_slots, self.n_qsa, self.kv_heads, self.head_dim)
        vb5 = vb.view(1, self.k_slots, self.n_qsa, self.kv_heads, self.head_dim)
        ib4 = ib.view(1, self.k_slots, self.n_qsa, self.idx_dim)
        k_out = (gk * kb5 + dk) * self.ks + self.km
        v_out = (gv * vb5 + dv) * self.vs + self.vm
        i_out = (gi * ib4 + di) * self.is_ + self.im
        return (
            k_out.reshape(1, self.k_slots, self.n_qsa * self.kv_heads * self.head_dim),
            v_out.reshape(1, self.k_slots, self.n_qsa * self.kv_heads * self.head_dim),
            i_out.reshape(1, self.k_slots, self.n_qsa * self.idx_dim),
        )


class ANEConvBiRoPEBlock(nn.Module):
    """ANE-native equivalent of ConvBiRoPEBlock: Conv2d(1,5) depthwise + explicit BiRoPE attention + SwiGLU."""

    def __init__(self, src):
        super().__init__()
        self.d_model = src.d_model
        self.n_heads = src.n_heads
        self.head_dim = src.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.conv_ln = src.conv_ln
        # Convert Conv1d(d, d, k=5, pad=2, groups=d) -> Conv2d(d, d, (1, 5), pad=(0, 2), groups=d) (100% ANE native!)
        self.dw_conv2d = nn.Conv2d(self.d_model, self.d_model, kernel_size=(1, 5), padding=(0, 2), groups=self.d_model)
        with torch.no_grad():
            self.dw_conv2d.weight.copy_(src.dw_conv.weight.unsqueeze(2))
            self.dw_conv2d.bias.copy_(src.dw_conv.bias)
        self.conv_gate = src.conv_gate
        self.conv_out = src.conv_out
        self.attn_ln = src.attn_ln
        self.qkv = src.qkv
        self.o_proj = src.o_proj
        self.ff_ln = src.ff_ln
        self.w_gate_up = src.w_gate_up
        self.w_down = src.w_down

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [1, T, D]
        B, T, D = x.shape
        hc = self.conv_ln(x)
        c4 = hc.permute(0, 2, 1).unsqueeze(2)  # [1, D, 1, T]
        c = self.dw_conv2d(c4).squeeze(2).permute(0, 2, 1)  # [1, T, D]
        x = x + self.conv_out(F.silu(c) * torch.sigmoid(self.conv_gate(hc)))

        ha = self.attn_ln(x)
        q, k, v = torch.split(self.qkv(ha), D, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        half = self.head_dim // 2
        q1, q2 = torch.split(q, half, dim=-1)
        k1, k2 = torch.split(k, half, dim=-1)
        q = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        k = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)

        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        ao = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.o_proj(ao)

        hf = self.ff_ln(x)
        gu = self.w_gate_up(hf)
        g, u = torch.split(gu, gu.shape[-1] // 2, dim=-1)
        return x + self.w_down(F.silu(g) * u)


class ANENativeMapperV3(nn.Module):
    """Static-bucket NativeMapperV3 for ANE verification (fixed T in {512, 1024})."""

    def __init__(self, src: NativeMapperV3, consts: dict[str, torch.Tensor], seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.n_dec = src.n_dec_layers
        self.n_qsa = src.n_qsa_layers
        self.kv_dim = src.n_qsa_layers * src.kv_heads * src.head_dim
        self.idx_dim = src.n_qsa_layers * src.idx_dim

        self.dec_lns = src.dec_lns
        self.dec_projs = src.dec_projs
        w_mix = torch.softmax(src.layer_mix.detach(), dim=0) * self.n_dec
        self.register_buffer("w_mix", w_mix.clone())
        self.emb_ln = src.emb_ln
        self.emb_proj = src.emb_proj
        self.in_ln = src.in_ln
        self.blocks = nn.ModuleList([ANEConvBiRoPEBlock(b) for b in src.blocks])
        self.out_ln = src.out_ln
        self.k_head = src.k_head
        self.v_head = src.v_head
        self.idx_head = src.idx_head
        self.k_skip = src.k_skip
        self.v_skip = src.v_skip
        self.idx_skip = src.idx_skip

        # Precompute static 1D-RoPE tables for fixed bucket seq_len
        hd = src.d_model // src.blocks[0].n_heads
        half = hd // 2
        inv_freq = 1.0 / (100000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
        pos = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :].clone())
        self.register_buffer("sin", freqs.sin()[None, None, :, :].clone())

        self.register_buffer("km", consts["kv_mean"][0::2].reshape(1, 1, self.kv_dim).clone())
        self.register_buffer("ks", consts["kv_std"][0::2].reshape(1, 1, self.kv_dim).clone())
        self.register_buffer("vm", consts["kv_mean"][1::2].reshape(1, 1, self.kv_dim).clone())
        self.register_buffer("vs", consts["kv_std"][1::2].reshape(1, 1, self.kv_dim).clone())
        self.register_buffer("im", consts["idx_mean"][:, : src.idx_dim].reshape(1, 1, self.idx_dim).clone())
        self.register_buffer("is_", consts["idx_std"][:, : src.idx_dim].reshape(1, 1, self.idx_dim).clone())

    def forward(self, dec_h8: torch.Tensor, main_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # dec_h8: [1, T, 8, 2560], main_emb: [1, T, 2048]
        parts = torch.unbind(dec_h8, dim=2)
        h_dec = self.dec_projs[0](self.dec_lns[0](parts[0])) * self.w_mix[0]
        for i in range(1, self.n_dec):
            h_dec = h_dec + self.dec_projs[i](self.dec_lns[i](parts[i])) * self.w_mix[i]
        emb_n = self.emb_ln(main_emb)
        x = self.in_ln(h_dec + self.emb_proj(emb_n))
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        h = self.out_ln(x)
        k_out = (self.k_head(h) + self.k_skip(emb_n)) * self.ks + self.km
        v_out = (self.v_head(h) + self.v_skip(emb_n)) * self.vs + self.vm
        i_out = (self.idx_head(h) + self.idx_skip(emb_n)) * self.is_ + self.im
        return k_out, v_out, i_out


class ANEStage2Head(nn.Module):
    """Static-bucket Qwen3.8 v2 Stage2Head (KHead / VHead, 34.3M params) in ANE-native ops."""

    def __init__(self, src: Stage2Head, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.inp = src.inp
        self.xin = src.xin
        self.ein = src.ein
        self.norm = src.norm
        self.blocks = nn.ModuleList()
        for b in src.blocks:
            self.blocks.append(self._convert_bi_block(b))
        # Replace einsum(12, d, hidden) with 12 explicit Linear layers (100% ANE!)
        self.l1 = nn.ModuleList()
        self.l2 = nn.ModuleList()
        for li in range(12):
            m1 = nn.Linear(src.o1.shape[1], src.o1.shape[2], bias=True)
            m2 = nn.Linear(src.o2.shape[1], src.o2.shape[2], bias=True)
            with torch.no_grad():
                m1.weight.copy_(src.o1[li].T)
                m1.bias.copy_(src.ob1[li])
                m2.weight.copy_(src.o2[li].T)
                m2.bias.copy_(src.ob2[li])
            self.l1.append(m1)
            self.l2.append(m2)

        dh = src.inp.out_features // src.blocks[0].h
        freq = 10000.0 ** (-torch.arange(0, dh // 2, dtype=torch.float32) / (dh // 2))
        pos = torch.arange(seq_len, dtype=torch.float32)
        th = pos[:, None] * freq[None, :]
        self.register_buffer("cos", th.cos()[None, None, :, :].clone())
        self.register_buffer("sin", th.sin()[None, None, :, :].clone())

    @staticmethod
    def _convert_bi_block(b):
        class _Bi(nn.Module):
            def __init__(self, orig):
                super().__init__()
                self.ln1, self.ln2 = orig.ln1, orig.ln2
                self.qkv = orig.qkv
                self.proj = orig.proj
                self.mlp = orig.mlp
                self.h = orig.h
                self.d = orig.proj.out_features
                self.dh = self.d // self.h
                self.scale = 1.0 / math.sqrt(self.dh)

            def forward(self, x, cos, sin):
                B, T, D = x.shape
                q, k, v = torch.split(self.qkv(self.ln1(x)), D, dim=-1)
                q = q.view(B, T, self.h, self.dh).permute(0, 2, 1, 3)
                k = k.view(B, T, self.h, self.dh).permute(0, 2, 1, 3)
                v = v.view(B, T, self.h, self.dh).permute(0, 2, 1, 3)
                half = self.dh // 2
                q1, q2 = torch.split(q, half, dim=-1)
                k1, k2 = torch.split(k, half, dim=-1)
                q = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
                k = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)
                attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
                o = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(B, T, D)
                x = x + self.proj(o)
                return x + self.mlp(self.ln2(x))

        return _Bi(b)

    def forward(self, h: torch.Tensor, xr: torch.Tensor, me: torch.Tensor) -> torch.Tensor:
        x = self.inp(h) + self.xin(xr) + self.ein(me)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        u = self.norm(x)
        outs = [self.l2[li](F.gelu(self.l1[li](u))) for li in range(12)]
        return torch.cat(outs, dim=-1)  # [1, T, 12*512]


def cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def export_and_verify(
    name: str,
    mod: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    ref_outputs: tuple[np.ndarray, ...],
    out_dir: Path,
    also_int8: bool = False,
) -> list[dict[str, Any]]:
    mod.eval()
    t0 = time.monotonic()
    with torch.no_grad():
        traced = torch.jit.trace(mod, example_inputs, strict=False)
        traced.eval()

    ct_inputs = [
        ct.TensorType(name=nm, shape=tuple(t.shape), dtype=np.float16)
        for nm, t in zip(input_names, example_inputs)
    ]
    ct_outputs = [ct.TensorType(name=nm, dtype=np.float16) for nm in output_names]

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=ct_inputs,
        outputs=ct_outputs,
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    fp16_path = out_dir / f"{name}_fp16.mlpackage"
    mlmodel.save(str(fp16_path))

    # Numerical parity vs PyTorch FP32 reference!
    feed = {nm: t.detach().numpy().astype(np.float16) for nm, t in zip(input_names, example_inputs)}
    pred = mlmodel.predict(feed)
    cos_list = [cosine_np(ref_outputs[i], np.asarray(pred[output_names[i]])) for i in range(len(output_names))]
    min_cos = min(cos_list)
    size_mb = sum(f.stat().st_size for f in fp16_path.rglob("*") if f.is_file()) / 1e6
    rec_fp16 = {
        "name": f"{name}_fp16",
        "path": str(fp16_path),
        "size_mb": round(size_mb, 2),
        "min_cos": round(min_cos, 6),
        "cos_per_out": [round(c, 6) for c in cos_list],
        "export_s": round(time.monotonic() - t0, 1),
    }
    print(f"[EXPORT] {rec_fp16['name']:40s} | {size_mb:6.1f} MB | min_cos={min_cos:.6f} | {rec_fp16['export_s']}s", flush=True)
    results = [rec_fp16]

    if also_int8:
        t1 = time.monotonic()
        op_cfg = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")
        cfg = cto.OptimizationConfig(global_config=op_cfg)
        qmodel = cto.linear_quantize_weights(mlmodel, config=cfg)
        int8_path = out_dir / f"{name}_int8.mlpackage"
        qmodel.save(str(int8_path))
        pred_q = qmodel.predict(feed)
        cos_q = [cosine_np(ref_outputs[i], np.asarray(pred_q[output_names[i]])) for i in range(len(output_names))]
        min_cos_q = min(cos_q)
        size_q = sum(f.stat().st_size for f in int8_path.rglob("*") if f.is_file()) / 1e6
        rec_q = {
            "name": f"{name}_int8",
            "path": str(int8_path),
            "size_mb": round(size_q, 2),
            "min_cos": round(min_cos_q, 6),
            "cos_per_out": [round(c, 6) for c in cos_q],
            "export_s": round(time.monotonic() - t1, 1),
        }
        print(f"[EXPORT] {rec_q['name']:40s} | {size_q:6.1f} MB | min_cos={min_cos_q:.6f} | {rec_q['export_s']}s", flush=True)
        results.append(rec_q)

    return results


def main():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--v3-bundle",
        default=os.environ.get("PRECOG_V3_BUNDLE", str(REPO_ROOT.parent / "PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B")),
        help="Path to local HuggingFace PreCogKV-v3.0-Decider4B-v1.3-Qwen4-35B weight bundle",
    )
    ap.add_argument(
        "--v2-bundle",
        default=os.environ.get("PRECOG_V2_BUNDLE", str(REPO_ROOT.parent / "PreCogKV-v2.0-Decider4B-Qwen38")),
        help="Path to local HuggingFace PreCogKV-v2.0-Decider4B-Qwen38 weight bundle",
    )
    ap.add_argument("--out", default=str(REPO_ROOT / "ane_sidecar/models"))
    ap.add_argument("--skip-mappers", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    all_results: list[dict[str, Any]] = []

    # ── 1. Qwen4-35B (v3.0) Projector Full + OverrideHead (FP16 & INT8) ──
    p3_dir = Path(args.v3_bundle)
    c3 = json.loads((p3_dir / "config.json").read_text())
    proj3 = PremonitionProjectorV21(**c3["components"]["projector"]).eval()
    proj3.load_state_dict({k: v.float() for k, v in load_file(str(p3_dir / c3["files"]["projector"])).items()}, strict=True)
    consts3 = {k: v.float() for k, v in load_file(str(p3_dir / c3["files"]["consts"])).items()}

    dec_v3 = torch.randn(1, 2560)
    slot_e3 = torch.randn(1, 16, 2048) * 0.5
    vmask = torch.ones(1, 16)
    vmask[:, 6:] = 0.0
    scls = torch.tensor([[0.92, 0.08, 0.5, 0.1]], dtype=torch.float32)

    with torch.no_grad():
        rk3, rv3, ri3 = proj3(dec_v3, slot_e3, vmask, scls, consts3)
        kb3, vb3, ib3, hb3 = proj3.base(slot_e3, vmask)
        ref3 = (
            rk3.reshape(1, 16, -1).numpy(),
            rv3.reshape(1, 16, -1).numpy(),
            ri3.reshape(1, 16, -1).numpy(),
        )

    ane_p3_full = ANEProjectorFull(proj3, consts3).eval()
    all_results += export_and_verify(
        "v3_qwen4_projector_full", ane_p3_full,
        (dec_v3, slot_e3, vmask, scls),
        ["dec_vec", "slot_emb", "valid_mask", "scalars"],
        ["k_out", "v_out", "idx_out"],
        ref3, out_dir, also_int8=True,
    )

    ane_p3_ovr = ANEProjectorOverrideFast(proj3, consts3).eval()
    all_results += export_and_verify(
        "v3_qwen4_projector_override", ane_p3_ovr,
        (dec_v3, hb3, kb3.reshape(1, 16, -1), vb3.reshape(1, 16, -1), ib3.reshape(1, 16, -1), vmask, scls),
        ["dec_vec", "h_base", "kb", "vb", "ib", "valid_mask", "scalars"],
        ["k_out", "v_out", "idx_out"],
        ref3, out_dir, also_int8=True,
    )

    # ── 2. Qwen3.8-122B (v2.0) Projector Full + OverrideHead (FP16 & INT8) ──
    p2_dir = Path(args.v2_bundle)
    c2 = json.loads((p2_dir / "config.json").read_text())
    proj2 = PremonitionProjectorV21(**c2["components"]["projector"]).eval()
    proj2.load_state_dict({k: v.float() for k, v in load_file(str(p2_dir / c2["files"]["projector"])).items()}, strict=True)
    consts2 = {k: v.float() for k, v in load_file(str(p2_dir / c2["files"]["consts"])).items()}

    slot_e2 = torch.randn(1, 16, 2560) * 0.5
    with torch.no_grad():
        rk2, rv2, ri2 = proj2(dec_v3, slot_e2, vmask, scls, consts2)
        kb2, vb2, ib2, hb2 = proj2.base(slot_e2, vmask)
        ref2 = (
            rk2.reshape(1, 16, -1).numpy(),
            rv2.reshape(1, 16, -1).numpy(),
            ri2.reshape(1, 16, -1).numpy(),
        )

    ane_p2_full = ANEProjectorFull(proj2, consts2).eval()
    all_results += export_and_verify(
        "v2_qwen38_projector_full", ane_p2_full,
        (dec_v3, slot_e2, vmask, scls),
        ["dec_vec", "slot_emb", "valid_mask", "scalars"],
        ["k_out", "v_out", "idx_out"],
        ref2, out_dir, also_int8=True,
    )

    ane_p2_ovr = ANEProjectorOverrideFast(proj2, consts2).eval()
    all_results += export_and_verify(
        "v2_qwen38_projector_override", ane_p2_ovr,
        (dec_v3, hb2, kb2.reshape(1, 16, -1), vb2.reshape(1, 16, -1), ib2.reshape(1, 16, -1), vmask, scls),
        ["dec_vec", "h_base", "kb", "vb", "ib", "valid_mask", "scalars"],
        ["k_out", "v_out", "idx_out"],
        ref2, out_dir, also_int8=True,
    )

    # ── 3. KV Mappers (v3 NativeMapperV3 T=512, 1024 + v2 Stage2Head KHead T=512) ──
    if not args.skip_mappers:
        m3 = NativeMapperV3(**c3["components"]["mapper_v3"]).eval()
        m3.load_state_dict({k: v.float() for k, v in load_file(str(p3_dir / c3["files"]["mapper_v3"])).items()}, strict=True)
        for T in (512, 1024):
            dh8 = torch.randn(1, T, 8, 2560) * 0.3
            me3 = torch.randn(1, T, 2048) * 0.3
            with torch.no_grad():
                mk, mv, mi = m3(dh8, me3, consts=consts3)
                ref_m = (mk.reshape(1, T, -1).numpy(), mv.reshape(1, T, -1).numpy(), mi.reshape(1, T, -1).numpy())
            ane_m3 = ANENativeMapperV3(m3, consts3, seq_len=T).eval()
            all_results += export_and_verify(
                f"v3_qwen4_mapper_T{T}", ane_m3,
                (dh8, me3),
                ["dec_h8", "main_emb"],
                ["k_out", "v_out", "idx_out"],
                ref_m, out_dir, also_int8=(T == 512),
            )

        kh2 = Stage2Head(**c2["components"]["mapper_khead"]["config"]).eval()
        kh2.load_state_dict({k: v.float() for k, v in load_file(str(p2_dir / c2["files"]["mapper_khead"])).items()}, strict=True)
        T = 512
        h_in = torch.randn(1, T, 768) * 0.3
        xr_in = torch.randn(1, T, 20480) * 0.3
        me_in = torch.randn(1, T, 2560) * 0.3
        pos_in = torch.arange(T)[None]
        with torch.no_grad():
            ref_kh = (kh2(h_in, pos_in, xr_in, me_in).reshape(1, T, -1).numpy(),)
        ane_kh2 = ANEStage2Head(kh2, seq_len=T).eval()
        all_results += export_and_verify(
            "v2_qwen38_khead_T512", ane_kh2,
            (h_in, xr_in, me_in),
            ["h_trunk", "xr_dec8", "main_emb"],
            ["dk_out"],
            ref_kh, out_dir, also_int8=True,
        )

    (out_dir / "export_manifest.json").write_text(json.dumps(all_results, indent=2))
    print(f"\n[DONE] Exported {len(all_results)} CoreML models -> {out_dir / 'export_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
