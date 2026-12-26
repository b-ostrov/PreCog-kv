"""Self-contained PreCogKV 1.0 neural modules & safetensors loader (Steering Projector + Structured KV Mapper)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn


def _rope(x: torch.Tensor, pos: torch.Tensor, freq: torch.Tensor) -> torch.Tensor:
    th = pos[:, None, :, None].float() * freq[None, None, None]
    c, s = th.cos(), th.sin()
    h = x.shape[-1] // 2
    a, b = x[..., :h], x[..., h:]
    return torch.cat([a * c - b * s, a * s + b * c], -1)


# ── Steering Projector 1.0 (Token-Aligned Two-Branch KV Writer) ──────────────
class TokenKVBase(nn.Module):
    def __init__(
        self, k_slots=16, main_emb_dim=2560, d_model=1024, n_heads=16, n_layers=4,
        n_qsa_layers=12, kv_heads=2, head_dim=256, idx_dim=128,
    ):
        super().__init__()
        self.k_slots = k_slots
        self.n_qsa_layers = n_qsa_layers
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.idx_dim = idx_dim

        self.in_ln = nn.LayerNorm(main_emb_dim)
        self.in_proj = nn.Linear(main_emb_dim, d_model)
        self.pos_emb = nn.Embedding(k_slots, d_model)
        self.valid_emb = nn.Linear(1, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc, n_layers, enable_nested_tensor=False)
        self.out_ln = nn.LayerNorm(d_model)

        kv_out = n_qsa_layers * kv_heads * head_dim
        idx_out = n_qsa_layers * idx_dim
        self.k_head = nn.Linear(d_model, kv_out)
        self.v_head = nn.Linear(d_model, kv_out)
        self.idx_head = nn.Linear(d_model, idx_out)
        self.k_skip = nn.Linear(main_emb_dim, kv_out, bias=False)
        self.v_skip = nn.Linear(main_emb_dim, kv_out, bias=False)
        self.idx_skip = nn.Linear(main_emb_dim, idx_out, bias=False)

    def forward(self, slot_emb: torch.Tensor, valid_mask: torch.Tensor):
        B, K, _ = slot_emb.shape
        pos = torch.arange(K, device=slot_emb.device)
        emb_n = self.in_ln(slot_emb)
        x = self.in_proj(emb_n) + self.pos_emb(pos)[None] + self.valid_emb(valid_mask.unsqueeze(-1))
        h = self.out_ln(self.blocks(x))
        kn = (self.k_head(h) + self.k_skip(emb_n)).view(B, K, self.n_qsa_layers, self.kv_heads, self.head_dim)
        vn = (self.v_head(h) + self.v_skip(emb_n)).view(B, K, self.n_qsa_layers, self.kv_heads, self.head_dim)
        idn = (self.idx_head(h) + self.idx_skip(emb_n)).view(B, K, self.n_qsa_layers, self.idx_dim)
        return kn, vn, idn, h


class OverrideHead(nn.Module):
    def __init__(
        self, k_slots=16, base_d=1024, dec_dim=2560, n_scalars=4, d_model=768,
        n_heads=12, n_layers=2, n_qsa_layers=12, kv_heads=2, head_dim=256,
        idx_dim=128, max_gain_delta=3.0,
    ):
        super().__init__()
        self.n_qsa_layers = n_qsa_layers
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.idx_dim = idx_dim
        self.max_gain_delta = max_gain_delta

        self.base_proj = nn.Sequential(nn.LayerNorm(base_d), nn.Linear(base_d, d_model))
        self.dec_proj = nn.Sequential(nn.LayerNorm(dec_dim), nn.Linear(dec_dim, d_model))
        self.scl_proj = nn.Sequential(nn.Linear(n_scalars, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.pos_emb = nn.Embedding(k_slots, d_model)
        self.valid_emb = nn.Linear(1, d_model)

        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc, n_layers, enable_nested_tensor=False)
        self.out_ln = nn.LayerNorm(d_model)

        kv_out = n_qsa_layers * kv_heads * head_dim
        idx_out = n_qsa_layers * idx_dim
        self.gk_head = nn.Linear(d_model, n_qsa_layers * kv_heads)
        self.gv_head = nn.Linear(d_model, n_qsa_layers * kv_heads)
        self.gi_head = nn.Linear(d_model, n_qsa_layers)
        self.dk_head = nn.Linear(d_model, kv_out)
        self.dv_head = nn.Linear(d_model, kv_out)
        self.di_head = nn.Linear(d_model, idx_out)

    def forward(self, h_base, dec_vec, scalars, valid_mask):
        B, K, _ = h_base.shape
        pos = torch.arange(K, device=h_base.device)
        x = (
            self.base_proj(h_base)
            + self.dec_proj(dec_vec).unsqueeze(1)
            + self.scl_proj(scalars).unsqueeze(1)
            + self.pos_emb(pos)[None]
            + self.valid_emb(valid_mask.unsqueeze(-1))
        )
        h = self.out_ln(self.blocks(x))
        gk = 1.0 + self.max_gain_delta * torch.tanh(self.gk_head(h)).view(B, K, self.n_qsa_layers, self.kv_heads, 1)
        gv = 1.0 + self.max_gain_delta * torch.tanh(self.gv_head(h)).view(B, K, self.n_qsa_layers, self.kv_heads, 1)
        gi = 1.0 + self.max_gain_delta * torch.tanh(self.gi_head(h)).view(B, K, self.n_qsa_layers, 1)
        dk = self.dk_head(h).view(B, K, self.n_qsa_layers, self.kv_heads, self.head_dim)
        dv = self.dv_head(h).view(B, K, self.n_qsa_layers, self.kv_heads, self.head_dim)
        di = self.di_head(h).view(B, K, self.n_qsa_layers, self.idx_dim)
        return gk, gv, gi, dk, dv, di


class PremonitionProjectorV21(nn.Module):
    def __init__(
        self, k_slots=16, main_emb_dim=2560, dec_dim=2560, n_scalars=4,
        base_d=1024, base_heads=16, base_layers=4, ovr_d=768, ovr_heads=12, ovr_layers=2,
        n_qsa_layers=12, kv_heads=2, head_dim=256, idx_dim=128, max_gain_delta=3.0,
    ):
        super().__init__()
        self.k_slots = k_slots
        self.n_qsa_layers = n_qsa_layers
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.idx_dim = idx_dim
        self.base = TokenKVBase(
            k_slots, main_emb_dim, base_d, base_heads, base_layers,
            n_qsa_layers, kv_heads, head_dim, idx_dim,
        )
        self.override = OverrideHead(
            k_slots, base_d, dec_dim, n_scalars, ovr_d, ovr_heads, ovr_layers,
            n_qsa_layers, kv_heads, head_dim, idx_dim, max_gain_delta,
        )

    def forward(self, dec_vec, slot_emb, valid_mask, scalars, consts):
        kb, vb, ib, h_base = self.base(slot_emb, valid_mask)
        gk, gv, gi, dk, dv, di = self.override(h_base, dec_vec, scalars, valid_mask)
        kn = gk * kb + dk
        vn = gv * vb + dv
        idn = gi * ib + di
        km = consts["kv_mean"][0::2].view(1, 1, self.n_qsa_layers, self.kv_heads, self.head_dim)
        ks = consts["kv_std"][0::2].view(1, 1, self.n_qsa_layers, self.kv_heads, self.head_dim)
        vm = consts["kv_mean"][1::2].view(1, 1, self.n_qsa_layers, self.kv_heads, self.head_dim)
        vs = consts["kv_std"][1::2].view(1, 1, self.n_qsa_layers, self.kv_heads, self.head_dim)
        im = consts["idx_mean"][:, :self.idx_dim].view(1, 1, self.n_qsa_layers, self.idx_dim)
        is_ = consts["idx_std"][:, :self.idx_dim].view(1, 1, self.n_qsa_layers, self.idx_dim)
        return kn * ks + km, vn * vs + vm, idn * is_ + im


# ── Stage 2 v3.1 Structured-Only KV Mapper (0 GB kNN) ────────────────────────
class CausalBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp: int = 4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))
        self.h = heads

    def forward(self, x, pos, freq):
        B, T, D = x.shape
        d = D // self.h
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, d).permute(2, 0, 3, 1, 4)
        q, k = _rope(q, pos, freq), _rope(k, pos, freq)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(o)
        return x + self.mlp(self.ln2(x))


class BiBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp: int = 4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))
        self.h = heads

    def forward(self, x, pos, freq):
        B, T, D = x.shape
        d = D // self.h
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, d).permute(2, 0, 3, 1, 4)
        q, k = _rope(q, pos, freq), _rope(k, pos, freq)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(o)
        return x + self.mlp(self.ln2(x))


class MapperV7(nn.Module):
    def __init__(
        self, d=768, layers=8, heads=12, vocab=248320, emb=128, hidden=1024,
        x_width=10240, knorm=False, refine=0, x2_width=0,
    ):
        super().__init__()
        self.knorm = knorm
        self.register_buffer("key_norm", torch.ones(24, 2))
        self.inp = nn.Linear(x_width, d)
        self.tok = nn.Embedding(vocab, emb)
        self.tokp = nn.Linear(emb, d, bias=False)
        self.x_width, self.x2_width = x_width, x2_width
        if x2_width:
            self.inp2 = nn.Linear(x2_width, d, bias=False)
        self.blocks = nn.ModuleList(CausalBlock(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out1 = nn.Parameter(torch.empty(12, d, hidden))
        self.b1 = nn.Parameter(torch.empty(12, hidden))
        self.out2 = nn.Parameter(torch.empty(12, hidden, 1280))
        self.b2 = nn.Parameter(torch.empty(12, 1280))
        self.onorm = nn.LayerNorm(hidden)
        self.refine = refine
        if refine:
            self.r1 = nn.Parameter(torch.empty(12, d, refine))
            self.rb1 = nn.Parameter(torch.empty(12, refine))
            self.r2 = nn.Parameter(torch.empty(12, refine, 1280))
        self.log_scale = nn.Parameter(torch.zeros(24, 2))
        self.log_iscale = nn.Parameter(torch.zeros(12))
        dh = d // heads
        self.register_buffer("freq", 10000.0 ** (-torch.arange(0, dh // 2, dtype=torch.float32) / (dh // 2)), persistent=False)

    def features(self, x: torch.Tensor, t: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        h = self.inp(x) + self.tokp(self.tok(t)) if not self.x2_width else (
            self.inp(x[..., :self.x_width]) + self.inp2(x[..., self.x_width:]) + self.tokp(self.tok(t))
        )
        for b in self.blocks:
            h = b(h, pos, self.freq)
        return self.norm(h)

    def base_outputs(self, h: torch.Tensor):
        g = self.onorm(F.gelu(torch.einsum("bld,kdh->blkh", h, self.out1) + self.b1))
        o = torch.einsum("blkh,kho->blko", g, self.out2) + self.b2
        if self.refine:
            o = o + torch.einsum("blkr,kro->blko", F.gelu(torch.einsum("bld,kdr->blkr", h, self.r1) + self.rb1), self.r2)
        B, L = o.shape[:2]
        kv_n = o[..., :1024].reshape(B, L, 12, 2, 512).reshape(B, L, 24, 512)
        idx_n = o[..., 1024:]
        return kv_n, idx_n


class Stage2Head(nn.Module):
    def __init__(self, d_in=768, d=512, layers=2, heads=8, hidden=1024, x_width=0, e_width=0, m_width=0):
        super().__init__()
        self.m_width = m_width
        self.x_width = x_width
        self.e_width = e_width
        if m_width:
            self.mfeat = nn.Linear(m_width, d)
        if e_width:
            self.ein = nn.Linear(e_width, d)
        if x_width:
            self.xin = nn.Linear(x_width, d)
        self.inp = nn.Linear(d_in, d)
        self.blocks = nn.ModuleList(BiBlock(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.o1 = nn.Parameter(torch.empty(12, d, hidden))
        self.ob1 = nn.Parameter(torch.empty(12, hidden))
        self.o2 = nn.Parameter(torch.empty(12, hidden, 512))
        self.ob2 = nn.Parameter(torch.empty(12, 512))
        dh = d // heads
        self.register_buffer("freq", 10000.0 ** (-torch.arange(0, dh // 2, dtype=torch.float32) / (dh // 2)), persistent=False)

    def forward(self, h, pos, xr=None, me=None):
        x = self.inp(h)
        if self.x_width and xr is not None:
            x = x + self.xin(xr)
        if self.e_width and me is not None:
            x = x + self.ein(me)
        for b in self.blocks:
            x = b(x, pos, self.freq)
        g = F.gelu(torch.einsum("bld,kdh->blkh", self.norm(x), self.o1) + self.ob1)
        return torch.einsum("blkh,kho->blko", g, self.o2) + self.ob2


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(orig_dtype) * self.weight


class ConvBiBlock(nn.Module):
    """Depthwise Conv1d(k=5) + Bidirectional RoPE Attention + SwiGLU MLP (for IdxHeadV2)."""

    def __init__(self, d: int = 768, heads: int = 12, ffn_dim: int = 2048, conv_kernel: int = 5):
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.conv_norm = _RMSNorm(d)
        self.dw_conv = nn.Conv1d(d, d, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=d)
        self.pw_proj = nn.Linear(d, d, bias=False)
        self.attn_norm = _RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ffn_norm = _RMSNorm(d)
        self.w_gate = nn.Linear(d, ffn_dim, bias=False)
        self.w_up = nn.Linear(d, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d, bias=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, freq: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        c = F.silu(self.dw_conv(self.conv_norm(x).transpose(1, 2))).transpose(1, 2)
        x = x + self.pw_proj(c)
        q, k, v = self.qkv(self.attn_norm(x)).view(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = _rope(q, pos, freq).to(v.dtype), _rope(k, pos, freq).to(v.dtype)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).reshape(B, T, D)
        x = x + self.o_proj(o)
        u = self.ffn_norm(x)
        return x + self.w_down(F.silu(self.w_gate(u)) * self.w_up(u))


class StageReadout(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 768, hidden: int = 512, out_dim: int = 128):
        super().__init__()
        self.norm = _RMSNorm(d)
        self.w1 = nn.Parameter(torch.empty(n_layers, d, hidden))
        self.b1 = nn.Parameter(torch.empty(n_layers, hidden))
        self.w2 = nn.Parameter(torch.empty(n_layers, hidden, out_dim))
        self.b2 = nn.Parameter(torch.empty(n_layers, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.norm(x)
        g = F.silu(torch.einsum("bld,kdh->blkh", u, self.w1) + self.b1)
        return torch.einsum("blkh,kho->blko", g, self.w2) + self.b2


class IdxHeadV2(nn.Module):
    """6-layer Conv-BiTransformer with Progressive Depth Readout -> direct raw indexer keys [B, L, 12, 128]."""

    def __init__(
        self, d_in=768, d=768, layers=6, heads=12, ffn_dim=2048, conv_kernel=5,
        readout_hidden=512, out_dim=128, x_width=20480, e_width=2560,
    ):
        super().__init__()
        self.x_width = x_width
        self.e_width = e_width
        self.h_norm = _RMSNorm(d_in)
        self.inp = nn.Linear(d_in, d)
        if x_width:
            self.x_norm = _RMSNorm(x_width)
            self.xin = nn.Linear(x_width, d)
        if e_width:
            self.e_norm = _RMSNorm(e_width)
            self.ein = nn.Linear(e_width, d)
        self.blocks = nn.ModuleList(ConvBiBlock(d, heads, ffn_dim, conv_kernel) for _ in range(layers))
        self.readout_early = StageReadout(4, d, readout_hidden, out_dim)
        self.readout_mid = StageReadout(4, d, readout_hidden, out_dim)
        self.readout_late = StageReadout(4, d, readout_hidden, out_dim)
        self.log_out_scale = nn.Parameter(torch.zeros(12))
        dh = d // heads
        self.register_buffer("freq", 10000.0 ** (-torch.arange(0, dh // 2, dtype=torch.float32) / (dh // 2)), persistent=False)

    def forward(self, h: torch.Tensor, pos: torch.Tensor, xr: torch.Tensor | None = None, me: torch.Tensor | None = None) -> torch.Tensor:
        x = self.inp(self.h_norm(h))
        if self.x_width and xr is not None:
            x = x + self.xin(self.x_norm(xr))
        if self.e_width and me is not None:
            x = x + self.ein(self.e_norm(me))
        outs = []
        for idx, blk in enumerate(self.blocks):
            x = blk(x, pos, self.freq)
            if idx == 1:
                outs.append(self.readout_early(x))
            elif idx == 3:
                outs.append(self.readout_mid(x))
            elif idx == 5:
                outs.append(self.readout_late(x))
        raw = torch.cat(outs, dim=2)
        return raw * self.log_out_scale.exp().to(raw.dtype)[None, None, :, None]


def predict_kv_with_heads(
    base: MapperV7, khead: Stage2Head, vhead: Stage2Head,
    consts: dict[str, torch.Tensor], h: torch.Tensor, xr: torch.Tensor, me: torch.Tensor,
    idxhead: IdxHeadV2 | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict inserted kv24 [24, L, 512] and idx12 [12, L, 256] on device (0 GB kNN)."""
    n = h.shape[1]
    pos = torch.arange(n, device=h.device)[None]
    kv_n, idx_n = base.base_outputs(h)

    def _branch(t: int, head: Stage2Head) -> torch.Tensor:
        std, mean = consts["kv_std"][t::2], consts["kv_mean"][t::2]
        v = kv_n[0, :, t::2] * std + mean + head(h, pos, xr, me)[0] * std
        if t == 0 and getattr(base, "knorm", False):
            v4 = v.view(n, 12, 2, 256)
            v = (v4 / v4.norm(dim=-1, keepdim=True).clamp_min(1e-6) * base.key_norm[0::2][None, :, :, None]).view(n, 12, 512)
        s = base.log_scale.exp()[t::2]
        return (v.view(n, 12, 2, 256) * s[None, :, :, None]).view(n, 12, 512)

    k_ins = _branch(0, khead)
    v_ins = _branch(1, vhead)
    kv24 = torch.zeros((n, 24, 512), device=h.device, dtype=torch.float32)
    kv24[:, 0::2] = k_ins
    kv24[:, 1::2] = v_ins
    if idxhead is not None:
        idx = torch.zeros((n, 12, 256), device=h.device, dtype=torch.float32)
        idx[:, :, :128] = idxhead(h, pos, xr, me)[0].float()
    else:
        idx = (idx_n[0] * consts["idx_std"][None] + consts["idx_mean"][None]) * base.log_iscale.exp()[None, :, None]
    return kv24.permute(1, 0, 2).contiguous(), idx.permute(1, 0, 2).contiguous()


# ── PreCogKV v3 Native 8-Layer Conv-BiRoPE Universal Mapper (Qwen4-35B-A3B) ──
def _build_1d_rope_v3(seq_len: int, head_dim: int, device: torch.device, base: float = 100000.0):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _apply_1d_rope_v3(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class ConvBiRoPEBlock(nn.Module):
    """Pre-norm depthwise Conv1d(k=5) + Bidirectional 1D-RoPE SDPA + SwiGLU FFN."""

    def __init__(self, d_model: int = 1024, n_heads: int = 16, mlp_mult: float = 2.5):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.conv_ln = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.conv_gate = nn.Linear(d_model, d_model)
        self.conv_out = nn.Linear(d_model, d_model)
        self.attn_ln = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        ff = int(d_model * mlp_mult)
        self.ff_ln = nn.LayerNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * ff, bias=False)
        self.w_down = nn.Linear(ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        hc = self.conv_ln(x)
        c = self.dw_conv(hc.transpose(1, 2)).transpose(1, 2)
        x = x + self.conv_out(F.silu(c) * torch.sigmoid(self.conv_gate(hc)))
        ha = self.attn_ln(x)
        q, k, v = self.qkv(ha).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_1d_rope_v3(q.float(), cos, sin).to(v.dtype)
        k = _apply_1d_rope_v3(k.float(), cos, sin).to(v.dtype)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        ao = ao.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(ao)
        hf = self.ff_ln(x)
        g, u = self.w_gate_up(hf).chunk(2, dim=-1)
        return x + self.w_down(F.silu(g) * u)


class NativeMapperV3(nn.Module):
    """Unified 8-layer Decider v1.3 -> N_qsa (K, V, Idx) + GDN gamma[N_recr, H] Mapper."""

    def __init__(
        self,
        n_dec_layers: int = 8,
        dec_dim: int = 2560,
        main_emb_dim: int = 2048,
        d_model: int = 1024,
        n_heads: int = 16,
        n_blocks: int = 6,
        n_qsa_layers: int = 10,
        kv_heads: int = 2,
        head_dim: int = 256,
        idx_dim: int = 128,
        n_recr_layers: int = 30,
        gdn_v_heads: int = 32,
        gamma_init_logit: float = 2.2,
    ):
        super().__init__()
        self.n_dec_layers = n_dec_layers
        self.dec_dim = dec_dim
        self.main_emb_dim = main_emb_dim
        self.d_model = d_model
        self.n_qsa_layers = n_qsa_layers
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.idx_dim = idx_dim
        self.n_recr_layers = n_recr_layers
        self.gdn_v_heads = gdn_v_heads

        self.dec_lns = nn.ModuleList([nn.LayerNorm(dec_dim) for _ in range(n_dec_layers)])
        self.dec_projs = nn.ModuleList([nn.Linear(dec_dim, d_model, bias=False) for _ in range(n_dec_layers)])
        self.layer_mix = nn.Parameter(torch.zeros(n_dec_layers))
        self.emb_ln = nn.LayerNorm(main_emb_dim)
        self.emb_proj = nn.Linear(main_emb_dim, d_model)
        self.in_ln = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([ConvBiRoPEBlock(d_model=d_model, n_heads=n_heads) for _ in range(n_blocks)])
        self.out_ln = nn.LayerNorm(d_model)

        kv_out = n_qsa_layers * kv_heads * head_dim
        idx_out = n_qsa_layers * idx_dim
        self.k_head = nn.Linear(d_model, kv_out)
        self.v_head = nn.Linear(d_model, kv_out)
        self.idx_head = nn.Linear(d_model, idx_out)
        self.k_skip = nn.Linear(main_emb_dim, kv_out, bias=False)
        self.v_skip = nn.Linear(main_emb_dim, kv_out, bias=False)
        self.idx_skip = nn.Linear(main_emb_dim, idx_out, bias=False)
        self.gamma_logit = nn.Parameter(torch.full((n_recr_layers, gdn_v_heads), float(gamma_init_logit)))

    def gamma(self) -> torch.Tensor:
        return torch.sigmoid(self.gamma_logit)

    def forward(self, dec_h8: torch.Tensor, main_emb: torch.Tensor, consts: dict[str, torch.Tensor] | None = None):
        B, T, L_d, _ = dec_h8.shape
        assert L_d == self.n_dec_layers
        w_mix = torch.softmax(self.layer_mix, dim=0)
        h_dec = None
        for i in range(self.n_dec_layers):
            hi = self.dec_projs[i](self.dec_lns[i](dec_h8[:, :, i].float())) * (w_mix[i] * self.n_dec_layers)
            h_dec = hi if h_dec is None else (h_dec + hi)
        emb_n = self.emb_ln(main_emb.float())
        x = self.in_ln(h_dec + self.emb_proj(emb_n))
        cos, sin = _build_1d_rope_v3(T, self.d_model // self.blocks[0].n_heads, x.device)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h = self.out_ln(x)
        kn = (self.k_head(h) + self.k_skip(emb_n)).view(B, T, self.n_qsa_layers, self.kv_heads, self.head_dim)
        vn = (self.v_head(h) + self.v_skip(emb_n)).view(B, T, self.n_qsa_layers, self.kv_heads, self.head_dim)
        idn = (self.idx_head(h) + self.idx_skip(emb_n)).view(B, T, self.n_qsa_layers, self.idx_dim)
        if consts is not None:
            km = consts["kv_mean"][0::2].view(1, 1, self.n_qsa_layers, self.kv_heads, self.head_dim)
            ks = consts["kv_std"][0::2].view(1, 1, self.n_qsa_layers, self.kv_heads, self.head_dim)
            vm = consts["kv_mean"][1::2].view(1, 1, self.n_qsa_layers, self.kv_heads, self.head_dim)
            vs = consts["kv_std"][1::2].view(1, 1, self.n_qsa_layers, self.kv_heads, self.head_dim)
            im = consts["idx_mean"][:, :self.idx_dim].view(1, 1, self.n_qsa_layers, self.idx_dim)
            is_ = consts["idx_std"][:, :self.idx_dim].view(1, 1, self.n_qsa_layers, self.idx_dim)
            return kn * ks + km, vn * vs + vm, idn * is_ + im
        return kn, vn, idn


def load_precog_bundle(model_dir: str | Path, device: str = "auto") -> dict[str, Any]:
    """Load all PreCogKV safetensors weights & constants (v1/v2 Qwen3.8 or v3 Qwen4-35B)."""
    p = Path(model_dir)
    if not p.exists():
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(repo_id=str(model_dir)))

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    cfg = json.loads((p / "config.json").read_text())
    files = cfg["files"]
    comps = cfg["components"]

    proj = PremonitionProjectorV21(**comps["projector"])
    p_sd = {k: v.float() for k, v in load_file(str(p / files["projector"])).items()}
    proj.load_state_dict(p_sd, strict=True)
    proj = proj.to(device).eval()

    raw_consts = load_file(str(p / files["consts"]))
    consts = {k: raw_consts[k].float().to(device) for k in ("kv_mean", "kv_std", "idx_mean", "idx_std")}

    # Native PreCogKV v3 path (unified NativeMapperV3 for both Qwen3.8-122B and Qwen4-35B-A3B)
    if cfg.get("mapper_arch") == "native_v3" or "mapper_v3" in files:
        mapper_v3 = NativeMapperV3(**comps["mapper_v3"])
        m_sd = {k: v.float() for k, v in load_file(str(p / files["mapper_v3"])).items()}
        mapper_v3.load_state_dict(m_sd, strict=True)
        mapper_v3 = mapper_v3.to(device).eval()
        gamma_sig = mapper_v3.gamma().detach().float().cpu().numpy()
        n_qsa = int(comps["projector"]["n_qsa_layers"])
        idx_tail_mean = (
            raw_consts["idx_mean"][:, 128:].float().cpu().numpy()
            if ("idx_mean" in raw_consts and raw_consts["idx_mean"].shape[-1] >= 256)
            else np.zeros((n_qsa, 128), dtype=np.float32)
        )
        if "rs_layers" in raw_consts and "recurrent_s_mean" in raw_consts:
            rs_layers = [int(x) for x in raw_consts["rs_layers"].tolist()]
            s_mean = raw_consts["recurrent_s_mean"].float().cpu().numpy()
            gconv_r = {L: raw_consts[f"generic_conv_RS_R-{L}"].float().cpu().numpy() for L in rs_layers}
        else:
            rs_layers = [int(x) for x in cfg.get("rs_layers", [])]
            s_mean = None
            gconv_r = None
        return dict(
            device=device,
            config=cfg,
            projector=proj,
            mapper_v3=mapper_v3,
            mapper_base=None,
            khead=None,
            vhead=None,
            idxhead=None,
            consts=consts,
            idx_tail_mean=idx_tail_mean,
            rs_layers=rs_layers,
            s_mean=s_mean,
            gconv_r=gconv_r,
            gamma_sig=gamma_sig,
        )

    m_base = MapperV7(**comps["mapper_trunk"])
    m_base.load_state_dict(load_file(str(p / files["mapper_trunk"])), strict=True)
    m_base = m_base.to(device).eval()

    khead = Stage2Head(**comps["mapper_khead"]["config"])
    khead.load_state_dict(load_file(str(p / files["mapper_khead"])), strict=True)
    khead = khead.to(device).eval()

    vhead = Stage2Head(**comps["mapper_vhead"]["config"])
    vhead.load_state_dict(load_file(str(p / files["mapper_vhead"])), strict=True)
    vhead = vhead.to(device).eval()

    x_mean_4 = raw_consts["x_mean"].float().to(device)
    x_std_4 = raw_consts["x_std"].float().to(device)
    x_mean_8 = torch.cat([raw_consts["x_mean"].float(), raw_consts["x2_mean"].float()]).to(device)
    x_std_8 = torch.cat([raw_consts["x_std"].float(), raw_consts["x2_std"].float()]).to(device)
    idx_tail_mean = raw_consts["idx_mean"][:, 128:].float().cpu().numpy()
    rs_layers = [int(x) for x in raw_consts["rs_layers"].tolist()]
    s_mean = raw_consts["recurrent_s_mean"].float().cpu().numpy()
    gconv_r = {L: raw_consts[f"generic_conv_RS_R-{L}"].float().cpu().numpy() for L in rs_layers}

    gamma_sig = None
    if "mapper_gamma" in files and (p / files["mapper_gamma"]).exists():
        g_data = load_file(str(p / files["mapper_gamma"]))
        if "gamma_sig" in g_data:
            gamma_sig = g_data["gamma_sig"].float().cpu().numpy()
        elif "gamma" in g_data:
            gamma_sig = torch.sigmoid(g_data["gamma"].float()).cpu().numpy()

    idxhead = None
    if "mapper_idxhead" in files and (p / files["mapper_idxhead"]).exists():
        icfg = comps["mapper_idxhead"]["config"]
        idxhead = IdxHeadV2(**icfg)
        idx_sd = {k: v.float() for k, v in load_file(str(p / files["mapper_idxhead"])).items()}
        idxhead.load_state_dict(idx_sd, strict=True)
        idxhead = idxhead.to(device).eval()

    return dict(
        device=device,
        config=cfg,
        projector=proj,
        mapper_v3=None,
        mapper_base=m_base,
        khead=khead,
        vhead=vhead,
        idxhead=idxhead,
        consts=consts,
        x_mean_4=x_mean_4,
        x_std_4=x_std_4,
        x_mean_8=x_mean_8,
        x_std_8=x_std_8,
        idx_tail_mean=idx_tail_mean,
        rs_layers=rs_layers,
        s_mean=s_mean,
        gconv_r=gconv_r,
        gamma_sig=gamma_sig,
    )
