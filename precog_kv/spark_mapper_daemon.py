"""On-Spark CUDA KV Teleportation Daemon for PreCogKV v2 (Qwen3.8-122B) & v3 (Qwen4-35B).

Runs directly on DGX Spark GB10 alongside local CUDA llama-server instances for the 4B Deciders
(with LLAMA_SWAT_DIR=/dev/shm/swat_spark RAM-disk -> zero RPC, zero SSD I/O!).
Performs:
  1. Local CUDA 4B Decider 8-layer hidden extraction -> /dev/shm (RAM-disk)
  2. GB10 CUDA Mapper forward (NativeMapperV3 / MapperV7+KHead+VHead+IdxHeadV2)
  3. GB10 CUDA RoPE + Walsh-Hadamard matrix transform + FP16 packing (< 3 ms!)
  4. Streams raw binary packed_kv_f16 over the direct 10G/40G link to M3 Main's Unified slots[0].
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import shutil
import struct
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .kv_math import QSA_LAYERS, ROPE_FREQ, align_subsequence, pack_recurrent_buffer
from .models import load_precog_bundle, predict_kv_with_heads

LAYERS_X = [7, 15, 23, 31]
LAYERS_X2 = [3, 11, 19, 27]
ALL_DEC_LAYERS = sorted(LAYERS_X + LAYERS_X2)


def _hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Orthonormal n x n Walsh-Hadamard matrix (exact match to kv_math.hadamard_cache_rotation)."""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    h = h / np.float32(np.sqrt(n))
    return torch.from_numpy(h).to(device=device, dtype=torch.float32)


class LocalLlamaClient:
    """Zero-overhead HTTP/1.1 keep-alive client to a local CUDA llama-server on Spark."""

    def __init__(self, base_url: str, swat_token: str = ""):
        self.base_url = base_url.rstrip("/")
        self.swat_token = swat_token
        self._lock = threading.Lock()
        parsed = urllib.parse.urlsplit(self.base_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or 80
        self._conn: http.client.HTTPConnection | None = None

    def post(self, path: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        h = {"Content-Type": "application/json", "Connection": "keep-alive"}
        if headers:
            h.update(headers)
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        with self._lock:
            for attempt in range(2):
                try:
                    if self._conn is None:
                        self._conn = http.client.HTTPConnection(self._host, self._port, timeout=180)
                    self._conn.request("POST", path, body=data, headers=h)
                    resp = self._conn.getresponse()
                    raw = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(f"HTTP {resp.status}: {raw.decode('utf-8', errors='replace')[:240]}")
                    return json.loads(raw.decode("utf-8"))
                except Exception:
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    if attempt == 1:
                        raise
        raise RuntimeError("unreachable")

    def tokenize(self, text: str) -> list[int]:
        return self.post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]

    def swat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/internal/swat", payload, headers={"X-SWAT-Token": self.swat_token})


class SparkMapperEngine:
    """Loads v3 and/or v2 PreCogKV Mappers onto Spark GB10 CUDA for ultra-fast KV teleportation."""

    def __init__(
        self,
        swat_shm_dir: str,
        v3_bundle: str | None = None,
        v3_embd: str | None = None,
        v3_dec_url: str | None = None,
        v2_bundle: str | None = None,
        v2_embd: str | None = None,
        v2_dec_url: str | None = None,
        device: str = "cuda",
    ):
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.swat_dir = Path(swat_shm_dir)
        self.swat_dir.mkdir(parents=True, exist_ok=True)
        self.swat_token = os.environ.get("LLAMA_SWAT_TOKEN", "")

        # Precompute exact CUDA RoPE frequencies & Walsh-Hadamard matrices once
        self.rope_freq = torch.from_numpy(ROPE_FREQ).to(self.dev, dtype=torch.float32)  # [32]
        self.h256 = _hadamard_matrix(256, self.dev).half()  # [256, 256] fp16 Tensor Core fast path
        self.h64 = _hadamard_matrix(64, self.dev).half()    # [64, 64] fp16 Tensor Core fast path
        # Pre-allocated pinned UMA staging buffers (drops GB10 .cpu() copy from 546 ms -> 1.5 ms!)
        self._pin_kv = torch.empty((12, 2, 8192, 2, 256), dtype=torch.float16, device="cpu", pin_memory=True)
        self._pin_idx = torch.empty((12, 8192, 256), dtype=torch.float16, device="cpu", pin_memory=True)

        self.slots: dict[str, dict[str, Any]] = {}
        self._gpu_lock = threading.Lock()

        if v3_bundle and v3_embd and v3_dec_url:
            self._load_slot("v3", v3_bundle, v3_embd, v3_dec_url)
        if v2_bundle and v2_embd and v2_dec_url:
            self._load_slot("v2", v2_bundle, v2_embd, v2_dec_url)

    def _load_slot(self, tag: str, bundle_path: str, embd_path: str, dec_url: str) -> None:
        t0 = time.monotonic()
        bundle = load_precog_bundle(bundle_path, device=str(self.dev))
        embd = np.load(embd_path, mmap_mode="r")
        is_v3 = bundle.get("mapper_v3") is not None
        cfg = bundle.get("config") or {}
        qsa_layers = [int(x) for x in cfg.get("qsa_layers", QSA_LAYERS)]
        dec_layers = [int(x) for x in cfg.get("decider_layers", ALL_DEC_LAYERS)]

        gamma_b64: str | None = None
        if bundle.get("gamma_sig") is not None:
            g = np.asarray(bundle["gamma_sig"], dtype=np.float32)
            gamma_b64 = base64.b64encode(np.ascontiguousarray(g, dtype=np.float32).tobytes()).decode("ascii")

        recr_b64: str | None = None
        if bundle.get("gconv_r") is not None and bundle.get("s_mean") is not None:
            recr_bytes = pack_recurrent_buffer(
                bundle["gconv_r"], bundle["rs_layers"], bundle["s_mean"], conv_only=False, dtype="f16"
            )
            recr_b64 = base64.b64encode(recr_bytes).decode("ascii")

        use_chat_prompt = bool(cfg.get("mapper_chat_prompt", not is_v3))
        default_tail = int(cfg["mapper_tail"]) if "mapper_tail" in cfg else (
            int(os.environ.get("PRECOG_V3_MAPPER_TAIL", "0")) if is_v3 else 256
        )
        idx_tail_mean_dev = torch.from_numpy(np.asarray(bundle["idx_tail_mean"], dtype=np.float32)).to(self.dev)

        self.slots[tag] = dict(
            is_v3=is_v3,
            use_chat_prompt=use_chat_prompt,
            idx_tail_mean=idx_tail_mean_dev,
            bundle=bundle,
            embd=embd,
            dec=LocalLlamaClient(dec_url, self.swat_token),
            qsa_layers=qsa_layers,
            n_qsa=len(qsa_layers),
            dec_layers=dec_layers,
            mapper_tail=default_tail,
            dec_include_q=True,
            gamma_b64=gamma_b64,
            recr_b64=recr_b64,
        )
        print(
            f"[spark-mapper] loaded {tag} ({'NativeMapperV3' if is_v3 else 'v2 MapperV7'}) "
            f"n_qsa={len(qsa_layers)} tail={default_tail} chat={use_chat_prompt} in {time.monotonic()-t0:.2f}s",
            flush=True,
        )

    @torch.no_grad()
    def _gpu_rope_hadamard_pack_f16(
        self,
        k_layers: torch.Tensor,   # [N_qsa, T, 2, 256] float32 on CUDA
        v_layers: torch.Tensor,   # [N_qsa, T, 2, 256] float32 on CUDA
        idx_layers: torch.Tensor, # [N_qsa, T, 256] float32 on CUDA
        begin: int,
    ) -> tuple[memoryview, memoryview]:
        """Exact GPU equivalent of kv_math.prepare_insert_tensors + pack_insert_buffer(dtype='f16').
        Uses FP16 Tensor Core Hadamard + pinned UMA staging (~6 ms for 3,900 tokens / 99 MB!)."""
        n_qsa, t = k_layers.shape[0], k_layers.shape[1]
        pos = torch.arange(begin, begin + t, device=self.dev, dtype=torch.float32)  # [T]
        th = pos[:, None] * self.rope_freq[None, :]  # [T, 32]
        cos = torch.cos(th)[None, :, None, :]        # [1, T, 1, 32]
        sin = torch.sin(th)[None, :, None, :]        # [1, T, 1, 32]

        # Partial Neox RoPE on dims 0..63 pairs (j, j+32) in fp32, then fp16 Hadamard
        k_rot = k_layers.clone()
        a = k_layers[..., 0:32]
        b = k_layers[..., 32:64]
        k_rot[..., 0:32] = a * cos - b * sin
        k_rot[..., 32:64] = a * sin + b * cos

        k_had = torch.matmul(k_rot.half(), self.h256)  # [N_qsa, T, 2, 256] fp16
        v_had = torch.matmul(v_layers.half().reshape(n_qsa, t, 8, 64), self.h64).reshape(n_qsa, t, 2, 256)
        idx_f16 = idx_layers.half()  # [N_qsa, T, 256] fp16

        kv_interleaved = torch.stack([k_had, v_had], dim=1).contiguous()  # [N_qsa, 2, T, 2, 256]
        if n_qsa <= self._pin_kv.shape[0] and t <= self._pin_kv.shape[2]:
            kv_cpu = self._pin_kv[:n_qsa, :, :t]
            idx_cpu = self._pin_idx[:n_qsa, :t]
            # Make contiguous slice via reshape on flat pinned view to avoid strided copy
            kv_flat = self._pin_kv.view(-1)[:kv_interleaved.numel()].view_as(kv_interleaved)
            idx_flat = self._pin_idx.view(-1)[:idx_f16.numel()].view_as(idx_f16)
            kv_flat.copy_(kv_interleaved)
            idx_flat.copy_(idx_f16.contiguous())
            torch.cuda.synchronize(self.dev)
            return memoryview(kv_flat.numpy()).cast("B"), memoryview(idx_flat.numpy()).cast("B")
        kv_cpu = kv_interleaved.cpu()
        idx_cpu = idx_f16.contiguous().cpu()
        return memoryview(kv_cpu.numpy()).cast("B"), memoryview(idx_cpu.numpy()).cast("B")

    @torch.no_grad()
    def _gpu_rope_pack_pckv_bf16(
        self,
        k_layers: torch.Tensor,   # [N_qsa, T, 2, 256] float32 on CUDA
        v_layers: torch.Tensor,   # [N_qsa, T, 2, 256] float32 on CUDA
        idx_layers: torch.Tensor, # [N_qsa, T, 128] float32 on CUDA
        begin: int,
    ) -> bytes:
        """Pack post-RoPE K, V, and raw pre-pool indexer keys into TensorFold PCKV v1 pure-BF16 layout (no Hadamard)."""
        n_qsa, t = k_layers.shape[0], k_layers.shape[1]
        pos = torch.arange(begin, begin + t, device=self.dev, dtype=torch.float32)
        th = pos[:, None] * self.rope_freq[None, :]
        cos = torch.cos(th)[None, :, None, :]
        sin = torch.sin(th)[None, :, None, :]

        k_rot = k_layers.clone()
        a = k_layers[..., 0:32]
        b = k_layers[..., 32:64]
        k_rot[..., 0:32] = a * cos - b * sin
        k_rot[..., 32:64] = a * sin + b * cos

        k_h01 = k_rot.permute(0, 2, 1, 3).reshape(n_qsa, 2 * t * 256)
        v_h01 = v_layers.permute(0, 2, 1, 3).reshape(n_qsa, 2 * t * 256)
        idx_r = idx_layers[:, :, :128].reshape(n_qsa, t * 128)
        pckv_u16 = torch.cat([k_h01, v_h01, idx_r], dim=1).to(torch.bfloat16).contiguous().view(torch.uint16).cpu()
        hdr = struct.pack("<6I40x", 0x564B4350, 1, int(begin), int(t), int(n_qsa), 0)
        return hdr + pckv_u16.numpy().tobytes()

    def teleport_pckv(
        self,
        version: str,
        doc_text: str,
        user_goal: str,
        full_doc_tokens: list[int],
        begin: int,
        mapper_tail: int | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Run 4B Decider + NativeMapperV3 on Spark CUDA and return a ready-to-splice TensorFold PCKV v1 BF16 blob."""
        if version not in self.slots:
            raise ValueError(f"Unknown or unloaded mapper version: {version}")
        slot = self.slots[version]
        if not slot["is_v3"]:
            raise ValueError(f"Slot {version} is not NativeMapperV3")
        dec: LocalLlamaClient = slot["dec"]
        tail_use = slot["mapper_tail"] if mapper_tail is None else int(mapper_tail)
        cnt = len(full_doc_tokens)
        cnt_map = cnt - tail_use
        if cnt_map < 32:
            raise ValueError(f"cnt_map too small: {cnt_map}")

        t0 = time.monotonic()
        if not slot["use_chat_prompt"]:
            dec_prompt = f"{doc_text}\n\nQuestion: {user_goal}" if (slot["dec_include_q"] and user_goal) else doc_text
        else:
            dec_user_msg = (
                f"<document>\n{doc_text}\n</document>\nQuestion: {user_goal}"
                if (slot["dec_include_q"] and user_goal)
                else f"<document>\n{doc_text}\n</document>"
            )
            dec_prep = dec.swat(dict(op="prepare_chat", chat=dict(
                messages=[dict(role="user", content=dec_user_msg)],
                temperature=0, chat_template_kwargs=dict(enable_thinking=False),
            )))
            dec_prompt = dec_prep["prompt"]

        dec_ptoks = dec.tokenize(dec_prompt)
        if len(dec_ptoks) > 15800:
            raise ValueError(f"Decider prompt too long: {len(dec_ptoks)}")
        db, _, dc = align_subsequence(dec_ptoks, full_doc_tokens)
        trim_lo = 0
        if db < 0 or dc != cnt:
            if cnt > 64:
                db2, _, dc2 = align_subsequence(dec_ptoks, full_doc_tokens[2:cnt - 2])
                if db2 >= 0 and dc2 == cnt - 4:
                    trim_lo = 2
                    full_doc_tokens = full_doc_tokens[2:cnt - 2]
                    begin += 2
                    cnt -= 4
                    cnt_map = cnt - tail_use
                    db, dc = db2, dc2
            if db < 0 or dc != cnt:
                raise ValueError(f"Token alignment mismatch: db={db} dc={dc} cnt={cnt}")

        ident = uuid.uuid4().hex
        fdec = self.swat_dir / ident
        fdec.mkdir(parents=True, exist_ok=True)
        try:
            o_d = dec.swat(dict(
                id=ident, op="features", prompt=dec_prompt,
                hidden_layers=slot["dec_layers"], dtype="f16", reuse_ctx=True,
            ))
            h_raw = np.stack([
                np.fromfile(fdec / f"H-{L}.f16", np.float16).reshape(-1, 2560)[db:db + cnt]
                for L in slot["dec_layers"]
            ], axis=1)
        finally:
            shutil.rmtree(fdec, ignore_errors=True)
        s_dec8 = time.monotonic() - t0

        t_m0 = time.monotonic()
        toks_np = np.asarray(full_doc_tokens, dtype=np.int64)
        me_np = np.array(slot["embd"][toks_np], dtype=np.float32) * 16.0
        bundle = slot["bundle"]
        n_qsa = slot["n_qsa"]

        with self._gpu_lock, torch.no_grad():
            h8_t = torch.from_numpy(h_raw[:cnt_map]).unsqueeze(0).to(self.dev, dtype=torch.float32)
            me_t = torch.from_numpy(me_np[:cnt_map]).unsqueeze(0).to(self.dev, dtype=torch.float32)
            if self.dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    k_pre, v_pre, idx_pre = bundle["mapper_v3"](h8_t, me_t, consts=bundle["consts"])
            else:
                k_pre, v_pre, idx_pre = bundle["mapper_v3"](h8_t, me_t, consts=bundle["consts"])
            k_l = k_pre[0].float().reshape(cnt_map, n_qsa, 2, 256).permute(1, 0, 2, 3).contiguous()
            v_l = v_pre[0].float().reshape(cnt_map, n_qsa, 2, 256).permute(1, 0, 2, 3).contiguous()
            idx_l = idx_pre[0].float().permute(1, 0, 2).contiguous()  # [N_qsa, cnt_map, 128]
            torch.cuda.synchronize(self.dev)
            s_map = time.monotonic() - t_m0

            t_p0 = time.monotonic()
            pckv_bytes = self._gpu_rope_pack_pckv_bf16(k_l, v_l, idx_l, begin)
            s_pack = time.monotonic() - t_p0

        meta = {
            "version": version,
            "format": "pckv_v1_bf16",
            "begin": begin,
            "cnt": cnt,
            "cnt_map": cnt_map,
            "trim_lo": trim_lo,
            "bytes": len(pckv_bytes),
            "s_dec8": round(s_dec8, 4),
            "s_map": round(s_map, 4),
            "s_pack": round(s_pack, 4),
            "s_total": round(time.monotonic() - t0, 4),
            "ctx_cache_dec": o_d.get("ctx_cache"),
        }
        return pckv_bytes, meta

    def teleport(
        self,
        version: str,
        doc_text: str,
        user_goal: str,
        full_doc_tokens: list[int],
        begin: int,
        mapper_tail: int | None = None,
    ) -> tuple[tuple[memoryview, memoryview], dict[str, Any]]:
        if version not in self.slots:
            raise ValueError(f"Unknown or unloaded mapper version: {version}")
        slot = self.slots[version]
        is_v3 = slot["is_v3"]
        dec: LocalLlamaClient = slot["dec"]
        tail_use = slot["mapper_tail"] if mapper_tail is None else int(mapper_tail)
        cnt = len(full_doc_tokens)
        cnt_map = cnt - tail_use
        if cnt_map < 32:
            raise ValueError(f"cnt_map too small: {cnt_map}")

        t0 = time.monotonic()
        # 1. Tokenize + align + extract 8 layers on LOCAL Spark CUDA llama-server -> /dev/shm RAM-disk!
        if not slot["use_chat_prompt"]:
            dec_prompt = f"{doc_text}\n\nQuestion: {user_goal}" if (slot["dec_include_q"] and user_goal) else doc_text
        else:
            dec_user_msg = (
                f"<document>\n{doc_text}\n</document>\nQuestion: {user_goal}"
                if (slot["dec_include_q"] and user_goal)
                else f"<document>\n{doc_text}\n</document>"
            )
            dec_prep = dec.swat(dict(op="prepare_chat", chat=dict(
                messages=[dict(role="user", content=dec_user_msg)],
                temperature=0, chat_template_kwargs=dict(enable_thinking=False),
            )))
            dec_prompt = dec_prep["prompt"]

        dec_ptoks = dec.tokenize(dec_prompt)
        if len(dec_ptoks) > 15800:
            raise ValueError(f"Decider prompt too long: {len(dec_ptoks)}")
        db, _, dc = align_subsequence(dec_ptoks, full_doc_tokens)
        trim_lo = 0
        if db < 0 or dc != cnt:
            if cnt > 64:
                db2, _, dc2 = align_subsequence(dec_ptoks, full_doc_tokens[2:cnt - 2])
                if db2 >= 0 and dc2 == cnt - 4:
                    trim_lo = 2
                    full_doc_tokens = full_doc_tokens[2:cnt - 2]
                    begin += 2
                    cnt -= 4
                    cnt_map = cnt - tail_use
                    db, dc = db2, dc2
            if db < 0 or dc != cnt:
                raise ValueError(f"Token alignment mismatch: db={db} dc={dc} cnt={cnt}")

        ident = uuid.uuid4().hex
        fdec = self.swat_dir / ident
        fdec.mkdir(parents=True, exist_ok=True)
        try:
            o_d = dec.swat(dict(
                id=ident, op="features", prompt=dec_prompt,
                hidden_layers=slot["dec_layers"], dtype="f16", reuse_ctx=True,
            ))
            if is_v3:
                h_raw = np.stack([
                    np.fromfile(fdec / f"H-{L}.f16", np.float16).reshape(-1, 2560)[db:db + cnt]
                    for L in slot["dec_layers"]
                ], axis=1)  # [cnt, 8, 2560] fp16
            else:
                x4_raw = np.concatenate([
                    np.fromfile(fdec / f"H-{L}.f16", np.float16).reshape(-1, 2560)[db:db + cnt]
                    for L in LAYERS_X
                ], axis=1)
                x2_raw = np.concatenate([
                    np.fromfile(fdec / f"H-{L}.f16", np.float16).reshape(-1, 2560)[db:db + cnt]
                    for L in LAYERS_X2
                ], axis=1)
        finally:
            shutil.rmtree(fdec, ignore_errors=True)
        s_dec8 = time.monotonic() - t0

        # 2. GB10 CUDA Mapper forward + GPU RoPE/Hadamard/FP16 pack
        t_m0 = time.monotonic()
        toks_np = np.asarray(full_doc_tokens, dtype=np.int64)
        me_np = np.array(slot["embd"][toks_np], dtype=np.float32) * 16.0
        bundle = slot["bundle"]
        n_qsa = slot["n_qsa"]

        with self._gpu_lock, torch.no_grad():
            if is_v3:
                h8_t = torch.from_numpy(h_raw[:cnt_map]).unsqueeze(0).to(self.dev, dtype=torch.float32)
                me_t = torch.from_numpy(me_np[:cnt_map]).unsqueeze(0).to(self.dev, dtype=torch.float32)
                if self.dev.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        k_pre, v_pre, idx_pre = bundle["mapper_v3"](h8_t, me_t, consts=bundle["consts"])
                else:
                    k_pre, v_pre, idx_pre = bundle["mapper_v3"](h8_t, me_t, consts=bundle["consts"])
                k_l = torch.zeros((n_qsa, cnt, 2, 256), device=self.dev, dtype=torch.float32)
                v_l = torch.zeros((n_qsa, cnt, 2, 256), device=self.dev, dtype=torch.float32)
                idx_l = torch.zeros((n_qsa, cnt, 256), device=self.dev, dtype=torch.float32)
                k_l[:, :cnt_map] = k_pre[0].float().reshape(cnt_map, n_qsa, 2, 256).permute(1, 0, 2, 3)
                v_l[:, :cnt_map] = v_pre[0].float().reshape(cnt_map, n_qsa, 2, 256).permute(1, 0, 2, 3)
                idx_l[:, :cnt_map, :128] = idx_pre[0].float().permute(1, 0, 2)
                idx_l[:, :cnt_map, 128:] = slot["idx_tail_mean"][:, None, :]
            else:
                x4_t = torch.from_numpy(x4_raw).to(self.dev, dtype=torch.float32)
                x2_t = torch.from_numpy(x2_raw).to(self.dev, dtype=torch.float32)
                xt4 = (x4_t - bundle["x_mean_4"]) / bundle["x_std_4"]
                xr = ((torch.cat([x4_t, x2_t], dim=-1) - bundle["x_mean_8"]) / bundle["x_std_8"]).unsqueeze(0)
                tt = torch.from_numpy(toks_np).to(self.dev)
                pos = torch.arange(cnt, device=self.dev)
                h = bundle["mapper_base"].features(xt4[None], tt[None], pos[None])
                me_t = torch.from_numpy(me_np).unsqueeze(0).to(self.dev, dtype=torch.float32)
                kv24_t, idx12_t = predict_kv_with_heads(
                    bundle["mapper_base"], bundle["khead"], bundle["vhead"], bundle["consts"],
                    h, xr, me_t, idxhead=bundle.get("idxhead"),
                )
                # kv24_t: [2*n_qsa, T, 512], idx12_t: [n_qsa, T, 256]
                k_l = kv24_t[0::2].float().reshape(n_qsa, cnt, 2, 256).contiguous()
                v_l = kv24_t[1::2].float().reshape(n_qsa, cnt, 2, 256).contiguous()
                idx_l = idx12_t.float().contiguous()

            torch.cuda.synchronize(self.dev)
            s_map = time.monotonic() - t_m0

            t_p0 = time.monotonic()
            kv_mv, idx_mv = self._gpu_rope_hadamard_pack_f16(k_l, v_l, idx_l, begin)
            s_pack = time.monotonic() - t_p0
            total_bytes = len(kv_mv) + len(idx_mv)

        meta = {
            "version": version,
            "begin": begin,
            "cnt": cnt,
            "cnt_map": cnt_map,
            "trim_lo": trim_lo,
            "bytes": total_bytes,
            "s_dec8": round(s_dec8, 4),
            "s_map": round(s_map, 4),
            "s_pack": round(s_pack, 4),
            "s_total": round(time.monotonic() - t0, 4),
            "ctx_cache_dec": o_d.get("ctx_cache"),
        }
        return (kv_mv, idx_mv), meta


def serve(engine: SparkMapperEngine, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"ok": True, "slots": list(engine.slots.keys()), "device": str(engine.dev)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            if self.path not in ("/v1/teleport_kv", "/v1/teleport_pckv"):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n)
            try:
                req = json.loads(raw.decode("utf-8"))
                if self.path == "/v1/teleport_pckv":
                    pckv_bytes, meta = engine.teleport_pckv(
                        version=req["version"],
                        doc_text=req["doc_text"],
                        user_goal=req.get("user_goal", ""),
                        full_doc_tokens=req["full_doc_tokens"],
                        begin=int(req["begin"]),
                        mapper_tail=req.get("mapper_tail"),
                    )
                    full_meta_bytes = json.dumps(meta).encode("utf-8")
                    hdr = len(full_meta_bytes).to_bytes(4, "little")
                    total_len = len(hdr) + len(full_meta_bytes) + len(pckv_bytes)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(total_len))
                    self.send_header("X-Teleport-Meta", full_meta_bytes.decode("utf-8")[:512])
                    self.end_headers()
                    self.wfile.write(hdr)
                    self.wfile.write(full_meta_bytes)
                    self.wfile.write(pckv_bytes)
                    print(
                        f"[spark-mapper] PCKV {meta['version']} T={meta['cnt_map']}/{meta['cnt']} -> {meta['bytes']/1e6:.1f}MB "
                        f"dec8={meta['s_dec8']*1000:.0f}ms map={meta['s_map']*1000:.0f}ms pack={meta['s_pack']*1000:.0f}ms "
                        f"total={meta['s_total']*1000:.0f}ms",
                        flush=True,
                    )
                    return
                (kv_mv, idx_mv), meta = engine.teleport(
                    version=req["version"],
                    doc_text=req["doc_text"],
                    user_goal=req.get("user_goal", ""),
                    full_doc_tokens=req["full_doc_tokens"],
                    begin=int(req["begin"]),
                    mapper_tail=req.get("mapper_tail"),
                )
                meta_hdr = json.dumps({k: v for k, v in meta.items() if k not in ("recurrent_gamma_b64", "recurrent_f16_b64")})
                # Zero-copy binary stream: [4B uint32 meta_len][meta_json_utf8][kv_f16][idx_f16]
                full_meta_bytes = json.dumps(meta).encode("utf-8")
                hdr = len(full_meta_bytes).to_bytes(4, "little")
                total_len = len(hdr) + len(full_meta_bytes) + len(kv_mv) + len(idx_mv)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(total_len))
                self.send_header("X-Teleport-Meta", meta_hdr[:512])
                self.end_headers()
                self.wfile.write(hdr)
                self.wfile.write(full_meta_bytes)
                self.wfile.write(kv_mv)
                self.wfile.write(idx_mv)
                print(
                    f"[spark-mapper] {meta['version']} T={meta['cnt']} -> {meta['bytes']/1e6:.1f}MB "
                    f"dec8={meta['s_dec8']*1000:.0f}ms map={meta['s_map']*1000:.0f}ms pack={meta['s_pack']*1000:.0f}ms "
                    f"total={meta['s_total']*1000:.0f}ms",
                    flush=True,
                )
            except Exception as exc:
                import traceback
                traceback.print_exc()
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"[spark-mapper] listening on http://{host}:{port}/v1/teleport_kv (slots={list(engine.slots.keys())})", flush=True)
    httpd.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="PreCogKV On-Spark CUDA KV Teleportation Daemon")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18098)
    ap.add_argument("--swat-dir", default="/dev/shm/swat_spark")
    ap.add_argument("--v3-bundle", default=None)
    ap.add_argument("--v3-embd", default=None)
    ap.add_argument("--v3-dec-url", default=None)
    ap.add_argument("--v2-bundle", default=None)
    ap.add_argument("--v2-embd", default=None)
    ap.add_argument("--v2-dec-url", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    engine = SparkMapperEngine(
        swat_shm_dir=args.swat_dir,
        v3_bundle=args.v3_bundle, v3_embd=args.v3_embd, v3_dec_url=args.v3_dec_url,
        v2_bundle=args.v2_bundle, v2_embd=args.v2_embd, v2_dec_url=args.v2_dec_url,
        device=args.device,
    )
    serve(engine, args.host, args.port)


if __name__ == "__main__":
    main()
