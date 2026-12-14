"""Exact KV-cache geometry transforms for Qwen3.8-Flash-Next (RoPE theta=1e7 + Hadamard q8_0)."""
from __future__ import annotations

import json
import re
import uuid
import numpy as np

QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
ROPE_FREQ = (10_000_000.0 ** (-np.arange(32, dtype=np.float32) / 32.0)).astype(np.float32)
HADAMARD_BLOCK = {"K": 256, "V": 64}


def rope_rotate_keys(keys: np.ndarray, positions: np.ndarray, inv: bool = False) -> np.ndarray:
    """Apply partial Neox-style RoPE on dims 0..63 pairs (j, j+32) of keys [T, 2, 256]."""
    def _rot_chunk(k: np.ndarray, pos: np.ndarray) -> np.ndarray:
        th = pos.astype(np.float32)[:, None] * ROPE_FREQ[None, :]
        c, s = np.cos(th), np.sin(th)
        y = k.copy()
        for h in range(k.shape[1]):
            a = k[:, h, 0:32].copy()
            b = k[:, h, 32:64].copy()
            if inv:
                y[:, h, 0:32] = a * c + b * s
                y[:, h, 32:64] = -a * s + b * c
            else:
                y[:, h, 0:32] = a * c - b * s
                y[:, h, 32:64] = a * s + b * c
        return y

    if len(keys) <= 1024:
        return _rot_chunk(keys, positions)
    out = np.empty_like(keys)
    for start in range(0, len(keys), 512):
        out[start:start + 512] = _rot_chunk(keys[start:start + 512], positions[start:start + 512])
    return out


def hadamard_cache_rotation(rows: np.ndarray, kind: str) -> np.ndarray:
    """Orthonormal Walsh-Hadamard transform used by Qwen3.8 q8_0 KV cache (K: 256, V: 64)."""
    n = HADAMARD_BLOCK[kind]
    out = rows.copy().reshape(-1, n)
    for start in range(0, len(out), 32):
        block = out[start:start + 32]
        step = 1
        while step < n:
            view = block.reshape(-1, n // (2 * step), 2, step)
            a = view[:, :, 0].copy()
            b = view[:, :, 1].copy()
            np.add(a, b, out=view[:, :, 0])
            np.subtract(a, b, out=view[:, :, 1])
            step *= 2
    return (out / np.float32(np.sqrt(n))).reshape(rows.shape)


def prepare_insert_tensors(
    kv24: np.ndarray,
    idx12: np.ndarray,
    begin: int,
    qsa_layers: list[int] | None = None,
    use_hadamard: bool = True,
) -> dict[str, np.ndarray]:
    """Transform canonical kv [2*N_qsa, T, 512] + idx [N_qsa, T, 256] into cache-basis float32 dict."""
    layers = qsa_layers if qsa_layers is not None else QSA_LAYERS
    t = kv24.shape[1]
    pos = np.arange(begin, begin + t, dtype=np.int64)
    tensors: dict[str, np.ndarray] = {}
    for i, layer in enumerate(layers):
        k = rope_rotate_keys(kv24[2 * i].reshape(t, 2, 256).astype(np.float32), pos)
        tensors[f"K-{layer}"] = np.ascontiguousarray(
            hadamard_cache_rotation(k, "K") if use_hadamard else k, dtype=np.float32
        )
        v = kv24[2 * i + 1].reshape(t, 2, 256).astype(np.float32)
        tensors[f"V-{layer}"] = np.ascontiguousarray(
            hadamard_cache_rotation(v, "V") if use_hadamard else v, dtype=np.float32
        )
        tensors[f"I-{layer}"] = np.ascontiguousarray(idx12[i], dtype=np.float32)
    return tensors


def pack_insert_buffer(
    tensors: dict[str, np.ndarray],
    dtype: str = "f16",
    qsa_layers: list[int] | None = None,
) -> bytes:
    """Pack K/V (N_qsa layers) then I (N_qsa indexer layers) into one contiguous binary buffer for Transport v2."""
    layers = qsa_layers if qsa_layers is not None else QSA_LAYERS
    np_dt = np.float16 if dtype == "f16" else np.float32
    chunks: list[bytes] = []
    for layer in layers:
        chunks.append(np.ascontiguousarray(tensors[f"K-{layer}"], dtype=np_dt).tobytes())
        chunks.append(np.ascontiguousarray(tensors[f"V-{layer}"], dtype=np_dt).tobytes())
    for layer in layers:
        chunks.append(np.ascontiguousarray(tensors[f"I-{layer}"], dtype=np_dt).tobytes())
    return b"".join(chunks)


def pack_recurrent_buffer(
    gconv_r: dict[int, np.ndarray],
    rs_layers: list[int],
    s_mean: np.ndarray,
    conv_only: bool = False,
    dtype: str = "f16",
) -> bytes:
    """Pack 36 recurrent layers (R-il [, S-il]) in ascending layer order for single-file/inline Transport v2."""
    np_dt = np.float16 if dtype == "f16" else np.float32
    chunks: list[bytes] = []
    for idx, layer in enumerate(rs_layers):
        chunks.append(np.ascontiguousarray(gconv_r[int(layer)], dtype=np_dt).tobytes())
        if not conv_only:
            chunks.append(np.ascontiguousarray(s_mean[idx], dtype=np_dt).tobytes())
    return b"".join(chunks)


def align_subsequence(full_tokens: list[int], sub_tokens: list[int]) -> tuple[int, int, int]:
    """Find exact (or trimmed-boundary) match of sub_tokens inside full_tokens -> (begin, end, count)."""
    n, m = len(full_tokens), len(sub_tokens)
    if m < 4 or m > n:
        return -1, -1, 0
    # Try exact match first, then trim 1..3 boundary tokens (BPE merge edge)
    for trim in (0, 1, 2, 3):
        lo = trim
        hi = m - trim
        if hi - lo < 4:
            break
        needle = sub_tokens[lo:hi]
        k = len(needle)
        first = needle[0]
        # Search from end (most recent tool output)
        for i in range(n - k, -1, -1):
            if full_tokens[i] == first and full_tokens[i:i + k] == needle:
                return i, i + k, k
    return -1, -1, 0


def parse_qwen_tool_calls(text: str) -> tuple[list[dict], str]:
    """Parse Qwen3.x XML <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>."""
    calls = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.S):
        fm = re.search(r"<function=([^>\s]+)>", block)
        if not fm:
            continue
        name = fm.group(1).strip()
        args = {}
        for pk, pv in re.findall(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", block, flags=re.S):
            v = pv.strip()
            try:
                args[pk.strip()] = json.loads(v)
            except Exception:
                args[pk.strip()] = v
        calls.append(dict(
            id="call_" + uuid.uuid4().hex[:10],
            type="function",
            function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)),
        ))
    clean = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    return calls, clean
