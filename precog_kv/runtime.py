"""PreCogKV 1.0 Production Runtime: Decider -> Reasoning-Aware Policy -> Projector / Format Gate -> Structured Mapper."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .format_gate import is_structured_payload
from .kv_math import (
    QSA_LAYERS,
    align_subsequence,
    pack_insert_buffer,
    pack_recurrent_buffer,
    parse_qwen_tool_calls,
    prepare_insert_tensors,
)
from .models import load_precog_bundle, predict_kv_with_heads
from .transport import LlamaEndpoint

LAYERS_X = [7, 15, 23, 31]
LAYERS_X2 = [3, 11, 19, 27]
ALL_DEC_LAYERS = sorted(LAYERS_X + LAYERS_X2)

NO_TOOL_DESC = (
    "Do not call any tool. Answer the user directly from the conversation and any tool outputs already present, "
    "or ask a brief clarifying question if critical information is missing."
)
ACTION_INSTR = (
    "Choose the single best next action for the assistant right now: either call one tool whose parameters can be "
    "filled from the conversation, or choose no_tool to answer directly."
)
REASONING_INSTR = "How much step-by-step reasoning does the assistant need before responding?"
REASONING_CRITERIA = {
    "none": "No reasoning needed: simple lookup, direct factual extraction, or straightforward tool call.",
    "low": "Brief check: minor arithmetic, string operation, or parameter selection.",
    "medium": "Moderate reasoning: multi-step tool chaining, disambiguation, or multi-city comparison.",
    "high": "Deep reasoning: math word problem, combinatorics, complex logic, or coding analysis.",
}
REASONING_BUDGETS = {"none": 0, "low": 192, "medium": 384, "high": 768}


def _tool_summary(t: dict[str, Any]) -> str:
    fn = t.get("function", {})
    name = fn.get("name", "")
    desc = (fn.get("description") or "").strip().replace("\n", " ")[:180]
    params = list((fn.get("parameters") or {}).get("properties", {}).keys())[:8]
    return f"{name}({', '.join(params)}): {desc}"


def _decider_context(
    messages: list[dict[str, Any]],
    max_tool_chars: int = 750,
    max_system_chars: int = 300,
    max_user_chars: int = 850,
    max_recent_messages: int = 4,
    max_total_chars: int = 2200,
) -> str:
    """Build compact, bounded conversation state for the non-causal 4B Decider (guaranteed << 8192 tokens)."""
    sys_msgs = [m for m in messages if m.get("role") == "system"]
    other_msgs = [m for m in messages if m.get("role") != "system"]
    if len(other_msgs) > max_recent_messages:
        other_msgs = other_msgs[-max_recent_messages:]

    last_tool_idx = -1
    for i in range(len(other_msgs) - 1, -1, -1):
        if other_msgs[i].get("role") == "tool":
            last_tool_idx = i
            break

    trimmed: list[dict[str, Any]] = []
    if sys_msgs:
        raw_sys = "\n".join(str(m.get("content", "")) for m in sys_msgs).strip()
        if raw_sys:
            if len(raw_sys) > max_system_chars:
                raw_sys = raw_sys[:max_system_chars] + " ... [system prompt trimmed]"
            trimmed.append({"role": "system", "content": raw_sys})

    for idx, m in enumerate(other_msgs):
        role = m.get("role")
        if role == "tool":
            raw_c = str(m.get("content", ""))
            limit = max_tool_chars if idx == last_tool_idx else min(400, max_tool_chars)
            if len(raw_c) > limit:
                c = (
                    raw_c[:limit]
                    + f"\n[TRUNCATED: showing {limit} of {len(raw_c)} chars — "
                    + "call the tool again with next offset/page if more data is needed]"
                )
            else:
                c = raw_c
            trimmed.append({"role": "tool", "name": m.get("name", ""), "content": c})
        elif role == "user":
            raw_u = str(m.get("content", ""))
            if len(raw_u) > max_user_chars:
                raw_u = raw_u[:800] + "\n... [trimmed] ...\n" + raw_u[-(max_user_chars - 800):]
            trimmed.append({"role": "user", "content": raw_u})
        elif role == "assistant":
            nm: dict[str, Any] = {"role": "assistant"}
            raw_a = str(m.get("content") or "")
            if raw_a:
                nm["content"] = raw_a[:800] + (" ..." if len(raw_a) > 800 else "")
            if m.get("tool_calls"):
                compact_calls = []
                for tc in m["tool_calls"][:4]:
                    fn = tc.get("function") or {}
                    args_s = fn.get("arguments", "")
                    if not isinstance(args_s, str):
                        args_s = json.dumps(args_s, ensure_ascii=False)
                    compact_calls.append({"name": fn.get("name", ""), "arguments": args_s[:200]})
                nm["tool_calls"] = compact_calls
            trimmed.append(nm)
        else:
            trimmed.append({"role": str(role), "content": str(m.get("content", ""))[:400]})

    # Hard total character cap so non-causal Decider NEVER approaches its 8192-token batch limit
    s = json.dumps({"conversation": trimmed}, ensure_ascii=False)
    while len(s) > max_total_chars and len(trimmed) > 2:
        drop_idx = 1 if trimmed[0].get("role") == "system" else 0
        trimmed.pop(drop_idx)
        s = json.dumps({"conversation": trimmed}, ensure_ascii=False)
    if len(s) > max_total_chars:
        s = s[:max_total_chars]
    return s


_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_FETCH_TOOL_RE = re.compile(r"(fetch|http|url|web_get|browse|scrape|curl)", re.IGNORECASE)


def _needs_url_fetch_guard(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    chosen: str,
) -> bool:
    """P2 URL guard: never suppress a fetch tool when the latest user turn contains an explicit URL."""
    if chosen != "no_tool" or not tools or not messages:
        return False
    last_user_idx = -1
    last_user_text = ""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user_idx = i
            last_user_text = str(messages[i].get("content", ""))
            break
    if last_user_idx < 0 or not _URL_RE.search(last_user_text):
        return False
    # Only fire before a tool has already been executed for this user turn
    if any(m.get("role") == "tool" for m in messages[last_user_idx + 1:]):
        return False
    return any(_FETCH_TOOL_RE.search(str(t.get("function", {}).get("name", ""))) for t in tools)


class PreCogKVRuntime:
    """End-to-end PreCogKV 1.0 runtime (Steering Projector + Format Gate + Structured KV Mapper + Transport v2)."""

    def __init__(
        self,
        endpoint: LlamaEndpoint,
        bundle_dir: str | Path,
        token_embd_path: str | Path,
        device: str = "auto",
        confidence_threshold: float = 0.75,
        respect_reasoning: bool = True,
        mapper_tail: int = 256,
        n_ctx_pinned: int = 32768,
        use_transport_v2: bool = True,
        use_single_pass_h31: bool = True,
        h31_mode: str = "state_end",
        use_speculative: bool = True,
        decider_include_question: bool = True,
        parallel_turn1: bool | None = None,
        fast_bypass_chars: int = 1500,
    ):
        self.ep = endpoint
        self.bundle = load_precog_bundle(bundle_dir, device=device)
        self.dev = self.bundle["device"]
        self.proj = self.bundle["projector"]
        self.mapper_v3 = self.bundle.get("mapper_v3")
        self.is_v3 = self.mapper_v3 is not None
        self.m_base = self.bundle["mapper_base"]
        self.khead = self.bundle["khead"]
        self.vhead = self.bundle["vhead"]
        self.idxhead = self.bundle.get("idxhead")
        self.consts = self.bundle["consts"]
        self.qsa_layers = [int(x) for x in self.bundle["config"].get("qsa_layers", QSA_LAYERS)]
        self.n_qsa = len(self.qsa_layers)
        self.dec_layers_v3 = [int(x) for x in self.bundle["config"].get("decider_layers", ALL_DEC_LAYERS)]
        self.decider_include_question = decider_include_question
        self.main_emb = np.load(Path(token_embd_path).expanduser(), mmap_mode="r")

        self.k_slots = self.proj.k_slots
        self.no_tool_mode = str(self.bundle["config"].get("components", {}).get("projector_no_tool_mode", "lexical"))
        self.placeholder = "<|im_end|>" * self.k_slots
        self.confidence_threshold = confidence_threshold
        self.respect_reasoning = respect_reasoning
        self.mapper_tail = int(os.environ.get("PRECOG_V3_MAPPER_TAIL", "0")) if self.is_v3 else mapper_tail
        self.n_ctx_pinned = n_ctx_pinned
        self.use_transport_v2 = use_transport_v2
        self.use_single_pass_h31 = use_single_pass_h31
        self.h31_mode = h31_mode
        self.use_speculative = use_speculative
        env_par1 = os.environ.get("PRECOG_PARALLEL_TURN1")
        self.parallel_turn1 = (
            (env_par1.strip().lower() not in ("0", "false", "no", "off"))
            if (parallel_turn1 is None and env_par1 is not None)
            else (True if parallel_turn1 is None else bool(parallel_turn1))
        )
        self.fast_bypass_chars = fast_bypass_chars
        self._native_cached_tokens: int = 0
        self._swat_rolling_tokens: int = 0
        self._slot_tok_cache: dict[tuple[int, str, str], tuple[list[int], list[float]]] = {}
        self._hdr_tok_len_cache: dict[str, int] = {}
        self._par_pool = ThreadPoolExecutor(max_workers=2)
        # Pre-pack recurrent constants once in RAM for zero-overhead Mapper Transport v2 (v1/v2 only; v3 uses gamma_only)
        self._packed_recr_f16: bytes | None = (
            None if self.is_v3 else pack_recurrent_buffer(
                self.bundle["gconv_r"], self.bundle["rs_layers"], self.bundle["s_mean"], conv_only=False, dtype="f16",
            )
        )
        gamma_sig = self.bundle.get("gamma_sig")
        self._recurrent_gamma_b64: str | None = (
            base64.b64encode(np.ascontiguousarray(gamma_sig, dtype=np.float32).tobytes()).decode("ascii")
            if gamma_sig is not None
            else None
        )

        # Warmup GPU/MPS kernels once
        with torch.no_grad():
            z = torch.zeros((1, 2560), device=self.dev)
            e = torch.zeros((1, self.k_slots, int(self.main_emb.shape[1])), device=self.dev)
            m = torch.ones((1, self.k_slots), device=self.dev)
            s = torch.zeros((1, 4), device=self.dev)
            self.proj(z, e, m, s, self.consts)
            self._sync()

    def _sync(self) -> None:
        if self.dev == "mps":
            torch.mps.synchronize()
        elif self.dev == "cuda":
            torch.cuda.synchronize()

    @staticmethod
    def _decode_h31(h31_b64: str | None) -> np.ndarray | None:
        if not h31_b64:
            return None
        vec = np.frombuffer(base64.b64decode(h31_b64), dtype=np.float32).copy()
        return vec if vec.shape == (2560,) else None

    def decide(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        """Run Spark/Local Decider (4B non-causal) to pick next action + reasoning level (+ single-pass H-31)."""
        state = _decider_context(messages)
        want_h31 = self.use_transport_v2 and self.use_single_pass_h31
        if not tools:
            if want_h31:
                ans, s_dec, h31_b64 = self.ep.decide(
                    state,
                    {"reasoning": dict(type="choice", instructions=REASONING_INSTR, criteria=REASONING_CRITERIA)},
                    return_h31=True, h31_mode=self.h31_mode,
                )
            else:
                ans, s_dec = self.ep.decide(state, {
                    "reasoning": dict(type="choice", instructions=REASONING_INSTR, criteria=REASONING_CRITERIA),
                })
                h31_b64 = None
            return dict(
                tool="no_tool", confidence=1.0, margin=1.0, confident=True,
                reasoning=ans["reasoning"]["choice"], seconds=s_dec,
                h31=self._decode_h31(h31_b64),
            )

        # Flat single-pass for <=12 tools; chunked 2-pass group routing for large tool catalogs (e.g. 40+ MCP tools)
        if len(tools) <= 12:
            criteria = {"no_tool": NO_TOOL_DESC} | {f"tool_{i}": _tool_summary(t) for i, t in enumerate(tools)}
            q_map = {
                "action": dict(type="choice", instructions=ACTION_INSTR, criteria=criteria),
                "reasoning": dict(type="choice", instructions=REASONING_INSTR, criteria=REASONING_CRITERIA),
            }
            if want_h31:
                ans, s_dec, h31_b64 = self.ep.decide(state, q_map, return_h31=True, h31_mode=self.h31_mode)
            else:
                ans, s_dec = self.ep.decide(state, q_map)
                h31_b64 = None
            act = ans["action"]
            probs = sorted(act["probabilities"].values(), reverse=True)
            conf = float(act["probabilities"][act["choice"]])
            margin = float(probs[0] - probs[1]) if len(probs) > 1 else conf
            chosen = "no_tool" if act["choice"] == "no_tool" else tools[int(act["choice"].split("_")[1])]["function"]["name"]
            return dict(
                tool=chosen, confidence=conf, margin=margin, confident=(conf >= self.confidence_threshold),
                reasoning=ans["reasoning"]["choice"], seconds=s_dec,
                h31=self._decode_h31(h31_b64),
            )

        # Group tools in chunks of 8
        groups = [tools[i:i + 8] for i in range(0, len(tools), 8)]
        g_crit = {
            f"group_{i}": ", ".join(t["function"]["name"] for t in grp)
            for i, grp in enumerate(groups)
        }
        a1, s1 = self.ep.decide(state, {
            "group": dict(type="choice", instructions="Choose the tool group closest to the next action.", criteria=g_crit),
            "reasoning": dict(type="choice", instructions=REASONING_INSTR, criteria=REASONING_CRITERIA),
        })
        avail = groups[int(a1["group"]["choice"].split("_")[1])]
        criteria = {"no_tool": NO_TOOL_DESC} | {f"tool_{i}": _tool_summary(t) for i, t in enumerate(avail)}
        q2 = {"action": dict(type="choice", instructions=ACTION_INSTR, criteria=criteria)}
        if want_h31:
            a2, s2, h31_b64 = self.ep.decide(state, q2, return_h31=True, h31_mode=self.h31_mode)
        else:
            a2, s2 = self.ep.decide(state, q2)
            h31_b64 = None
        act = a2["action"]
        probs = sorted(act["probabilities"].values(), reverse=True)
        conf = float(act["probabilities"][act["choice"]])
        margin = float(probs[0] - probs[1]) if len(probs) > 1 else conf
        chosen = "no_tool" if act["choice"] == "no_tool" else avail[int(act["choice"].split("_")[1])]["function"]["name"]
        return dict(
            tool=chosen, confidence=conf, margin=margin, confident=(conf >= self.confidence_threshold),
            reasoning=a1["reasoning"]["choice"], seconds=s1 + s2,
            h31=self._decode_h31(h31_b64),
        )

    def _decider_h31(self, messages: list[dict[str, Any]]) -> tuple[np.ndarray, float, dict[str, Any]]:
        t0 = time.monotonic()
        p_dec = _decider_context(messages)
        if len(p_dec) > 12000:
            p_dec = p_dec[-12000:]
        ident = uuid.uuid4().hex
        if self.use_transport_v2:
            o = self.ep.swat("dec", dict(
                id=ident, op="features", prompt=p_dec, hidden_layers=[31], tail=4,
                last_token_only=True, dtype="f32", reuse_ctx=True,
            ))
            raw_b = base64.b64decode(o["last_hidden"]["31"])
            vec = np.frombuffer(raw_b, dtype=np.float32).copy()
            return vec, time.monotonic() - t0, o.get("ctx_cache") or {}
        folder = self.ep.swat_dir / ident
        folder.mkdir(parents=True, exist_ok=True)
        try:
            o = self.ep.swat("dec", dict(id=ident, op="features", prompt=p_dec, hidden_layers=[31], tail=4, reuse_ctx=False))
            vec = np.fromfile(folder / "H-31.f32", np.float32).reshape(-1, 2560)[-1].copy()
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        return vec, time.monotonic() - t0, o.get("ctx_cache") or {}

    def _write_insert_files(self, folder: Path, tensors: dict[str, np.ndarray], include_recurrent: bool = False) -> None:
        for tag, arr in tensors.items():
            arr.tofile(folder / f"raw_{tag}.f32")
        if include_recurrent:
            for L, arr_r in self.bundle["gconv_r"].items():
                arr_r.tofile(folder / f"raw_RS_R-{L}.f32")
            for L, arr_s in zip(self.bundle["rs_layers"], self.bundle["s_mean"]):
                np.ascontiguousarray(arr_s, dtype=np.float32).tofile(folder / f"raw_RS_S-{L}.f32")

    def run_mapper(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_text: str,
        user_goal: str,
        max_tokens: int = 512,
        prefix_at: int = 0,
    ) -> dict[str, Any] | None:
        """Teleport a large structured tool payload directly into Main's KV cache (0 GB kNN)."""
        t0 = time.monotonic()
        if self.is_v3:
            # PreCogKV v3 (Qwen4-35B): exact parity with Stage 2/3 training — append the concise question
            # suffix AFTER the injected tool output so QSA + Lightning Indexer queries carry the lookup key!
            msgs_m = list(messages) + [
                dict(role="user", content=f"Using only the tool output above, answer concisely: {user_goal}")
            ]
            chat: dict[str, Any] = dict(messages=msgs_m, temperature=0, chat_template_kwargs=dict(enable_thinking=False))
            if tools:
                chat["tools"] = tools
            prep = self.ep.swat("main", dict(op="prepare_chat", chat=chat))
            full_toks = self.ep.tokenize("main", prep["prompt"])
            doc_toks = self.ep.tokenize("main", tool_text)
            begin, _, cnt = align_subsequence(full_toks, doc_toks)
            cnt_map = cnt - self.mapper_tail
            if begin < 0 or cnt_map < 32 or cnt > 4096:
                return None

            # 1. Decider v1.3 8-layer extraction on raw doc_text (+ optional Question suffix)
            t_d0 = time.monotonic()
            dec_prompt = (
                f"{tool_text}\n\nQuestion: {user_goal}"
                if (self.decider_include_question and user_goal)
                else tool_text
            )
            dec_ptoks = self.ep.tokenize("dec", dec_prompt)
            if len(dec_ptoks) > 15800:
                return None
            db, _, dc = align_subsequence(dec_ptoks, full_toks[begin:begin + cnt])
            if db < 0 or dc != cnt:
                return None

            ident_d = uuid.uuid4().hex
            fdec = self.ep.swat_dir / ident_d
            fdec.mkdir(parents=True, exist_ok=True)
            try:
                o_d = self.ep.swat("dec", dict(
                    id=ident_d, op="features", prompt=dec_prompt,
                    hidden_layers=self.dec_layers_v3, dtype="f16", reuse_ctx=True,
                ))
                h8_np = np.stack([
                    np.fromfile(fdec / f"H-{L}.f16", np.float16).reshape(-1, 2560)[db:db + cnt].astype(np.float32)
                    for L in self.dec_layers_v3
                ], axis=1)  # [cnt, 8, 2560]
            finally:
                shutil.rmtree(fdec, ignore_errors=True)
            s_dec8 = time.monotonic() - t_d0

            # 2. NativeMapperV3 forward -> pre-RoPE K, V, Idx (10 QSA layers)
            t_mp0 = time.monotonic()
            toks_np = np.asarray(full_toks[begin:begin + cnt], dtype=np.int64)
            with torch.no_grad():
                h8_t = torch.from_numpy(h8_np).unsqueeze(0).to(self.dev)
                me_t = torch.from_numpy(np.array(self.main_emb[toks_np], dtype=np.float32) * 16.0).unsqueeze(0).to(self.dev)
                k_pre, v_pre, idx_pre = self.mapper_v3(h8_t, me_t, consts=self.consts)
                kp = k_pre[0].reshape(cnt, self.n_qsa, 512).float().cpu().numpy()
                vp = v_pre[0].reshape(cnt, self.n_qsa, 512).float().cpu().numpy()
                kv_np = np.zeros((2 * self.n_qsa, cnt, 512), dtype=np.float32)
                kv_np[0::2] = kp.transpose(1, 0, 2)
                kv_np[1::2] = vp.transpose(1, 0, 2)
                idx_np = np.zeros((self.n_qsa, cnt, 256), dtype=np.float32)
                idx_np[:, :, :128] = idx_pre[0].float().cpu().numpy().transpose(1, 0, 2)
                self._sync()
            s_map = time.monotonic() - t_mp0

            # 3. Main KV insert (with optional hybrid mapper_tail replay + zero-payload gamma scaling on 30 GDN layers) + MTP decode
            t_m0 = time.monotonic()
            tensors = prepare_insert_tensors(kv_np, idx_np, begin, qsa_layers=self.qsa_layers)
            ident_m = uuid.uuid4().hex
            folder = self.ep.swat_dir / ident_m
            folder.mkdir(parents=True, exist_ok=True)
            try:
                (folder / "raw_packed.f16").write_bytes(pack_insert_buffer(tensors, dtype="f16", qsa_layers=self.qsa_layers))
                ins_spec: dict[str, Any] = dict(
                    begin=begin, count=cnt_map, row0=begin, file_rows=cnt, patch="raw",
                    packed_file="raw_packed.f16", packed_dtype="f16",
                )
                if self._recurrent_gamma_b64 is not None:
                    ins_spec["recurrent"] = "gamma"
                    ins_spec["recurrent_gamma_b64"] = self._recurrent_gamma_b64
                req: dict[str, Any] = dict(
                    id=ident_m, op="generate", prompt=prep["prompt"], patch="none",
                    tail=min(len(full_toks) - 1, max(32, self.mapper_tail)), replay=1, n_predict=max_tokens, sampling=prep,
                    prefix_cache=(prefix_at > 0), prefix_at=prefix_at, reuse_ctx=True,
                    speculative=self.use_speculative, n_ctx=self.n_ctx_pinned,
                    insert=ins_spec,
                )
                o = self.ep.swat("main", req)
                raw = (o.get("content") or "").strip()
                pc = o.get("prefix_cache") or {}
                if pc.get("rolling_tokens"):
                    self._swat_rolling_tokens = int(pc["rolling_tokens"])
            finally:
                shutil.rmtree(folder, ignore_errors=True)
            s_main = time.monotonic() - t_m0

            calls, clean = parse_qwen_tool_calls(raw)
            return dict(
                path="precog_mapper",
                calls=calls,
                content=clean,
                raw=raw,
                mapped_tokens=cnt_map,
                doc_tokens=cnt,
                seconds_total=time.monotonic() - t0,
                seconds_dec_8l=s_dec8,
                seconds_map=s_map,
                seconds_main=s_main,
                insert_timing=o.get("insert_timing"),
                prefix_cache=o.get("prefix_cache"),
                ctx_cache_main=o.get("ctx_cache"),
                ctx_cache_dec=o_d.get("ctx_cache"),
                speculative=o.get("speculative"),
            )

        msgs_m = list(messages) + [dict(role="user", content=f"Using only the tool output above, answer concisely: {user_goal}")]
        chat: dict[str, Any] = dict(messages=msgs_m, temperature=0, chat_template_kwargs=dict(enable_thinking=False))
        if tools:
            chat["tools"] = tools
        prep = self.ep.swat("main", dict(op="prepare_chat", chat=chat))
        full_toks = self.ep.tokenize("main", prep["prompt"])
        doc_toks = self.ep.tokenize("main", tool_text)
        begin, _, cnt = align_subsequence(full_toks, doc_toks)
        if begin < 0 or cnt - self.mapper_tail < 32:
            return None

        # 1. Decider 8-layer extraction (Transport v2: fp16 half-size + persistent llama_context!)
        t_d0 = time.monotonic()
        dec_user_msg = (
            f"<document>\n{tool_text}\n</document>\nQuestion: {user_goal}"
            if self.decider_include_question
            else f"<document>\n{tool_text}\n</document>"
        )
        dec_prep = self.ep.swat("dec", dict(op="prepare_chat", chat=dict(
            messages=[dict(role="user", content=dec_user_msg)],
            temperature=0, chat_template_kwargs=dict(enable_thinking=False),
        )))
        dec_ptoks = self.ep.tokenize("dec", dec_prep["prompt"])
        if len(dec_ptoks) > 15800:
            return None
        db, _, dc = align_subsequence(dec_ptoks, full_toks[begin:begin + cnt])
        if db < 0 or dc != cnt:
            return None

        ident_d = uuid.uuid4().hex
        fdec = self.ep.swat_dir / ident_d
        fdec.mkdir(parents=True, exist_ok=True)
        try:
            if self.use_transport_v2:
                o_d = self.ep.swat("dec", dict(
                    id=ident_d, op="features", prompt=dec_prep["prompt"],
                    hidden_layers=ALL_DEC_LAYERS, dtype="f16", reuse_ctx=True,
                ))
                x_np = np.concatenate([
                    np.fromfile(fdec / f"H-{L}.f16", np.float16).reshape(-1, 2560)[db:db + cnt].astype(np.float32)
                    for L in LAYERS_X
                ], axis=1)
                x2_np = np.concatenate([
                    np.fromfile(fdec / f"H-{L}.f16", np.float16).reshape(-1, 2560)[db:db + cnt].astype(np.float32)
                    for L in LAYERS_X2
                ], axis=1)
            else:
                o_d = self.ep.swat("dec", dict(
                    id=ident_d, op="features", prompt=dec_prep["prompt"],
                    hidden_layers=ALL_DEC_LAYERS, reuse_ctx=False,
                ))
                x_np = np.concatenate([np.fromfile(fdec / f"H-{L}.f32", np.float32).reshape(-1, 2560)[db:db + cnt] for L in LAYERS_X], axis=1)
                x2_np = np.concatenate([np.fromfile(fdec / f"H-{L}.f32", np.float32).reshape(-1, 2560)[db:db + cnt] for L in LAYERS_X2], axis=1)
        finally:
            shutil.rmtree(fdec, ignore_errors=True)
        s_dec8 = time.monotonic() - t_d0

        # 2. Mapper trunk + KHead/VHead forward (0 GB kNN)
        t_mp0 = time.monotonic()
        toks_np = np.asarray(full_toks[begin:begin + cnt], dtype=np.int64)
        with torch.no_grad():
            xt4 = (torch.from_numpy(x_np).to(self.dev) - self.bundle["x_mean_4"]) / self.bundle["x_std_4"]
            tt = torch.from_numpy(toks_np).to(self.dev)
            pos = torch.arange(cnt, device=self.dev)
            h = self.m_base.features(xt4[None], tt[None], pos[None])
            xr = ((torch.from_numpy(np.concatenate([x_np, x2_np], axis=-1)).to(self.dev) - self.bundle["x_mean_8"]) / self.bundle["x_std_8"]).unsqueeze(0)
            me = torch.from_numpy(np.array(self.main_emb[toks_np], dtype=np.float32)).unsqueeze(0).to(self.dev) * 16.0
            kv24_t, idx12_t = predict_kv_with_heads(
                self.m_base, self.khead, self.vhead, self.consts, h, xr, me, idxhead=self.idxhead
            )
            kv24_np = kv24_t.cpu().numpy()
            idx12_np = idx12_t.cpu().numpy()
            self._sync()
        s_map = time.monotonic() - t_mp0

        # 3. Main KV insert + tail replay + decode (Transport v2: 2 packed fp16 files instead of 108 files + persistent ctx!)
        t_m0 = time.monotonic()
        tensors = prepare_insert_tensors(kv24_np, idx12_np, begin)
        ident_m = uuid.uuid4().hex
        folder = self.ep.swat_dir / ident_m
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if self.use_transport_v2:
                (folder / "raw_packed.f16").write_bytes(pack_insert_buffer(tensors, dtype="f16"))
                (folder / "raw_recr.f16").write_bytes(self._packed_recr_f16)
                ins_spec: dict[str, Any] = dict(
                    begin=begin, count=cnt - self.mapper_tail, row0=begin, file_rows=cnt, patch="raw",
                    packed_file="raw_packed.f16", packed_dtype="f16",
                    recurrent=True, recurrent_packed_file="raw_recr.f16", recurrent_dtype="f16", verify_recurrent=False,
                )
                if self._recurrent_gamma_b64 is not None:
                    ins_spec["recurrent_gamma_b64"] = self._recurrent_gamma_b64
            else:
                self._write_insert_files(folder, tensors, include_recurrent=True)
                ins_spec = dict(begin=begin, count=cnt - self.mapper_tail, row0=begin, file_rows=cnt, patch="raw", recurrent=True)
                if self._recurrent_gamma_b64 is not None:
                    ins_spec["recurrent_gamma_b64"] = self._recurrent_gamma_b64
            req: dict[str, Any] = dict(
                id=ident_m, op="generate", prompt=prep["prompt"], patch="none",
                tail=min(len(full_toks) - 1, self.mapper_tail), replay=1, n_predict=max_tokens, sampling=prep,
                prefix_cache=(prefix_at > 0), prefix_at=prefix_at, reuse_ctx=self.use_transport_v2,
                speculative=self.use_speculative,
                insert=ins_spec,
            )
            if prefix_at > 0 or self.use_transport_v2:
                req["n_ctx"] = self.n_ctx_pinned
            o = self.ep.swat("main", req)
            raw = (o.get("content") or "").strip()
            pc = o.get("prefix_cache") or {}
            if pc.get("rolling_tokens"):
                self._swat_rolling_tokens = int(pc["rolling_tokens"])
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        s_main = time.monotonic() - t_m0

        calls, clean = parse_qwen_tool_calls(raw)
        return dict(
            path="precog_mapper",
            calls=calls,
            content=clean,
            raw=raw,
            mapped_tokens=cnt - self.mapper_tail,
            doc_tokens=cnt,
            seconds_total=time.monotonic() - t0,
            seconds_dec_8l=s_dec8,
            seconds_map=s_map,
            seconds_main=s_main,
            insert_timing=o.get("insert_timing"),
            prefix_cache=o.get("prefix_cache"),
            ctx_cache_main=o.get("ctx_cache"),
            ctx_cache_dec=o_d.get("ctx_cache"),
            speculative=o.get("speculative"),
        )

    def run_projector(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chosen: str,
        conf: float,
        margin: float,
        max_tokens: int = 512,
        prefix_at: int = 0,
        dec_vec: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Inject 16 token-aligned QSA KV+Indexer virtual slots (zero text directive, zero GDN touch, zero disk I/O in v2)."""
        t0 = time.monotonic()
        is_tool = 0 if chosen == "no_tool" else 1
        chat: dict[str, Any] = dict(messages=messages, temperature=0, chat_template_kwargs=dict(enable_thinking=False))
        if tools:
            chat["tools"] = tools
        prep = self.ep.swat("main", dict(op="prepare_chat", chat=chat))
        prompt_orig = prep["prompt"]
        marker = "<|im_start|>assistant\n"
        pos_m = prompt_orig.rfind(marker)
        r_pre, hdr_str = prompt_orig[:pos_m], prompt_orig[pos_m:]
        pre_ids = self.ep.tokenize("main", r_pre)
        L_pre = len(pre_ids)

        if dec_vec is not None:
            s_dec_vec = 0.0
            ctx_dec: dict[str, Any] = {"single_pass": True}
        else:
            dec_vec, s_dec_vec, ctx_dec = self._decider_h31(messages)

        t_p0 = time.monotonic()
        slot_key = (is_tool, chosen if is_tool else "", self.no_tool_mode)
        cached_slot = self._slot_tok_cache.get(slot_key)
        if cached_slot is not None:
            s_ids, s_valid = cached_slot
        else:
            if is_tool:
                text_slot = f"<tool_call>\n<function={chosen}>\n"
                s_ids = self.ep.tokenize("main", text_slot)[:self.k_slots]
                n_val = len(s_ids)
                if n_val < self.k_slots:
                    s_ids = s_ids + [198] * (self.k_slots - n_val)
                s_valid = [1.0 if i < n_val else 0.0 for i in range(self.k_slots)]
            elif self.no_tool_mode == "nonlexical":
                n_val = min(4, self.k_slots)
                s_ids = [198] * self.k_slots
                s_valid = [1.0 if i < n_val else 0.0 for i in range(self.k_slots)]
            else:
                text_slot = "ANSWER_DIRECTLY_WITHOUT_TOOLS\n"
                s_ids = self.ep.tokenize("main", text_slot)[:self.k_slots]
                n_val = len(s_ids)
                if n_val < self.k_slots:
                    s_ids = s_ids + [198] * (self.k_slots - n_val)
                s_valid = [1.0 if i < n_val else 0.0 for i in range(self.k_slots)]
            if len(self._slot_tok_cache) > 256:
                self._slot_tok_cache.clear()
            self._slot_tok_cache[slot_key] = (s_ids, s_valid)
        s_emb = np.array(self.main_emb[s_ids], dtype=np.float32) * 16.0
        scl = [float(is_tool), conf, margin, 0.0 if is_tool else 0.95]

        with torch.no_grad():
            k_pre, v_pre, idx_pre = self.proj(
                torch.from_numpy(dec_vec).unsqueeze(0).to(self.dev),
                torch.from_numpy(s_emb).unsqueeze(0).to(self.dev),
                torch.tensor([s_valid], dtype=torch.float32, device=self.dev),
                torch.tensor([scl], dtype=torch.float32, device=self.dev),
                self.consts,
            )
            self._sync()
        s_proj = time.monotonic() - t_p0

        kp = k_pre[0].reshape(self.k_slots, self.n_qsa, 512).cpu().numpy()
        vp = v_pre[0].reshape(self.k_slots, self.n_qsa, 512).cpu().numpy()
        kv24 = np.zeros((2 * self.n_qsa, self.k_slots, 512), dtype=np.float32)
        kv24[0::2] = kp.transpose(1, 0, 2)
        kv24[1::2] = vp.transpose(1, 0, 2)
        idx12 = np.zeros((self.n_qsa, self.k_slots, 256), dtype=np.float32)
        idx12[:, :, :128] = idx_pre[0].cpu().numpy().transpose(1, 0, 2)
        idx12[:, :, 128:] = self.bundle["idx_tail_mean"][:, None, :]

        prompt_inj = r_pre + self.placeholder + hdr_str
        hdr_len = self._hdr_tok_len_cache.get(hdr_str)
        if hdr_len is None:
            hdr_len = len(self.ep.tokenize("main", hdr_str))
            self._hdr_tok_len_cache[hdr_str] = hdr_len
        full_len = L_pre + self.k_slots + hdr_len

        t_m0 = time.monotonic()
        tensors = prepare_insert_tensors(kv24, idx12, L_pre, qsa_layers=self.qsa_layers)
        ident = uuid.uuid4().hex
        if self.use_transport_v2:
            kv_b64 = base64.b64encode(pack_insert_buffer(tensors, dtype="f16", qsa_layers=self.qsa_layers)).decode("ascii")
            req: dict[str, Any] = dict(
                id=ident, op="generate", prompt=prompt_inj, patch="none",
                tail=min(full_len - 1, 32), replay=1, n_predict=max_tokens, sampling=prep,
                prefix_cache=(prefix_at > 0), prefix_at=prefix_at, reuse_ctx=True, n_ctx=self.n_ctx_pinned,
                speculative=self.use_speculative,
                insert=dict(
                    begin=L_pre, count=self.k_slots, row0=L_pre, file_rows=self.k_slots,
                    patch="raw", inline_b64=kv_b64, packed_dtype="f16",
                ),
            )
            o = self.ep.swat("main", req)
            raw = (o.get("content") or "").strip()
            pc = o.get("prefix_cache") or {}
            if pc.get("rolling_tokens"):
                self._swat_rolling_tokens = int(pc["rolling_tokens"])
        else:
            folder = self.ep.swat_dir / ident
            folder.mkdir(parents=True, exist_ok=True)
            try:
                self._write_insert_files(folder, tensors, include_recurrent=False)
                req = dict(
                    id=ident, op="generate", prompt=prompt_inj, patch="none",
                    tail=min(full_len - 1, 32), replay=1, n_predict=max_tokens, sampling=prep,
                    prefix_cache=(prefix_at > 0), prefix_at=prefix_at, reuse_ctx=False,
                    insert=dict(begin=L_pre, count=self.k_slots, row0=L_pre, file_rows=self.k_slots, patch="raw"),
                )
                if prefix_at > 0:
                    req["n_ctx"] = self.n_ctx_pinned
                o = self.ep.swat("main", req)
                raw = (o.get("content") or "").strip()
            finally:
                shutil.rmtree(folder, ignore_errors=True)
        s_main = time.monotonic() - t_m0

        calls, clean = parse_qwen_tool_calls(raw)
        return dict(
            path="precog_projector",
            calls=calls,
            content=clean,
            raw=raw,
            seconds_total=time.monotonic() - t0,
            seconds_dec_vec=s_dec_vec,
            seconds_proj=s_proj,
            seconds_main=s_main,
            insert_timing=o.get("insert_timing"),
            prefix_cache=o.get("prefix_cache"),
            ctx_cache_main=o.get("ctx_cache"),
            ctx_cache_dec=ctx_dec,
            speculative=o.get("speculative"),
        )

    def decide_reasoning_only(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Fast 1-question Spark Decider call (no tool schemas) for warm multi-turn parallel overlap."""
        state = _decider_context(messages)
        ans, s_dec = self.ep.decide(
            state,
            {"reasoning": dict(type="choice", instructions=REASONING_INSTR, criteria=REASONING_CRITERIA)},
        )
        return dict(
            tool="auto", confidence=1.0, margin=1.0, confident=True,
            reasoning=ans["reasoning"]["choice"], seconds=s_dec, h31=None,
        )

    def complete_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        prefix_at: int = 0,
    ) -> dict[str, Any]:
        """Full PreCogKV v2/v3 turn: Fast-Path Bypass OR 2-GPU Parallel Pipeline (Turn 1+) OR Mapper / Projector / Reasoning-Aware Main."""
        last_is_tool = bool(messages) and messages[-1].get("role") == "tool"
        last_tool_txt = str(messages[-1].get("content", "")) if last_is_tool else ""
        last_tool_len = len(last_tool_txt)

        # 0. Trivial short non-tool Fast-Path Bypass (v2 & v3):
        #    Avoid Decider + /swat overhead on tiny direct chats with no tool catalog and no tool output.
        if not tools and not last_is_tool and self.fast_bypass_chars > 0:
            total_chars = sum(len(str(m.get("content", ""))) for m in messages)
            if total_chars < self.fast_bypass_chars:
                out, s_main = self.ep.chat_completions(
                    messages=messages, tools=None, enable_thinking=True,
                    reasoning_budget=-1, max_tokens=max_tokens,
                )
                u_pt = int((out.get("usage") or {}).get("prompt_tokens") or 0)
                if u_pt > 0:
                    self._native_cached_tokens = u_pt
                msg = out["choices"][0]["message"]
                return dict(
                    path="precog_fast_bypass",
                    calls=msg.get("tool_calls") or [],
                    content=(msg.get("content") or "").strip(),
                    reasoning_content=msg.get("reasoning_content") or "",
                    usage=out.get("usage"),
                    decider={"tool": "bypass", "confidence": 1.0, "reasoning": "auto", "seconds": 0.0},
                    seconds_main=s_main,
                )

        # Fast zero-HTTP structured-document check separating Mapper turns from Parallel-Prefill turns (v2 & v3)
        is_mapper_candidate = (
            last_is_tool
            and last_tool_len >= 600
            and is_structured_payload(last_tool_txt, max(200, last_tool_len // 3))[0]
        )

        # A. Warm multi-turn 2-GPU Parallel Pipeline (len >= 5, non-mapper):
        #    Run lightweight 1-question Spark Decider || Main slots[0] warm_prefill simultaneously!
        if len(messages) >= 5 and not is_mapper_candidate and last_tool_len < 5500:
            recent_asst_tools = [
                tuple(tc.get("function", {}).get("name", "") for tc in (m.get("tool_calls") or []))
                for m in messages[-5:]
                if m.get("role") == "assistant" and m.get("tool_calls")
            ]
            repeated_tool_loop = len(recent_asst_tools) >= 2 and recent_asst_tools[-1] == recent_asst_tools[-2]

            fut_dec = self._par_pool.submit(self.decide_reasoning_only, messages)
            fut_warm = self._par_pool.submit(self.ep.warm_prefill, messages, tools)
            d = fut_dec.result()
            warm_out, s_warm = fut_warm.result()
            w_pt = int((warm_out.get("usage") or {}).get("prompt_tokens") or 0)
            if w_pt > 0:
                self._native_cached_tokens = w_pt

            low_b = 96 if self.is_v3 else 192
            med_b = 256 if self.is_v3 else 384
            high_b = 512 if self.is_v3 else 768
            r_lvl = d["reasoning"]
            if repeated_tool_loop and r_lvl == "none":
                budget = low_b
            elif r_lvl == "none":
                budget = 0
            elif r_lvl == "low":
                budget = low_b
            elif r_lvl == "medium":
                budget = med_b
            else:
                budget = high_b

            out, s_gen = self.ep.chat_completions(
                messages=messages, tools=tools, enable_thinking=(budget > 0),
                reasoning_budget=budget, max_tokens=max_tokens,
            )
            u_pt = int((out.get("usage") or {}).get("prompt_tokens") or 0)
            if u_pt > 0:
                self._native_cached_tokens = u_pt
            msg = out["choices"][0]["message"]
            d_clean = {k: v for k, v in d.items() if k != "h31"}
            d_clean["parallel_warm_s"] = round(s_warm, 3)
            d_clean["parallel_saved_s"] = round(min(d["seconds"], s_warm), 3)
            return dict(
                path="precog_decider_fast" if budget == 0 else "reasoning_aware_main",
                calls=msg.get("tool_calls") or [],
                content=(msg.get("content") or "").strip(),
                reasoning_content=msg.get("reasoning_content") or "",
                usage=out.get("usage"),
                decider=d_clean,
                seconds_main=s_warm + s_gen,
            )

        # B. Turn 1..4 Parallel 2-GPU Prefill Overlap (v2 & v3, non-mapper):
        #    Overlap full Decider (action + reasoning + H31) with Main's native warm_prefill from Turn 1!
        s_warm_t1 = 0.0
        warm_t1_ok = False
        if self.parallel_turn1 and not is_mapper_candidate:
            fut_dec = self._par_pool.submit(self.decide, messages, tools)
            fut_warm = self._par_pool.submit(self.ep.warm_prefill, messages, tools)
            d = fut_dec.result()
            try:
                warm_out, s_warm_t1 = fut_warm.result()
                w_pt = int((warm_out.get("usage") or {}).get("prompt_tokens") or 0)
                if w_pt > 0:
                    self._native_cached_tokens = w_pt
                warm_t1_ok = True
            except Exception:
                warm_t1_ok = False
        else:
            d = self.decide(messages, tools)

        chosen = d["tool"]
        user_goal = next((str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"), "")

        # 1. If latest message is a large structured tool payload AND Decider is ready to answer (`chosen == "no_tool"`):
        #    -> Structured KV Mapper! (When `chosen != "no_tool"`, e.g. multi-city tool chains C08/C11,
        #       keep the turn on the tool-calling path so the next tool call is never swallowed.)
        can_map = (
            chosen == "no_tool"
            and d["confident"]
            and (not self.respect_reasoning or d["reasoning"] not in ("medium", "high"))
            and bool(messages)
            and messages[-1].get("role") == "tool"
        )
        if can_map:
            t_txt = str(messages[-1].get("content", ""))
            t_cnt = len(self.ep.tokenize("main", t_txt))
            # Only pay /swat re-prefill if /swat's rolling cache is already warm OR the fresh tool payload is large enough
            # (>= 1500 tokens) to beat incremental prefill on Main's warm native KV slot.
            swat_gap = max(0, self._native_cached_tokens - self._swat_rolling_tokens)
            worth_mapping = (swat_gap <= 1500) or (t_cnt >= 1500)
            is_struct, gate_reason = is_structured_payload(t_txt, t_cnt)
            if is_struct and worth_mapping:
                m_res = self.run_mapper(messages, tools, t_txt, user_goal, max_tokens=max_tokens, prefix_at=prefix_at)
                if m_res is not None:
                    m_res["decider"] = {k: v for k, v in d.items() if k != "h31"}
                    m_res["format_gate"] = {"structured": True, "reason": gate_reason, "tokens": t_cnt}
                    return m_res

        # 2. Reasoning-aware policy ("knowing when to doubt") + P2 URL-presence guard:
        #    When Decider is uncertain OR explicitly flags high reasoning (or medium on non-confident/no_tool turns),
        #    OR when the user explicitly provided a URL while a fetch tool exists and Decider suggested no_tool ->
        #    Decider steps back and Main pauses to study with calibrated thinking!
        #    For PreCogKV v3, when Decider is confident (>=0.80) in a specific tool call (chosen != no_tool)
        #    and reasoning != "high", Projector v3 steers directly at think=0!
        url_guarded = _needs_url_fetch_guard(messages, tools, chosen)
        # Decider has two orthogonal heads: `action` (which tool) and `reasoning` (how much thinking).
        # If Decider explicitly says `reasoning == "none"`, NEVER force unlimited thinking (`budget=-1`) just
        # because action probability is split across similar browser tools — let Main pick the tool directly
        # on its warm native KV cache at think=0 (`precog_decider_fast`)!
        # Detect repeated same-tool calls in the last 2 assistant turns (prevents think=0 retry loops)
        recent_asst_tools = [
            tuple(tc.get("function", {}).get("name", "") for tc in (m.get("tool_calls") or []))
            for m in messages[-5:]
            if m.get("role") == "assistant" and m.get("tool_calls")
        ]
        repeated_tool_loop = len(recent_asst_tools) >= 2 and recent_asst_tools[-1] == recent_asst_tools[-2]

        if (
            not url_guarded
            and self.respect_reasoning
            and not d["confident"]
            and d["reasoning"] == "none"
            and d["confidence"] >= 0.45
            and not repeated_tool_loop
        ):
            out, s_main = self.ep.chat_completions(
                messages=messages, tools=tools, enable_thinking=False,
                reasoning_budget=0, max_tokens=max_tokens,
            )
            u_pt = int((out.get("usage") or {}).get("prompt_tokens") or 0)
            if u_pt > 0:
                self._native_cached_tokens = u_pt
            msg = out["choices"][0]["message"]
            d_clean = {k: v for k, v in d.items() if k != "h31"}
            if warm_t1_ok:
                d_clean["parallel_warm_s"] = round(s_warm_t1, 3)
                d_clean["parallel_saved_s"] = round(min(d["seconds"], s_warm_t1), 3)
            return dict(
                path="precog_decider_fast",
                calls=msg.get("tool_calls") or [],
                content=(msg.get("content") or "").strip(),
                reasoning_content="",
                usage=out.get("usage"),
                decider=d_clean,
                seconds_main=s_warm_t1 + s_main,
            )

        need_think = (
            not d["confident"]
            or repeated_tool_loop
            or d["reasoning"] == "high"
            or (d["reasoning"] == "medium" and (chosen == "no_tool" or d["confidence"] < 0.80))
            or (d["reasoning"] == "low" and chosen == "no_tool")
        )
        if url_guarded or (self.respect_reasoning and need_think):
            budget = 128 if url_guarded else (160 if d["reasoning"] == "none" else REASONING_BUDGETS.get(d["reasoning"], 256))
            out, s_main = self.ep.chat_completions(
                messages=messages, tools=tools, enable_thinking=True,
                reasoning_budget=budget, max_tokens=max_tokens,
            )
            u_pt = int((out.get("usage") or {}).get("prompt_tokens") or 0)
            if u_pt > 0:
                self._native_cached_tokens = u_pt
            msg = out["choices"][0]["message"]
            d_clean = {k: v for k, v in d.items() if k != "h31"}
            if warm_t1_ok:
                d_clean["parallel_warm_s"] = round(s_warm_t1, 3)
                d_clean["parallel_saved_s"] = round(min(d["seconds"], s_warm_t1), 3)
            return dict(
                path="reasoning_aware_main",
                url_guard_triggered=url_guarded,
                calls=msg.get("tool_calls") or [],
                content=(msg.get("content") or "").strip(),
                reasoning_content=msg.get("reasoning_content") or "",
                usage=out.get("usage"),
                decider=d_clean,
                seconds_main=s_warm_t1 + s_main,
            )

        # 3. Confident fast path (v2 & v3):
        #    When Turn-1+ parallel warm_prefill already warmed Main's native KV slot (with 0-think confidence
        #    and /swat is not warmer than native slots[0]), decode directly at reasoning_budget_tokens=0
        #    (98-100% KV-cache hit, 0 thinking tokens, zero /internal/swat re-prefill or base64 transfer!).
        native_already_warm = (
            (warm_t1_ok and self._native_cached_tokens >= self._swat_rolling_tokens)
            or (self._native_cached_tokens > self._swat_rolling_tokens + 1024 and len(messages) >= 3)
        )
        if native_already_warm:
            out, s_main = self.ep.chat_completions(
                messages=messages, tools=tools, enable_thinking=False,
                reasoning_budget=0, max_tokens=max_tokens,
            )
            u_pt = int((out.get("usage") or {}).get("prompt_tokens") or 0)
            if u_pt > 0:
                self._native_cached_tokens = u_pt
            msg = out["choices"][0]["message"]
            d_clean = {k: v for k, v in d.items() if k != "h31"}
            if warm_t1_ok:
                d_clean["parallel_warm_s"] = round(s_warm_t1, 3)
                d_clean["parallel_saved_s"] = round(min(d["seconds"], s_warm_t1), 3)
            return dict(
                path="precog_decider_fast",
                calls=msg.get("tool_calls") or [],
                content=(msg.get("content") or "").strip(),
                reasoning_content="",
                usage=out.get("usage"),
                decider=d_clean,
                seconds_main=s_warm_t1 + s_main,
            )

        #    Otherwise -> Steering Projector (16 virtual QSA KV slots, zero text, zero disk I/O, think=0!)
        proj_max_tokens = min(max_tokens, 640) if chosen != "no_tool" else max_tokens
        p_res = self.run_projector(
            messages, tools, chosen, d["confidence"], d["margin"],
            max_tokens=proj_max_tokens, prefix_at=prefix_at, dec_vec=d.get("h31"),
        )
        if chosen != "no_tool" and not p_res.get("calls"):
            out, s_main = self.ep.chat_completions(
                messages=messages, tools=tools, enable_thinking=True,
                reasoning_budget=128, max_tokens=max_tokens,
            )
            u_pt = int((out.get("usage") or {}).get("prompt_tokens") or 0)
            if u_pt > 0:
                self._native_cached_tokens = u_pt
            msg = out["choices"][0]["message"]
            return dict(
                path="reasoning_aware_main",
                projector_fallback=True,
                calls=msg.get("tool_calls") or [],
                content=(msg.get("content") or "").strip(),
                reasoning_content=msg.get("reasoning_content") or "",
                decider={k: v for k, v in d.items() if k != "h31"},
                seconds_main=s_main,
            )
        p_res["decider"] = {k: v for k, v in d.items() if k != "h31"}
        return p_res
