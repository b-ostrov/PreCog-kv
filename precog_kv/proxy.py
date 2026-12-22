"""Drop-in OpenAI-compatible HTTP proxy & native :8090 UI bridge for PreCogKV (/v1/chat/completions).

Supports:
  - Both non-streaming JSON and OpenAI SSE streaming (`stream: true`) for llama-server WebUI / OpenWebUI / Cursor
  - Transparent multimodal passthrough (`image_url` -> Main with `X-SWAT-Bypass: 1`)
  - Dynamic `prefix_at` caching per tool-catalog hash (hits ~15 ms 2-slot pinned+rolling KV cache!)
  - `X-SWAT-Applied` response header and per-turn telemetry logging
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .runtime import PreCogKVRuntime


def _has_multimodal(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_audio", "audio"):
                    return True
    return False


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten text-only list content blocks to plain strings while preserving tool_calls/tool_call_id."""
    out: list[dict[str, Any]] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            parts = [p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"]
            m = dict(m, content="\n".join(parts))
        out.append(m)
    return out


def _normalize_tool_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm = []
    for i, c in enumerate(calls):
        fn = c.get("function") or {}
        args = fn.get("arguments", "{}")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        norm.append({
            "index": i,
            "id": c.get("id") or f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": fn.get("name", ""), "arguments": args},
        })
    return norm


def _finish_reason(res: dict[str, Any]) -> str:
    reason = res.get("finish_reason") or "stop"
    if res.get("calls") and reason == "stop":
        return "tool_calls"
    return reason


def _build_sse_payload(
    cmpl_id: str,
    created: int,
    model: str,
    res: dict[str, Any],
    elapsed_s: float,
) -> bytes:
    """Format a PreCogKV turn result as standard OpenAI SSE chunks (compatible with llama.cpp WebUI)."""
    chunks: list[str] = []

    def emit(delta: dict[str, Any], finish_reason: str | None = None, extra: dict[str, Any] | None = None) -> None:
        obj: dict[str, Any] = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }],
        }
        if extra:
            obj.update(extra)
        chunks.append(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n")

    # 1. Role announcement
    emit({"role": "assistant"})

    # 2. Optional reasoning_content (when reasoning_aware_main paused to think)
    rc = res.get("reasoning_content") or ""
    if rc:
        emit({"reasoning_content": rc})

    # 3. Text content
    content = res.get("content") or ""
    if content:
        emit({"content": content})

    # 4. Tool calls
    calls = _normalize_tool_calls(res.get("calls") or [])
    if calls:
        emit({"tool_calls": calls})

    # 5. Final chunk with finish_reason + PreCogKV timings/metadata
    spec = res.get("speculative") or {}
    tps = float(spec.get("tok_per_sec") or 0.0)
    timings = {
        **(res.get("timings") or {}),
        "precog_kv_path": res.get("path"),
        "precog_kv_mapped_tokens": int(res.get("mapped_tokens", 0)),
        "precog_kv_elapsed_s": round(elapsed_s, 3),
    }
    if tps > 0:
        timings["predicted_per_second"] = round(tps, 2)
    emit(
        {},
        finish_reason=_finish_reason(res),
        extra={
            "timings": timings,
            **({"usage": res["usage"]} if res.get("usage") else {}),
            "precog_kv": {
                "path": res.get("path"),
                "decider": res.get("decider"),
                "format_gate": res.get("format_gate"),
                "mapped_tokens": int(res.get("mapped_tokens", 0)),
                "speculative": spec or None,
                "elapsed_seconds": round(elapsed_s, 3),
            },
        },
    )
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode("utf-8")


def make_handler(runtime: PreCogKVRuntime, model_name: str):
    prefix_cache_lock = threading.Lock()
    prefix_at_by_sig: dict[str, int] = {}

    def _resolve_prefix_at(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> int:
        if not tools:
            return 0
        sys_msgs = [m for m in messages if m.get("role") == "system"]
        sig_raw = json.dumps({"sys": sys_msgs, "tools": tools}, sort_keys=True, ensure_ascii=False)
        sig = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:16]
        with prefix_cache_lock:
            if sig in prefix_at_by_sig:
                return prefix_at_by_sig[sig]
        try:
            probe_msgs = sys_msgs + [{"role": "user", "content": "hi"}]
            prep = runtime.ep.swat("main", dict(
                op="prepare_chat",
                chat=dict(messages=probe_msgs, tools=tools, temperature=0, chat_template_kwargs=dict(enable_thinking=True)),
            ))
            prompt = prep["prompt"]
            u_pos = prompt.rfind("<|im_start|>user\n")
            p_at = len(runtime.ep.tokenize("main", prompt[:u_pos])) if u_pos > 0 else 0
        except Exception:
            p_at = 0
        with prefix_cache_lock:
            if len(prefix_at_by_sig) > 32:
                prefix_at_by_sig.clear()
            prefix_at_by_sig[sig] = p_at
        return p_at

    class PreCogProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_bytes(
            self,
            code: int,
            content_type: str,
            body: bytes,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, "application/json; charset=utf-8", body, extra_headers=extra_headers)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "endpoints": runtime.ep.health()})
                return
            if self.path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_name, "object": "model", "owned_by": "precog-kv"}],
                })
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            req = json.loads(raw_body.decode("utf-8"))
            messages = req.get("messages", [])
            tools = req.get("tools")
            requested_limit = req.get("max_tokens")
            if requested_limit is None:
                requested_limit = req.get("max_completion_tokens")
            max_tokens = -1 if requested_limit is None else int(requested_limit)
            want_stream = bool(req.get("stream", False))

            # Smart passthrough directly to Main (X-SWAT-Bypass: 1):
            #  - multimodal / image / audio turns
            #  - structured output / JSON schema / custom grammar requests
            #  - plain non-tool chats with no tool response to KV-map (preserves native LCP cache & zero overhead)
            passthrough_reason = None
            if max_tokens == 0:
                passthrough_reason = "passthrough_prefill"
            elif _has_multimodal(messages):
                passthrough_reason = "passthrough_multimodal"
            elif req.get("response_format") or req.get("json_schema") or req.get("grammar"):
                passthrough_reason = "passthrough_structured_out"
            elif not tools and not (messages and messages[-1].get("role") == "tool"):
                passthrough_reason = "passthrough_no_tools"

            if passthrough_reason:
                try:
                    t_pt = time.monotonic()
                    st, ct, body = runtime.ep.passthrough_raw_chat(raw_body)
                    self._send_bytes(st, ct, body, extra_headers={"X-SWAT-Applied": passthrough_reason})
                    print(f"[precog-kv] {passthrough_reason} stream={want_stream} elapsed={time.monotonic()-t_pt:.2f}s", flush=True)
                except Exception as exc:
                    self._send_json(502, {"error": {"message": str(exc), "type": "precog_passthrough_error"}})
                return

            norm_msgs = _normalize_messages(messages)
            prefix_at = _resolve_prefix_at(norm_msgs, tools)

            t0 = time.monotonic()
            try:
                res = runtime.complete_turn(norm_msgs, tools=tools, max_tokens=max_tokens, prefix_at=prefix_at)
            except Exception as exc:
                print(f"[precog-kv] ERROR ({exc}) -> failing open to native Main", flush=True)
                try:
                    st, ct, body = runtime.ep.passthrough_raw_chat(raw_body)
                    self._send_bytes(st, ct, body, extra_headers={"X-SWAT-Applied": "fail_open_native"})
                except Exception as exc2:
                    self._send_json(500, {"error": {"message": f"{exc} | fallback: {exc2}", "type": "precog_kv_error"}})
                return

            elapsed = time.monotonic() - t0
            path_tag = str(res.get("path") or "precog_kv")
            dec = res.get("decider") or {}
            spec = res.get("speculative") or {}
            tps_s = f" tps={spec.get('tok_per_sec', 0):.1f}" if spec.get("enabled") else ""
            map_s = f" mapped={res.get('mapped_tokens', 0)}" if res.get("mapped_tokens") else ""
            print(
                f"[precog-kv] path={path_tag} dec_tool={dec.get('tool')}({dec.get('confidence', 0):.2f}) "
                f"reason={dec.get('reasoning')} prefix_at={prefix_at} stream={want_stream} "
                f"elapsed={elapsed:.2f}s{tps_s}{map_s}",
                flush=True,
            )

            cmpl_id = f"chatcmpl-precog-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            resp_model = req.get("model", model_name)

            if want_stream:
                sse_body = _build_sse_payload(cmpl_id, created, resp_model, res, elapsed)
                self._send_bytes(
                    200,
                    "text/event-stream; charset=utf-8",
                    sse_body,
                    extra_headers={"X-SWAT-Applied": path_tag, "Cache-Control": "no-cache"},
                )
                return

            msg: dict[str, Any] = {"role": "assistant", "content": res.get("content") or ""}
            if res.get("calls"):
                msg["tool_calls"] = [
                    {k: v for k, v in c.items() if k != "index"}
                    for c in _normalize_tool_calls(res["calls"])
                ]
            if res.get("reasoning_content"):
                msg["reasoning_content"] = res["reasoning_content"]

            resp_obj: dict[str, Any] = {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": resp_model,
                "choices": [{
                    "index": 0,
                    "message": msg,
                    "finish_reason": _finish_reason(res),
                }],
                "precog_kv": {
                    "path": path_tag,
                    "decider": dec,
                    "format_gate": res.get("format_gate"),
                    "mapped_tokens": int(res.get("mapped_tokens", 0)),
                    "speculative": spec or None,
                    "elapsed_seconds": round(elapsed, 3),
                },
            }
            if res.get("usage"):
                resp_obj["usage"] = res["usage"]
            if res.get("timings"):
                resp_obj["timings"] = res["timings"]
            self._send_json(200, resp_obj, extra_headers={"X-SWAT-Applied": path_tag})

        def log_message(self, fmt: str, *args) -> None:
            pass

    return PreCogProxyHandler


def serve_proxy(runtime: PreCogKVRuntime, host: str = "127.0.0.1", port: int = 8095, model_name: str = "precog-kv-1.1") -> None:
    server = ThreadingHTTPServer((host, port), make_handler(runtime, model_name))
    print(f"PreCogKV v1.1 OpenAI-compatible proxy/UI bridge listening on http://{host}:{port}/v1/chat/completions", flush=True)
    print(f"  Main endpoint    : {runtime.ep.main_url}", flush=True)
    print(f"  Decider endpoint : {runtime.ep.decider_url}", flush=True)
    print(f"  Compute device   : {runtime.dev}", flush=True)
    server.serve_forever()
