"""Unified llama.cpp transport client for BOTH single-node (2 local llama-servers) and multi-node cluster (:8090 RDMA)."""
from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


class LlamaEndpoint:
    """HTTP client for a llama-server instance with PreCogKV (/swat) + /v1/decisions + /v1/chat/completions."""

    def __init__(
        self,
        main_url: str,
        decider_url: str,
        swat_dir: str | Path | None = None,
        swat_token: str | None = None,
        main_model: str = "qwen3.8-flash-next",
        timeout: int = 300,
    ):
        self.main_url = main_url.rstrip("/")
        self.decider_url = decider_url.rstrip("/")
        self.main_model = main_model
        self.timeout = timeout
        self._cluster_cfg: tuple[str, str, str] | None = None
        self._tls = threading.local()
        self.swat_dir = Path(swat_dir) if swat_dir else Path(os.environ.get("LLAMA_SWAT_DIR", "/tmp/precog_kv_ipc"))
        self.swat_dir.mkdir(parents=True, exist_ok=True)
        self.swat_token = swat_token or self._load_or_create_token()

    def _get_conn(self, host: str, port: int, scheme: str) -> http.client.HTTPConnection:
        conns: dict[tuple[str, int, str], http.client.HTTPConnection] = getattr(self._tls, "conns", None)
        if conns is None:
            conns = {}
            self._tls.conns = conns
        key = (host, port, scheme)
        conn = conns.get(key)
        if conn is None:
            cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
            conn = cls(host, port, timeout=self.timeout)
            conns[key] = conn
        return conn

    def _drop_conn(self, host: str, port: int, scheme: str) -> None:
        conns = getattr(self._tls, "conns", None)
        if not conns:
            return
        conn = conns.pop((host, port, scheme), None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _http_post_raw(self, url: str, data: bytes, headers: dict[str, str]) -> tuple[int, str, bytes]:
        """Fast thread-local HTTP/1.1 keep-alive POST with automatic stale-socket reconnect."""
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme or "http"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        req_headers = {"Connection": "keep-alive"}
        req_headers.update(headers)
        for attempt in range(2):
            conn = self._get_conn(host, port, scheme)
            try:
                conn.request("POST", path, body=data, headers=req_headers)
                resp = conn.getresponse()
                body = resp.read()
                status = resp.status
                ctype = resp.getheader("Content-Type", "application/json")
                if resp.getheader("Connection", "").lower() == "close":
                    self._drop_conn(host, port, scheme)
                if status >= 400:
                    raise urllib.error.HTTPError(url, status, resp.reason, resp.headers, None)
                return status, ctype, body
            except (http.client.RemoteDisconnected, http.client.CannotSendRequest, http.client.ResponseNotReady,
                    http.client.BadStatusLine, BrokenPipeError, ConnectionResetError):
                self._drop_conn(host, port, scheme)
                if attempt == 1:
                    raise
            except Exception:
                self._drop_conn(host, port, scheme)
                raise
        raise RuntimeError(f"POST failed for {url}")

    def _load_or_create_token(self) -> str:
        auth_file = self.swat_dir / ".authorization.json"
        if auth_file.exists():
            try:
                cfg = json.loads(auth_file.read_text())
                if cfg.get("expires", 0) > time.time() and len(cfg.get("token", "")) >= 64:
                    return cfg["token"]
            except Exception:
                pass
        tok = os.urandom(32).hex()
        auth_file.write_text(json.dumps({"token": tok, "expires": int(time.time()) + 86400 * 365}, indent=2))
        return tok

    @classmethod
    def from_single_node(
        cls,
        main_url: str = "http://127.0.0.1:8081",
        decider_url: str = "http://127.0.0.1:8082",
        swat_dir: str | Path | None = None,
        main_model: str = "qwen3.8-flash-next",
    ) -> "LlamaEndpoint":
        """Connect directly to two standalone llama-server instances (no cluster daemon required)."""
        return cls(main_url=main_url, decider_url=decider_url, swat_dir=swat_dir, main_model=main_model)

    @classmethod
    def from_cluster(
        cls,
        cluster_url: str = "http://127.0.0.1:8090",
        main_model_id: str = "qwen3.8-flash-next-split-mtp",
        decider_model_id: str = "pplx-decider-flash-spark",
        swat_dir: str | Path | None = None,
    ) -> "LlamaEndpoint":
        """Auto-discover Main and Decider child ports from a llama-cluster router (:8090)."""
        base = cluster_url.rstrip("/")
        candidates = [m.strip() for m in main_model_id.split(",") if m.strip()]

        def _fetch_loaded() -> dict[str, str]:
            with urllib.request.urlopen(f"{base}/models", timeout=10) as r:
                data = json.loads(r.read().decode()).get("data", [])
            return {m["id"]: m.get("status", {}).get("value") for m in data}

        loaded = _fetch_loaded()
        active_main = next((c for c in candidates if loaded.get(c) == "loaded"), None)
        if active_main and loaded.get(decider_model_id) != "loaded":
            try:
                req = urllib.request.Request(
                    f"{base}/models/load",
                    data=json.dumps({"model": decider_model_id}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30) as _:
                    pass
            except Exception:
                pass
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline:
                loaded = _fetch_loaded()
                if loaded.get(decider_model_id) == "loaded":
                    break
                time.sleep(0.5)

        if not active_main or loaded.get(decider_model_id) != "loaded":
            raise RuntimeError(f"Cluster models not loaded (need {candidates} + {decider_model_id}): {loaded}")

        # Discover local listening ports of llama-server child processes by exact --alias match
        ps_out = subprocess.check_output(["ps", "-eo", "pid,command"]).decode(errors="ignore")
        main_port = dec_port = None
        dec_pat = re.compile(rf"--alias\s+{re.escape(decider_model_id)}(?:\s|$)")
        main_pat = re.compile(rf"--alias\s+{re.escape(active_main)}(?:\s|$)")
        for line in ps_out.splitlines():
            if "llama-server" not in line or "--port" not in line:
                continue
            pm = re.search(r"--port\s+(\d+)", line)
            if not pm:
                continue
            port = int(pm.group(1))
            if dec_pat.search(line):
                dec_port = port
            elif main_pat.search(line):
                main_port = port
        if not main_port or not dec_port:
            raise RuntimeError(
                f"Could not auto-discover child ports for {active_main}/{decider_model_id} (main={main_port}, dec={dec_port})"
            )
        ep = cls(
            main_url=f"http://127.0.0.1:{main_port}",
            decider_url=f"http://127.0.0.1:{dec_port}",
            swat_dir=swat_dir,
            main_model=active_main,
        )
        ep._cluster_cfg = (cluster_url, main_model_id, decider_model_id)
        return ep

    def refresh_cluster_ports(self) -> bool:
        """Re-discover active child llama-server ports after a cluster model reload."""
        if not self._cluster_cfg:
            return False
        cluster_url, main_id, dec_id = self._cluster_cfg
        fresh = self.from_cluster(
            cluster_url=cluster_url, main_model_id=main_id, decider_model_id=dec_id, swat_dir=self.swat_dir,
        )
        changed = (fresh.main_url != self.main_url) or (fresh.decider_url != self.decider_url)
        self.main_url = fresh.main_url
        self.decider_url = fresh.decider_url
        return changed

    def _post(self, url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        h = {"Content-Type": "application/json"}
        if headers:
            h.update(headers)
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        try:
            _, _, body = self._http_post_raw(url, data, h)
            return json.loads(body.decode("utf-8"))
        except Exception:
            if self._cluster_cfg:
                old_main, old_dec = self.main_url, self.decider_url
                if self.refresh_cluster_ports():
                    new_url = url.replace(old_main, self.main_url).replace(old_dec, self.decider_url)
                    _, _, body = self._http_post_raw(new_url, data, h)
                    return json.loads(body.decode("utf-8"))
            raise

    def swat(self, target: str, payload: dict[str, Any]) -> dict[str, Any]:
        base = self.main_url if target == "main" else self.decider_url
        return self._post(f"{base}/internal/swat", payload, headers={"X-SWAT-Token": self.swat_token})

    def tokenize(self, target: str, text: str) -> list[int]:
        base = self.main_url if target == "main" else self.decider_url
        return self._post(f"{base}/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]

    def decide(
        self,
        context: str,
        questions: dict[str, dict[str, Any]],
        return_h31: bool = False,
        h31_mode: str = "state_end",
    ) -> tuple[dict[str, Any], float] | tuple[dict[str, Any], float, str | None]:
        t0 = time.monotonic()
        payload: dict[str, Any] = {"state": context, "questions": questions}
        if return_h31:
            payload["return_h31"] = True
            payload["h31_mode"] = h31_mode
        out = self._post(f"{self.decider_url}/v1/decisions", payload)
        dt = time.monotonic() - t0
        if return_h31:
            return out["answers"], dt, out.get("h31_b64")
        return out["answers"], dt

    def chat_completions(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
        reasoning_budget: int = -1,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], float]:
        t0 = time.monotonic()
        # CRITICAL (llama.cpp server-decider-tools.h:359-366):
        # Qwen3.8/Qwen4 templates render `enable_thinking` on the VERY FIRST system line — toggling it per turn
        # invalidates 100% of slots[0]'s prefix KV cache! Always keep `enable_thinking: True` and control
        # thinking length via `reasoning_budget_tokens` (0 = zero thinking with 100% identical prompt prefix!).
        eff_budget = 0 if not enable_thinking else reasoning_budget
        body: dict[str, Any] = {
            "model": self.main_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        if tools:
            body["tools"] = tools
        if eff_budget >= 0:
            body["reasoning_budget_tokens"] = eff_budget
        out = self._post(f"{self.main_url}/v1/chat/completions", body, headers={"X-SWAT-Bypass": "1"})
        return out, time.monotonic() - t0

    def warm_prefill(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], float]:
        """Prefill new delta tokens into Main's slots[0] KV cache (max_tokens=0) so it overlaps with Spark Decider."""
        t0 = time.monotonic()
        body: dict[str, Any] = {
            "model": self.main_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 0,
            "chat_template_kwargs": {"enable_thinking": True},
            "reasoning_budget_tokens": 0,
        }
        if tools:
            body["tools"] = tools
        out = self._post(f"{self.main_url}/v1/chat/completions", body, headers={"X-SWAT-Bypass": "1"})
        return out, time.monotonic() - t0

    def passthrough_raw_chat(self, raw_body: bytes) -> tuple[int, str, bytes]:
        """Forward a raw /v1/chat/completions request directly to Main with X-SWAT-Bypass: 1 (e.g., images)."""
        headers = {"Content-Type": "application/json", "X-SWAT-Bypass": "1"}
        url = f"{self.main_url}/v1/chat/completions"
        try:
            return self._http_post_raw(url, raw_body, headers)
        except Exception:
            if self._cluster_cfg and self.refresh_cluster_ports():
                return self._http_post_raw(f"{self.main_url}/v1/chat/completions", raw_body, headers)
            raise

    def health(self) -> dict[str, Any]:
        res = {}
        for name, url in (("main", self.main_url), ("decider", self.decider_url)):
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
                    res[name] = {"url": url, "ok": r.status == 200}
            except Exception as exc:
                res[name] = {"url": url, "ok": False, "error": str(exc)}
        return res
