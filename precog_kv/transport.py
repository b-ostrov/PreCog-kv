"""Unified llama.cpp transport client for BOTH single-node (2 local llama-servers) and multi-node cluster (:8090 RDMA)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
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
        self.swat_dir = Path(swat_dir) if swat_dir else Path(os.environ.get("LLAMA_SWAT_DIR", "/tmp/precog_kv_ipc"))
        self.swat_dir.mkdir(parents=True, exist_ok=True)
        self.swat_token = swat_token or self._load_or_create_token()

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
        with urllib.request.urlopen(f"{cluster_url.rstrip('/')}/models", timeout=10) as r:
            data = json.loads(r.read().decode()).get("data", [])
        loaded = {m["id"]: m.get("status", {}).get("value") for m in data}
        if loaded.get(main_model_id) != "loaded" or loaded.get(decider_model_id) != "loaded":
            raise RuntimeError(f"Cluster models not loaded: {loaded}")

        # Discover local listening ports of llama-server child processes
        ps_out = subprocess.check_output(["ps", "-eo", "pid,command"]).decode(errors="ignore")
        main_port = dec_port = None
        for line in ps_out.splitlines():
            if "llama-server" not in line or "--port" not in line:
                continue
            pm = re.search(r"--port\s+(\d+)", line)
            if not pm:
                continue
            port = int(pm.group(1))
            if decider_model_id in line or (dec_port is None and "decider-flash" in line):
                dec_port = port
            elif main_model_id in line or (main_port is None and ("qwen3.8" in line.lower() or "qwen38" in line.lower() or "qwen4" in line.lower())):
                main_port = port
        if not main_port or not dec_port:
            raise RuntimeError(f"Could not auto-discover child ports (main={main_port}, dec={dec_port})")
        ep = cls(
            main_url=f"http://127.0.0.1:{main_port}",
            decider_url=f"http://127.0.0.1:{dec_port}",
            swat_dir=swat_dir,
            main_model=main_model_id,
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
        data = json.dumps(payload).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=data, headers=h)
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if self._cluster_cfg:
                old_main, old_dec = self.main_url, self.decider_url
                if self.refresh_cluster_ports():
                    new_url = url.replace(old_main, self.main_url).replace(old_dec, self.decider_url)
                    req = urllib.request.Request(new_url, data=data, headers=h)
                    with urllib.request.urlopen(req, timeout=self.timeout) as r:
                        return json.loads(r.read().decode("utf-8"))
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
            req = urllib.request.Request(url, data=raw_body, headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, r.headers.get("Content-Type", "application/json"), r.read()
        except Exception:
            if self._cluster_cfg and self.refresh_cluster_ports():
                req = urllib.request.Request(f"{self.main_url}/v1/chat/completions", data=raw_body, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return r.status, r.headers.get("Content-Type", "application/json"), r.read()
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
