#!/usr/bin/env python3
"""Full 5-Task Official WebVoyager Live Split-View Recorder (Ardia CDP `.webm` + Streaming Telemetry)
for PreCogKV v3 (Qwen4-35B-A3B + Spark GB10 CUDA) & PreCogKV v2 (Qwen3.8-122B Dual-RDMA + Spark GB10 CUDA).

Records every task (`GitHub--3`, `ArXiv--5`, `Huggingface--7`, `Apple--0`, `Amazon--3`) for both
`vanilla` and `precog` with native `ardia browse record` video + full turn-by-turn telemetry so
`render_webvoyager_split.py` can stitch all 5 tasks into one continuous synchronized <=30s race video & GIF.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROUTER_URL = "http://192.168.234.2:8090/v1/chat/completions"
ARDIA_BIN = "/Users/macstudio/.local/bin/ardia"

PILOT_TASKS: list[dict[str, Any]] = [
    {
        "id": "GitHub--3",
        "short": "GitHub",
        "web_name": "GitHub",
        "web": "https://github.com/",
        "ques": "Find out how much more package storage the Enterprise version has over Team in GitHub Pricing.",
        "check_any": ["48", "50 gb", "50gb", "2 gb", "2gb", "48 gb", "48gb"],
    },
    {
        "id": "ArXiv--5",
        "short": "ArXiv",
        "web_name": "ArXiv",
        "web": "https://arxiv.org/",
        "ques": 'Search papers about "quantum computing" which has been submitted to the Quantum Physics category on ArXiv. How many results in total. What if search in all archives?',
        "check_any": ["quant-ph", "quantum physics", "all", "results"],
    },
    {
        "id": "Huggingface--7",
        "short": "HF",
        "web_name": "Huggingface",
        "web": "https://huggingface.co/",
        "ques": "Which is the most downloaded audio related dataset on Hugging face currently.",
        "check_any": ["/", "download", "audio"],
    },
    {
        "id": "Apple--0",
        "short": "Apple",
        "web_name": "Apple",
        "web": "https://www.apple.com/",
        "ques": "Compare the prices of the latest models of MacBook Air available on Apple's website.",
        "check_any": ["$", "13", "15", "macbook air"],
    },
    {
        "id": "Amazon--3",
        "short": "Amazon",
        "web_name": "Amazon",
        "web": "https://www.amazon.com/",
        "ques": "Find climbing gears and sort the results by price high to low. Answer the first 3 results after sorting.",
        "check_any": ["$", "1.", "2.", "3."],
    },
]

BROWSER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "browser_open",
            "description": "Navigate the browser tab to a URL and return the page title, interactive @eN element refs, and page text.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Full http(s) URL to open"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_click",
            "description": "Click an interactive element by its @eN ref (e.g. '@e12') or visible text label.",
            "parameters": {
                "type": "object",
                "properties": {"ref": {"type": "string", "description": "Element ref like '@e12'"}},
                "required": ["ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_fill",
            "description": "Type text into an input/search field ref (e.g. '@e7') and optionally press Enter to submit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "description": "Input element ref like '@e7'"},
                    "value": {"type": "string", "description": "Text to enter"},
                    "submit": {"type": "boolean", "description": "Press Enter after filling (default true)"},
                },
                "required": ["ref", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_select",
            "description": "Select an option in a dropdown/combobox element by ref and option text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "description": "Select/combobox ref like '@e10'"},
                    "option": {"type": "string", "description": "Option label or value to select"},
                },
                "required": ["ref", "option"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_read",
            "description": "Read detailed page text (optionally scoped to a CSS selector like 'main' or 'table').",
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {"type": "string", "description": "Optional CSS selector (empty for full page)"}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_links",
            "description": "List matching links (text + URL) on the current page filtered by a regex/substring pattern.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string", "description": "Substring or regex pattern"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_query",
            "description": "Extract structured rows from tables or repeated cards via CSS selector (e.g. 'table', 'article').",
            "parameters": {
                "type": "object",
                "properties": {"selector": {"type": "string", "description": "CSS selector to query"}},
                "required": ["selector"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_scroll",
            "description": "Scroll the page down or up and return updated visible content.",
            "parameters": {
                "type": "object",
                "properties": {"direction": {"type": "string", "enum": ["down", "up"]}},
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are an efficient live web browsing agent solving WebVoyager tasks using Ardia browser tools. "
    "Use the interactive @eN refs returned by tool outputs to click, fill, select, or navigate directly to URLs when faster. "
    "Be concise and accurate: once you have verified the exact facts on the live page, stop calling tools and give a clear, complete final answer with exact numbers/names."
)

_NONCE_RE = re.compile(r"<<<(?:END_)?UNTRUSTED_PAGE_CONTENT[^>]*>>>[^\n]*\n?")


def _clean_ardia(out: str, limit: int = 5200) -> str:
    txt = _NONCE_RE.sub("", out).strip()
    if len(txt) > limit:
        txt = txt[:limit] + f"\n... [truncated {len(txt) - limit} chars]"
    return txt


def run_ardia(cwd: str, args: list[str], timeout: int = 35) -> tuple[str, float]:
    t0 = time.monotonic()
    try:
        p = subprocess.run(
            [ARDIA_BIN, "browse"] + args,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        raw = (p.stdout or "") + ("\n" + p.stderr if p.stderr else "")
    except subprocess.TimeoutExpired:
        raw = f"[ardia timeout after {timeout}s]"
    except Exception as exc:
        raw = f"[ardia error: {exc}]"
    return _clean_ardia(raw), time.monotonic() - t0


def exec_browser_tool(cwd: str, name: str, args: dict[str, Any]) -> tuple[str, float]:
    if name == "browser_open":
        url = str(args.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        return run_ardia(cwd, ["open", url])
    if name == "browser_click":
        ref = str(args.get("ref") or "").strip()
        if ref and not ref.startswith("@") and re.fullmatch(r"e\d+", ref):
            ref = "@" + ref
        return run_ardia(cwd, ["click", ref])
    if name == "browser_fill":
        ref = str(args.get("ref") or "").strip()
        if ref and not ref.startswith("@") and re.fullmatch(r"e\d+", ref):
            ref = "@" + ref
        val = str(args.get("value") or "")
        submit = args.get("submit", True)
        if submit:
            t0 = time.monotonic()
            out1, _ = run_ardia(cwd, ["fill", ref, val])
            out2, _ = run_ardia(cwd, ["press", "Enter"])
            out3, _ = run_ardia(cwd, ["wait", "1500"])
            out4, _ = run_ardia(cwd, ["read"])
            comb = f"{out1}\n--- after Enter ---\n{out2}\n{out4}"
            return _clean_ardia(comb), time.monotonic() - t0
        return run_ardia(cwd, ["fill", ref, val])
    if name == "browser_select":
        ref = str(args.get("ref") or "").strip()
        if ref and not ref.startswith("@") and re.fullmatch(r"e\d+", ref):
            ref = "@" + ref
        opt = str(args.get("option") or "")
        return run_ardia(cwd, ["select", ref, opt])
    if name == "browser_read":
        sel = str(args.get("selector") or "").strip()
        return run_ardia(cwd, ["read", "-s", sel] if sel else ["read"])
    if name == "browser_links":
        pat = str(args.get("pattern") or ".*").strip()
        return run_ardia(cwd, ["links", pat])
    if name == "browser_query":
        sel = str(args.get("selector") or "table").strip()
        return run_ardia(cwd, ["query", sel])
    if name == "browser_scroll":
        direction = str(args.get("direction") or "down").strip()
        t0 = time.monotonic()
        run_ardia(cwd, ["scroll", direction, "700"])
        out, _ = run_ardia(cwd, ["read"])
        return out, time.monotonic() - t0
    return f"[unknown tool: {name}]", 0.0


def call_llm(
    model_id: str,
    messages: list[dict[str, Any]],
    bypass_swat: bool,
    max_tokens: int = 768,
) -> tuple[dict[str, Any], dict[str, str], float]:
    body: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "tools": BROWSER_TOOLS,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    headers = {"Content-Type": "application/json"}
    if bypass_swat:
        headers["X-SWAT-Bypass"] = "1"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    for attempt in range(3):
        t0 = time.monotonic()
        req = urllib.request.Request(ROUTER_URL, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                rh = {k.lower(): v for k, v in r.headers.items()}
                resp = json.loads(r.read().decode("utf-8"))
            return resp, rh, time.monotonic() - t0
        except urllib.error.HTTPError as e:
            if e.code >= 500 and attempt < 2:
                time.sleep(2.5)
                continue
            raise
    raise RuntimeError("unreachable")


def run_recorded_task(
    model_id: str,
    mode: str,
    task: dict[str, Any],
    out_dir: Path,
    max_turns: int = 10,
) -> dict[str, Any]:
    bypass = (mode == "vanilla")
    cwd = tempfile.mkdtemp(prefix=f"wvrec_{task['id']}_{mode}_")
    video_path = out_dir / f"vid_{task['id']}_{mode}.webm"
    if video_path.exists():
        video_path.unlink()

    events: list[dict[str, Any]] = []
    total_llm_s = 0.0
    total_browser_s = 0.0
    total_dec_s = 0.0
    total_think_chars = 0
    total_comp_toks = 0
    total_mapped_toks = 0
    final_answer = ""
    outcome = "max_turns"
    captcha_blocked = False

    try:
        # Open starting page cleanly, then start native Ardia CDP recording so t=0 aligns with video frame 0!
        init_obs, init_b_s = run_ardia(cwd, ["open", task["web"]])
        time.sleep(0.5)
        t_rec0 = time.monotonic()
        run_ardia(cwd, ["record", "start", str(video_path)], timeout=20)
        events.append({"t": 0.0, "kind": "start", "task_id": task["id"], "web": task["web"]})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Task ({task['id']} on {task['web_name']}): {task['ques']}\n\n"
                    f"Starting page ({task['web']}) is already open:\n{init_obs}"
                ),
            },
        ]

        for turn in range(1, max_turns + 1):
            t_req_start = time.monotonic() - t_rec0
            events.append({"t": round(t_req_start, 3), "kind": "llm_start", "turn": turn})

            resp, rh, dt_llm = call_llm(model_id, messages, bypass_swat=bypass)
            total_llm_s += dt_llm
            t_req_end = time.monotonic() - t_rec0

            msg = resp["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            rc = (msg.get("reasoning_content") or "").strip()
            calls = msg.get("tool_calls") or []
            usage = resp.get("usage") or {}
            timings = resp.get("timings") or {}
            pk = resp.get("precog_kv") or {}
            dec = pk.get("decider") or {}
            spec = pk.get("speculative") or {}
            path = rh.get("x-swat-applied") or pk.get("path") or ("vanilla_main" if bypass else "native_main")

            comp_toks = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
            if spec.get("tok_per_sec"):
                decode_tps = round(float(spec["tok_per_sec"]), 1)
            elif timings.get("predicted_per_second"):
                decode_tps = round(float(timings["predicted_per_second"]), 1)
            else:
                decode_tps = round(comp_toks / max(dt_llm, 0.05), 1) if comp_toks > 0 else 0.0

            dec_s = float(dec.get("seconds") or 0.0)
            mapped_t = int(pk.get("mapped_tokens") or 0)
            total_dec_s += dec_s
            total_think_chars += len(rc)
            total_comp_toks += comp_toks
            total_mapped_toks += mapped_t

            call_details = []
            for tc in calls:
                fn = tc["function"]["name"]
                raw_a = tc["function"].get("arguments", "{}")
                try:
                    ad = json.loads(raw_a) if isinstance(raw_a, str) else dict(raw_a)
                except Exception:
                    ad = {"raw": str(raw_a)[:120]}
                call_details.append({"name": fn, "args": ad})

            events.append({
                "t": round(t_req_end, 3),
                "t_start": round(t_req_start, 3),
                "kind": "llm_done",
                "turn": turn,
                "dt_llm": round(dt_llm, 3),
                "path": path,
                "calls": [c["name"] for c in call_details],
                "call_details": call_details,
                "decider": dec or None,
                "reasoning_chars": len(rc),
                "reasoning_text": rc[:1200],
                "content_preview": content[:800],
                "mapped_tokens": mapped_t,
                "decode_tps": decode_tps,
                "completion_tokens": comp_toks,
                "usage": usage,
            })

            if not calls:
                final_answer = content
                outcome = "done"
                events.append({
                    "t": round(time.monotonic() - t_rec0, 3),
                    "kind": "done",
                    "turn": turn,
                    "path": path,
                    "answer": final_answer[:600],
                })
                break

            messages.append({"role": "assistant", "content": content, "tool_calls": calls})
            for tc, cd in zip(calls, call_details):
                obs, dt_b = exec_browser_tool(cwd, cd["name"], cd["args"])
                total_browser_s += dt_b
                low_obs = obs.lower()
                if (
                    "enter the characters you see below" in low_obs
                    or "make sure you're not a robot" in low_obs
                    or "/checkpoint/continue" in low_obs
                ):
                    captcha_blocked = True
                    outcome = "captcha_blocked"
                    break
                events.append({
                    "t": round(time.monotonic() - t_rec0, 3),
                    "kind": "tool_done",
                    "turn": turn,
                    "tool": cd["name"],
                    "args": cd["args"],
                    "dt_tool": round(dt_b, 3),
                    "out_chars": len(obs),
                    "out_preview": obs[:320],
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{turn}_{cd['name']}",
                    "name": cd["name"],
                    "content": obs,
                })
            if captcha_blocked:
                break
    finally:
        time.sleep(0.35)
        run_ardia(cwd, ["record", "stop"], timeout=25)
        run_ardia(cwd, ["close"], timeout=10)
        shutil.rmtree(cwd, ignore_errors=True)

    wall_s = events[-1]["t"] if events else 0.0
    low = final_answer.lower()
    hits = [kw for kw in task["check_any"] if kw in low]
    heuristic_ok = (outcome == "done") and (len(final_answer) >= 15) and (len(hits) >= 1)

    rec = {
        "task_id": task["id"],
        "short": task["short"],
        "web_name": task["web_name"],
        "ques": task["ques"],
        "model": model_id,
        "mode": mode,
        "video_path": str(video_path),
        "outcome": outcome,
        "heuristic_ok": heuristic_ok,
        "matched_signals": hits,
        "wall_s": round(wall_s, 3),
        "llm_s": round(total_llm_s, 3),
        "browser_s": round(total_browser_s, 3),
        "decider_s": round(total_dec_s, 3),
        "turns": sum(1 for e in events if e["kind"] == "llm_done"),
        "think_chars": total_think_chars,
        "completion_tokens": total_comp_toks,
        "mapped_tokens": total_mapped_toks,
        "final_answer": final_answer[:800],
        "events": events,
    }
    (out_dir / f"trace_{task['id']}_{mode}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="v3,v2")
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--resume", action="store_true", help="Reuse valid already-recorded task traces/videos")
    ap.add_argument("--out-root", default="/Users/macstudio/Documents/c2c-projector/data/live_tests/webvoyager_full_split")
    args = ap.parse_args()

    model_map = {
        "v3": "qwen4-35b-a3b-mtp",
        "v2": "qwen3.8-flash-next-split-mtp",
    }
    versions = [m.strip() for m in args.models.split(",") if m.strip() in model_map]
    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)

    def _load_existing(vdir: Path, tid: str, mode: str) -> dict[str, Any] | None:
        if not args.resume:
            return None
        tp = vdir / f"trace_{tid}_{mode}.json"
        if not tp.exists():
            return None
        try:
            rec = json.loads(tp.read_text())
            vp = Path(rec.get("video_path") or "")
            if rec.get("outcome") != "captcha_blocked" and vp.exists() and vp.stat().st_size > 2000:
                return rec
        except Exception:
            pass
        return None

    for ver in versions:
        mid = model_map[ver]
        vdir = root / ver
        vdir.mkdir(parents=True, exist_ok=True)
        print(f"\n==================== FULL 5-TASK WEBVOYAGER RECORD: {ver.upper()} ({mid}) ====================", flush=True)
        rows = []
        for t in PILOT_TASKS:
            print(f"\n--- [{ver.upper()}] {t['id']} ({t['web_name']}): {t['ques']} ---", flush=True)
            r_pre = _load_existing(vdir, t["id"], "precog")
            if r_pre is not None:
                print(f"  PRECOG : [RESUMED] ok={r_pre['heuristic_ok']} wall={r_pre['wall_s']:5.1f}s llm={r_pre['llm_s']:5.1f}s turns={r_pre['turns']:2d}", flush=True)
            else:
                r_pre = run_recorded_task(mid, "precog", t, vdir, max_turns=args.max_turns)
                print(
                    f"  PRECOG : ok={r_pre['heuristic_ok']} wall={r_pre['wall_s']:5.1f}s llm={r_pre['llm_s']:5.1f}s "
                    f"brw={r_pre['browser_s']:4.1f}s turns={r_pre['turns']:2d} think={r_pre['think_chars']:5d}ch | ans={r_pre['final_answer'][:85]!r}",
                    flush=True,
                )
            r_van = _load_existing(vdir, t["id"], "vanilla")
            if r_van is not None:
                print(f"  VANILLA: [RESUMED] ok={r_van['heuristic_ok']} wall={r_van['wall_s']:5.1f}s llm={r_van['llm_s']:5.1f}s turns={r_van['turns']:2d}", flush=True)
            else:
                if t["web_name"] == "Amazon":
                    time.sleep(5.0)
                else:
                    time.sleep(1.0)
                r_van = run_recorded_task(mid, "vanilla", t, vdir, max_turns=args.max_turns)
                print(
                    f"  VANILLA: ok={r_van['heuristic_ok']} wall={r_van['wall_s']:5.1f}s llm={r_van['llm_s']:5.1f}s "
                    f"brw={r_van['browser_s']:4.1f}s turns={r_van['turns']:2d} think={r_van['think_chars']:5d}ch | ans={r_van['final_answer'][:85]!r}",
                    flush=True,
                )
            rows.append({"task_id": t["id"], "short": t["short"], "vanilla": r_van, "precog": r_pre})
            (vdir / "manifest.json").write_text(json.dumps({"version": ver, "model": mid, "rows": rows}, indent=2, ensure_ascii=False))

        van_w = sum(r["vanilla"]["wall_s"] for r in rows)
        pre_w = sum(r["precog"]["wall_s"] for r in rows)
        van_l = sum(r["vanilla"]["llm_s"] for r in rows)
        pre_l = sum(r["precog"]["llm_s"] for r in rows)
        van_ok = sum(int(r["vanilla"]["heuristic_ok"]) for r in rows)
        pre_ok = sum(int(r["precog"]["heuristic_ok"]) for r in rows)
        van_th = sum(r["vanilla"]["think_chars"] for r in rows)
        pre_th = sum(r["precog"]["think_chars"] for r in rows)
        print(
            f"\n>>> RECORDED {ver.upper()}: OK {pre_ok}/5 vs {van_ok}/5 | "
            f"WALL {pre_w:.1f}s vs {van_w:.1f}s ({van_w/max(pre_w,0.1):.2f}x) | "
            f"LLM {pre_l:.1f}s vs {van_l:.1f}s ({van_l/max(pre_l,0.1):.2f}x) | "
            f"THINK {pre_th} vs {van_th} ({van_th/max(pre_th,1):.1f}x fewer)",
            flush=True,
        )


if __name__ == "__main__":
    main()
