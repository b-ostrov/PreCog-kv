#!/usr/bin/env python3
"""Live Amazon.com A/B Benchmark driving the user's real Ardia browser via Ardia CDP (`ardia browse`)
   and recording real live video via `ardia browse record start/stop` (Page.startScreencast).
   Works for both:
     - 3-NODE DUAL-RDMA Qwen3.8-Flash-Next 122B + PreCogKV v2.0 (--model qwen3.8-flash-next-split-mtp)
     - Qwen4-35B-A3B + PreCogKV v3.0 (--model qwen4-35b-a3b-split-mtp or qwen4-35b-a3b-mtp)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

LLM_URL = "http://192.168.234.2:8090/v1/chat/completions"
ARDIA_BIN = "/Users/macstudio/.local/bin/ardia"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Navigate the Ardia browser tab to a URL and return the page title and compact visible text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full https:// URL to open"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_js",
            "description": "Execute a JavaScript expression in the current Ardia browser tab via CDP Runtime.evaluate and return its string/JSON result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "JavaScript expression returning a string or JSON.stringify(...)"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll the current Ardia browser tab vertically (direction: 'down' or 'up', pixels: integer).",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["down", "up"]},
                    "pixels": {"type": "integer", "default": 900},
                },
                "required": ["direction"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are an expert hardware procurement analyst driving a live Ardia Chromium browser via CDP tools. "
    "Filter out unrelated items (stands, brackets, cables, Tesla GPUs, Jetson kits, Mac mini, MacBook, displays). "
    "Use run_js returning compact JSON via JSON.stringify(...) to extract structured Amazon search listings and product specs. "
    "Keep tool calls clean, minimal, and accurate."
)

USER_TASK = (
    "Perform a live product search, price comparison, and specification audit on Amazon.com between **NVIDIA DGX Spark** and **Apple Mac Studio M5**:\n"
    "1. Call open_url('https://www.amazon.com/s?k=NVIDIA+DGX+Spark+desktop') and then run_js to return a JSON array of the top 8 search results "
    "(from [data-component-type='s-search-result'], reading full title via [data-cy='title-recipe']?.innerText, asin via dataset.asin, price via .a-price .a-offscreen or 'See options', rating, and href).\n"
    "2. Call open_url('https://www.amazon.com/s?k=Apple+Mac+Studio+M5') and then run_js to return a JSON array of the top 8 search results "
    "(same fields: full title, asin, price, rating, href).\n"
    "3. Compare authentic NVIDIA DGX Spark / GB10 desktop systems against authentic Apple Mac Studio M5 desktop systems (filtering out stands, brackets, Jetson, Mac mini, MacBook). "
    "Identify the **BEST-PRICED** authentic option with a listed USD price (if an item says 'See options' or cannot ship to the current location, note that and do NOT spend extra turns probing buybox selectors).\n"
    "4. Open the Amazon product detail page of that **best-priced winning option**, call run_js ONCE to scroll down to its Technical Details / Product Specifications "
    "(#productDetails_techSpec_section_1, #prodDetails, or #feature-bullets using scrollIntoView({block:'center'})) and return JSON with "
    "'title', 'asin', 'price', 'availability', 'rating', 'bullets' (top 5 from #feature-bullets li), and 'specs' (up to 14 key-value pairs from spec tables).\n"
    "5. Also open the best authentic listing from the **other** product family (DGX Spark / GB10 vs Mac Studio M5), call run_js ONCE to scroll to its specs and extract its price/availability and top specs.\n"
    "6. Immediately reply with a concise side-by-side comparison table (Listing, ASIN, Price/Options, Availability, Key Hardware Specs), explicitly naming the Best-Price Winner and summarizing its specifications."
)


WV_DUAL_SYSTEM = (
    "You are an expert web research agent driving a live Ardia Chromium browser via CDP tools. "
    "Use open_url and run_js (returning compact JSON) to verify exact live numbers on each page. "
    "Keep tool calls minimal, direct, and accurate."
)

WV_DUAL_TASK = (
    "Answer these two live WebVoyager research tasks using the Ardia browser and return one concise Markdown summary table:\n"
    "1. Open 'https://github.com/pricing' and use run_js (or the page text) to find the exact GitHub Packages storage included in the Team plan vs the Enterprise plan, and compute how much more storage Enterprise includes over Team.\n"
    "2. Open 'https://huggingface.co/datasets?modality=modality:audio&sort=downloads' and use run_js to extract the top 3 most downloaded audio datasets (dataset repo id and downloads count) and identify the #1 most downloaded audio dataset.\n"
    "3. Immediately reply with a concise Markdown table summarizing both verified answers and exact figures."
)

WV_GH_SYSTEM = (
    "You are an expert web research agent driving a live Ardia Chromium browser via CDP tools. "
    "Navigate to the target page, extract the exact figures cleanly with open_url or run_js, and answer concisely."
)

WV_GH_TASK = (
    "Find out how much more GitHub Packages storage the Enterprise version has over Team in GitHub Pricing "
    "(https://github.com/pricing). Open the pricing page, inspect the GitHub Packages storage limits for Team "
    "and Enterprise, and reply with a concise comparison table and exact difference in GB."
)

def _strip_untrusted(txt: str) -> str:
    lines = []
    for ln in txt.splitlines():
        if ln.startswith("<<<UNTRUSTED_PAGE_CONTENT") or ln.startswith("<<<END_UNTRUSTED_PAGE_CONTENT"):
            continue
        lines.append(ln)
    return "\n".join(lines).strip()


class ArdiaCDPDriver:
    """Drives a dedicated Ardia tab via `ardia browse` (CDP) and records live video via `ardia browse record`."""

    def __init__(self, session_cwd: Path) -> None:
        self.cwd = session_cwd
        self.cwd.mkdir(parents=True, exist_ok=True)

    def _run(self, *args: str, timeout: int = 40) -> str:
        p = subprocess.run(
            [ARDIA_BIN, "browse", *args],
            cwd=str(self.cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = (p.stdout or "").strip()
        err = (p.stderr or "").strip()
        if p.returncode != 0 and not out:
            return f"ERROR(rc={p.returncode}): {err[:400]}"
        return _strip_untrusted(out)

    def start_recording(self, video_path: Path) -> str:
        if video_path.exists():
            video_path.unlink()
        return self._run("record", "start", str(video_path), timeout=20)

    def stop_recording(self) -> str:
        return self._run("record", "stop", timeout=30)

    def close(self) -> None:
        try:
            self._run("close", timeout=15)
        except Exception:
            pass

    def call_tool(self, name: str, args: dict[str, Any]) -> str:
        if name == "open_url":
            url = str(args.get("url") or "about:blank")
            out = self._run("open", url, timeout=45)
            # Keep open_url output concise (title + URL + first 2200 chars) so context stays fast
            if len(out) > 2600:
                out = out[:2600] + "\n...[trimmed; use run_js for exact DOM JSON]"
            return out
        if name == "run_js":
            expr = str(args.get("expression") or "document.title")
            # Evaluate directly via Ardia CDP Runtime.evaluate (returnByValue) for clean JSON
            raw = self._run(
                "cdp", "Runtime.evaluate",
                "--param", f"expression={expr}",
                "--param", "returnByValue:=true",
                "--param", "awaitPromise:=true",
                timeout=30,
            )
            try:
                obj = json.loads(raw)
                res = (obj.get("result") or {})
                if "exceptionDetails" in obj:
                    return json.dumps({"js_error": str(obj["exceptionDetails"])[:400]})
                val = res.get("value")
                s = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
            except Exception:
                s = raw
            if len(s) > 10000:
                s = s[:10000] + "...[truncated]"
            return s
        if name == "scroll":
            direction = str(args.get("direction") or "down")
            px = int(args.get("pixels") or 900)
            dy = px if direction == "down" else -px
            self._run("cdp", "Runtime.evaluate", "--param", f"expression=window.scrollBy(0, {dy}); 'ok'", "--param", "returnByValue:=true", timeout=15)
            return f"Scrolled {direction} by {px}px"
        return json.dumps({"error": f"unknown tool {name}"})


def call_llm(
    model_id: str,
    messages: list[dict[str, Any]],
    bypass_swat: bool,
    max_tokens: int = 2048,
) -> tuple[dict[str, Any], dict[str, str], float]:
    payload = {
        "model": model_id,
        "messages": messages,
        "tools": TOOLS,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    hdrs = {"Content-Type": "application/json"}
    if bypass_swat:
        hdrs["X-SWAT-Bypass"] = "1"
    t0 = time.monotonic()
    req = urllib.request.Request(LLM_URL, data=json.dumps(payload).encode(), headers=hdrs)
    with urllib.request.urlopen(req, timeout=300) as r:
        rh = {k.lower(): v for k, v in r.headers.items()}
        body = json.loads(r.read().decode())
    dt = time.monotonic() - t0
    return body, rh, dt


def run_episode(
    model_id: str,
    mode: str,
    out_dir: Path,
    max_turns: int = 12,
    preset: str = "amazon",
) -> dict[str, Any]:
    bypass = (mode == "vanilla")
    sess_dir = out_dir / f"ardia_sess_{mode}"
    driver = ArdiaCDPDriver(sess_dir)
    video_path = out_dir / f"ardia_raw_{mode}.webm"

    start_url = "https://github.com/" if preset in ("webvoyager_dual", "webvoyager_github") else "https://www.amazon.com/"
    if preset == "webvoyager_dual":
        sys_prompt, user_task = WV_DUAL_SYSTEM, WV_DUAL_TASK
    elif preset == "webvoyager_github":
        sys_prompt, user_task = WV_GH_SYSTEM, WV_GH_TASK
    else:
        sys_prompt, user_task = SYSTEM_PROMPT, USER_TASK

    # Open starting page in a fresh Ardia tab first, then start native Ardia CDP recording
    driver.call_tool("open_url", {"url": start_url})
    time.sleep(1.0)
    t_ep0 = time.monotonic()
    rec_msg = driver.start_recording(video_path)
    print(f"[{mode.upper():7s}] Ardia record: {rec_msg}", flush=True)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_task},
    ]

    events: list[dict[str, Any]] = [{"t": 0.0, "kind": "start", "label": "Task received (Ardia CDP)", "path": mode}]
    final_answer = ""
    total_llm_s = 0.0
    total_tool_s = 0.0
    total_reasoning_chars = 0

    try:
        for turn in range(1, max_turns + 1):
            t_req_start = time.monotonic() - t_ep0
            events.append({
                "t": round(t_req_start, 3),
                "kind": "llm_start",
                "turn": turn,
                "label": f"Turn {turn}: LLM thinking / deciding...",
                "path": "waiting",
            })

            body, rh, dt_llm = call_llm(model_id, messages, bypass_swat=bypass)
            total_llm_s += dt_llm
            t_req_end = time.monotonic() - t_ep0

            msg = body["choices"][0]["message"]
            swat_path = rh.get("x-swat-applied", "vanilla_main" if bypass else "native_main")
            calls = msg.get("tool_calls") or []
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()
            total_reasoning_chars += len(reasoning)
            usage = body.get("usage") or {}
            pk = body.get("precog_kv") or {}

            print(
                f"[{mode.upper():7s}] turn={turn:2d} llm={dt_llm:5.2f}s path={swat_path:20s} "
                f"calls={[c['function']['name'] for c in calls]} "
                f"reason_ch={len(reasoning)} content_ch={len(content)} mapped={pk.get('mapped_tokens', 0)}",
                flush=True,
            )

            asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if calls:
                asst_msg["tool_calls"] = calls
            messages.append(asst_msg)

            call_details = []
            for tc in calls:
                fn_name = tc["function"]["name"]
                raw_a = tc["function"].get("arguments", "{}")
                try:
                    parsed_a = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
                except Exception:
                    parsed_a = {"raw": str(raw_a)[:200]}
                call_details.append({"name": fn_name, "args": parsed_a})

            timings = body.get("timings") or {}
            spec = pk.get("speculative") or {}
            comp_toks = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
            if spec.get("tok_per_sec"):
                decode_tps = round(float(spec["tok_per_sec"]), 1)
            elif timings.get("predicted_per_second"):
                decode_tps = round(float(timings["predicted_per_second"]), 1)
            else:
                decode_tps = round(comp_toks / max(dt_llm, 0.05), 1) if comp_toks > 0 else 0.0

            events.append({
                "t": round(t_req_end, 3),
                "t_start": round(t_req_start, 3),
                "kind": "llm_done",
                "turn": turn,
                "dt_llm": round(dt_llm, 3),
                "path": swat_path,
                "calls": [c["function"]["name"] for c in calls],
                "call_details": call_details,
                "decider": pk.get("decider") or None,
                "reasoning_chars": len(reasoning),
                "reasoning_text": reasoning[:1800],
                "content_preview": content[:1200],
                "mapped_tokens": int(pk.get("mapped_tokens") or 0),
                "decode_tps": decode_tps,
                "completion_tokens": comp_toks,
                "timings": timings or None,
                "speculative": spec or None,
                "usage": usage,
                "label": (
                    f"Turn {turn} ({dt_llm:.2f}s, {decode_tps:.0f} tok/s) [{swat_path}] -> "
                    + (", ".join(c["function"]["name"] for c in calls) if calls else "FINAL COMPARISON")
                ),
            })

            if not calls:
                final_answer = content
                t_done = time.monotonic() - t_ep0
                events.append({
                    "t": round(t_done, 3),
                    "kind": "done",
                    "turn": turn,
                    "path": swat_path,
                    "label": f"DONE in {t_done:.2f}s",
                    "answer": final_answer,
                })
                break

            for tc in calls:
                fn = tc["function"]["name"]
                raw_args = tc["function"].get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    args = {}
                t_t0 = time.monotonic()
                out_txt = driver.call_tool(fn, args)
                dt_tool = time.monotonic() - t_t0
                total_tool_s += dt_tool
                low_out = out_txt.lower()
                if (
                    "enter the characters you see below" in low_out
                    or "make sure you're not a robot" in low_out
                    or "/checkpoint/continue" in low_out
                ):
                    print(f"[{mode.upper()}] ANTI_BOT_GATE_DETECTED on turn {turn}! Stopping cleanly.", flush=True)
                    return {"mode": mode, "captcha_blocked": True, "events": events}
                t_after_tool = time.monotonic() - t_ep0
                events.append({
                    "t": round(t_after_tool, 3),
                    "kind": "tool_done",
                    "turn": turn,
                    "tool": fn,
                    "args": args,
                    "out_preview": out_txt[:420],
                    "dt_tool": round(dt_tool, 3),
                    "out_chars": len(out_txt),
                    "path": swat_path,
                    "label": f"Ardia CDP: {fn} ({dt_tool:.2f}s, {len(out_txt)} chars)",
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{turn}"),
                    "name": fn,
                    "content": out_txt,
                })
    finally:
        time.sleep(0.6)
        stop_msg = driver.stop_recording()
        print(f"[{mode.upper():7s}] Ardia record stop: {stop_msg}", flush=True)
        driver.close()

    total_wall = events[-1]["t"] if events else (time.monotonic() - t_ep0)
    summary = {
        "mode": mode,
        "model": model_id,
        "browser": "Ardia Browser (CDP Runtime.evaluate + ardia browse record)",
        "video_path": str(video_path),
        "total_wall_s": round(total_wall, 3),
        "total_llm_s": round(total_llm_s, 3),
        "total_tool_s": round(total_tool_s, 3),
        "total_reasoning_chars": total_reasoning_chars,
        "n_turns": sum(1 for e in events if e["kind"] == "llm_done"),
        "final_answer": final_answer,
        "events": events,
    }
    (out_dir / f"trace_{mode}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        f"=== {mode.upper()} FINISHED: wall={total_wall:.2f}s llm={total_llm_s:.2f}s "
        f"tool={total_tool_s:.2f}s turns={summary['n_turns']} ===\n"
        f"ANSWER:\n{final_answer}\n",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--only", choices=["both", "precog", "vanilla"], default="both")
    ap.add_argument("--preset", choices=["amazon", "webvoyager_dual", "webvoyager_github"], default="amazon")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.only in ("both", "precog"):
        res_precog = run_episode(args.model, "precog", out_dir, max_turns=args.max_turns, preset=args.preset)
        if res_precog.get("captcha_blocked"):
            return
    else:
        res_precog = json.loads((out_dir / "trace_precog.json").read_text())

    if args.only in ("both", "vanilla"):
        if args.only == "both":
            time.sleep(2.5)
        res_vanilla = run_episode(args.model, "vanilla", out_dir, max_turns=args.max_turns, preset=args.preset)
        if res_vanilla.get("captcha_blocked"):
            return
    else:
        res_vanilla = json.loads((out_dir / "trace_vanilla.json").read_text())

    comp = {
        "model": args.model,
        "precog_wall_s": res_precog["total_wall_s"],
        "vanilla_wall_s": res_vanilla["total_wall_s"],
        "wall_speedup": round(res_vanilla["total_wall_s"] / max(res_precog["total_wall_s"], 1e-3), 2),
        "precog_llm_s": res_precog["total_llm_s"],
        "vanilla_llm_s": res_vanilla["total_llm_s"],
        "llm_speedup": round(res_vanilla["total_llm_s"] / max(res_precog["total_llm_s"], 1e-3), 2),
    }
    (out_dir / "comparison.json").write_text(json.dumps(comp, indent=2))
    print("COMPARISON:", json.dumps(comp, indent=2), flush=True)


if __name__ == "__main__":
    main()
