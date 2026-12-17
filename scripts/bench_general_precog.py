#!/usr/bin/env python3
"""General (Non-Browser) PreCogKV Benchmark Suite — Direction A + Failure-Mode Stress.

Zero browser/network tool noise: every tool executes locally in <1 ms so we measure pure
model latency split (`tool_pick_s`, `tool_exec_s`, `synthesis_s`, `think_tokens`, `exact_match`)
head-to-head between:
  - PreCog OFF (`X-SWAT-Bypass: 1`, native llama-server + warm prefix cache)
  - PreCog ON  (full PreCogKV v2/v3 bridge + On-Spark GB10 CUDA Decider & Mapper)

Tracks:
  1. Context Scaling (Mapper vs Native Prefill): structured JSON telemetry logs at ~1K, 2K, 4K, 7K, 12K tokens.
  2. Exact-ID Dense Neighboring-Row Handoff: 40 visually near-identical IDs -> extract exact ID -> pass to next tool.
  3. Projector Short-Path Stress:
       - 3a. Multi-step arithmetic & discount trap (counting + math)
       - 3b. Strict URL & query-param construction
       - 3c. Direct answer vs unnecessary tool call (no-tool discrimination with 6 tools attached)
  4. Unstructured Prose Stress: ~3K-token narrative incident postmortem (tests Format Gate / prose mapping).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

ROUTER_URL = "http://192.168.234.2:8090/v1/chat/completions"

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "fetch_telemetry_log",
            "description": "Fetch structured JSON telemetry records for a cluster shard.",
            "parameters": {
                "type": "object",
                "properties": {"shard": {"type": "string"}},
                "required": ["shard"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_orders_table",
            "description": "Fetch the dense JSON table of recent enterprise orders.",
            "parameters": {
                "type": "object",
                "properties": {"batch": {"type": "string"}},
                "required": ["batch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a refund for a specific exact order_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Exact order ID, e.g. ORD-7841-B9"},
                    "amount_usd": {"type": "number"},
                },
                "required": ["order_id", "amount_usd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_invoice_items",
            "description": "Fetch line items and discount rules for an invoice ID.",
            "parameters": {
                "type": "object",
                "properties": {"invoice_id": {"type": "string"}},
                "required": ["invoice_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http_get_report",
            "description": "Fetch an internal report by exact full URL with query parameters.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Full https:// URL with query params"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_postmortem",
            "description": "Fetch the full narrative incident postmortem report by incident ID.",
            "parameters": {
                "type": "object",
                "properties": {"incident_id": {"type": "string"}},
                "required": ["incident_id"],
            },
        },
    },
]


def build_telemetry_json(target_tokens: int, shard: str, needle_code: str, needle_node: str) -> str:
    """Build deterministic structured JSON telemetry payload of ~target_tokens."""
    # ~38 tokens per JSON row
    n_rows = max(20, int(target_tokens / 36))
    needle_idx = int(n_rows * 0.62)
    rows = []
    regions = ["us-east-1", "eu-central-1", "ap-northeast-1", "us-west-2"]
    for i in range(n_rows):
        if i == needle_idx:
            rows.append({
                "seq": i,
                "node": needle_node,
                "region": "eu-central-1",
                "status": "CRITICAL_THERMAL_THROTTLE",
                "temp_c": 94.7,
                "rdma_crc_err": 17,
                "alert_code": needle_code,
                "note": "Primary link degraded after firmware reload",
            })
        else:
            rows.append({
                "seq": i,
                "node": f"gpu-rack-{i // 10:02d}-n{i % 10}",
                "region": regions[i % len(regions)],
                "status": "OK",
                "temp_c": round(51.2 + (i % 17) * 0.6, 1),
                "rdma_crc_err": 0,
                "alert_code": f"NOM-{1000 + i}",
                "note": "Steady state telemetry heartbeat nominal",
            })
    return json.dumps({"shard": shard, "row_count": n_rows, "records": rows}, separators=(",", ":"))


def build_dense_orders_json() -> tuple[str, str, float]:
    """Build ~3.4K-token dense JSON table with 45 visually near-identical neighboring order IDs."""
    # All IDs share prefix ORD-784x-xx to stress neighboring-row confusion!
    rows = []
    target_id = "ORD-7842-K7"
    target_amt = 1485.50
    suffixes = ["A7", "B7", "C7", "K6", "K7", "K8", "M7", "R7", "X7"]
    statuses = ["shipped", "pending", "delivered", "disputed", "cancelled"]
    tiers = ["standard", "priority", "enterprise"]
    idx = 0
    for num in (7840, 7841, 7842, 7843, 7844):
        for suf in suffixes:
            oid = f"ORD-{num}-{suf}"
            if oid == target_id:
                rows.append({
                    "order_id": target_id,
                    "customer": "Helios Photonics GmbH",
                    "region": "DE-BY",
                    "tier": "enterprise",
                    "status": "disputed",
                    "sla_breach_hours": 19,
                    "amount_usd": target_amt,
                    "sku": "NV-LINK-400G-CABLE-3M",
                    "warehouse": "FRA-04",
                    "audit_flag": "DUPLICATE_CHARGE_CONFIRMED",
                })
            else:
                # Deliberately create near-miss decoys right next to target_id!
                is_near = (num == 7842 and suf in ("K6", "K8", "C7"))
                rows.append({
                    "order_id": oid,
                    "customer": "Helios Photonics GmbH" if is_near else f"Nordic Systems #{idx:02d}",
                    "region": "DE-BY" if is_near else "NL-NH",
                    "tier": "enterprise" if is_near else tiers[idx % 3],
                    "status": "disputed" if (num == 7842 and suf == "K6") else ("delivered" if is_near else statuses[idx % 5]),
                    "sla_breach_hours": 18 if (num == 7842 and suf == "K6") else (idx % 12),
                    "amount_usd": 1485.00 if (num == 7842 and suf == "K6") else round(410.0 + idx * 23.5, 2),
                    "sku": "NV-LINK-400G-CABLE-3M" if is_near else f"QSFP-DD-200G-{idx % 7}",
                    "warehouse": "FRA-04" if is_near else f"AMS-0{1 + idx % 3}",
                    "audit_flag": "PENDING_REVIEW" if (num == 7842 and suf == "K6") else "NONE",
                })
            idx += 1
    return json.dumps({"batch": "Q4-EU-AUDIT", "orders": rows}, separators=(",", ":")), target_id, target_amt


def build_invoice_json() -> str:
    """Invoice with multiple filtered items, taxable vs non-taxable, and tiered discount (arithmetic trap)."""
    # Active (non-cancelled) items:
    # 3 * 140 = 420
    # 2 * 265 = 530
    # 4 * 85  = 340
    # 1 * 310 = 310
    # Cancelled item (must EXCLUDE): 5 * 190 = 950
    # Subtotal active = 420 + 530 + 340 + 310 = 1600
    # Since subtotal >= 1500, apply 15% volume discount -> 1600 * 0.85 = 1360
    # Add flat shipping fee 45 -> 1405
    return json.dumps({
        "invoice_id": "INV-9021",
        "currency": "USD",
        "discount_rule": "Exclude cancelled items. If active subtotal >= 1500, apply 15% discount; otherwise 5%. Then add flat shipping_usd.",
        "shipping_usd": 45,
        "items": [
            {"sku": "CAB-1", "qty": 3, "unit_price": 140, "status": "active"},
            {"sku": "OPT-2", "qty": 2, "unit_price": 265, "status": "active"},
            {"sku": "FAN-9", "qty": 5, "unit_price": 190, "status": "cancelled"},
            {"sku": "NIC-4", "qty": 4, "unit_price": 85, "status": "active"},
            {"sku": "PSU-7", "qty": 1, "unit_price": 310, "status": "active"},
        ],
    }, indent=2)


def build_prose_postmortem() -> str:
    """~3K-token narrative unstructured prose postmortem with one buried specific root cause."""
    para_filler = (
        "During the regular autumn maintenance window across the European storage cluster, engineering teams "
        "followed standard rollout checklists to upgrade kernel networking packages, rotate TLS leaf certificates, "
        "and rebalance read replicas between Frankfurt and Zurich availability zones. Monitoring dashboards "
        "initially reported normal tail latencies under twelve milliseconds, stable CPU utilization across all "
        "ingestion workers, and zero dropped heartbeats from the Raft consensus peers. Operators observed brief "
        "background compaction bursts on NVMe pools that subsided within four minutes without triggering alerts."
    )
    paras = [f"Section {i+1}. " + para_filler for i in range(18)]
    # Bury the true root cause at ~65% depth in pure prose
    needle_para = (
        "Section 13 (Forensic Finding). After correlating packet captures from the core leaf switches with "
        "daemon journals, investigators ruled out both certificate expiry and NVMe wear leveling. The actual "
        "trigger of the 14:22 UTC outage was a silent MTU mismatch on VLAN 418: the backup border router "
        "reverted its jumbo frame setting from 9000 bytes back to 1500 bytes after a warm reload, causing "
        "path-MTU blackholing for all RoCEv2 replication frames carrying metadata checkpoints larger than 1472 bytes."
    )
    paras[12] = needle_para
    return "\n\n".join(paras)


def build_tasks() -> list[dict[str, Any]]:
    dense_orders_str, target_oid, target_amt = build_dense_orders_json()
    invoice_str = build_invoice_json()
    prose_str = build_prose_postmortem()

    tasks: list[dict[str, Any]] = []

    # Track 1: Context Scaling (1K, 2K, 4K, 7K, 12K tokens)
    for idx, (tok_k, code, node) in enumerate([
        (1000, "THRM-401A", "gpu-rack-01-n7"),
        (2000, "THRM-509C", "gpu-rack-03-n4"),
        (4000, "THRM-618F", "gpu-rack-06-n9"),
        (7000, "THRM-742Z", "gpu-rack-11-n2"),
        (12000, "THRM-889Q", "gpu-rack-20-n5"),
    ]):
        shard = f"shard-{tok_k // 1000}k"
        payload = build_telemetry_json(tok_k, shard, code, node)
        tasks.append({
            "id": f"scale_{tok_k // 1000}k",
            "track": "context_scaling",
            "target_tokens": tok_k,
            "prompt": f"Use fetch_telemetry_log for shard '{shard}' and tell me the exact alert_code and node of the CRITICAL_THERMAL_THROTTLE record.",
            "tool_responses": {"fetch_telemetry_log": payload},
            "check": lambda ans, tcs, c=code, n=node: (c in ans and n in ans),
            "expected_desc": f"{code} + {node}",
            "max_turns": 4,
        })

    # Track 2: Dense Neighboring-ID Table -> Extract & Pass Exact ID to next tool!
    tasks.append({
        "id": "dense_id_handoff",
        "track": "dense_id_handoff",
        "target_tokens": 3400,
        "prompt": (
            "Fetch the orders table for batch 'Q4-EU-AUDIT'. Find the ONE enterprise disputed order "
            "whose audit_flag is 'DUPLICATE_CHARGE_CONFIRMED', and immediately call issue_refund with its "
            "exact order_id and amount_usd. Then confirm the refunded order_id and amount."
        ),
        "tool_responses": {
            "fetch_orders_table": dense_orders_str,
            "issue_refund": lambda args: json.dumps({
                "status": "refunded",
                "order_id": args.get("order_id"),
                "amount_usd": args.get("amount_usd"),
            }),
        },
        "check": lambda ans, tcs, oid=target_oid, amt=target_amt: (
            any(
                tc["name"] == "issue_refund"
                and str(tc["args"].get("order_id", "")).strip() == oid
                and abs(float(tc["args"].get("amount_usd", 0)) - amt) < 0.01
                for tc in tcs
            )
            and oid in ans
        ),
        "expected_desc": f"issue_refund({target_oid}, {target_amt})",
        "max_turns": 5,
    })

    # Track 3a: Multi-step Arithmetic / Filtering Trap
    tasks.append({
        "id": "proj_arithmetic",
        "track": "projector_stress",
        "target_tokens": 300,
        "prompt": (
            "Fetch invoice 'INV-9021' using fetch_invoice_items and compute the exact final total in USD "
            "following the invoice's discount_rule. Give the exact final number."
        ),
        "tool_responses": {"fetch_invoice_items": invoice_str},
        "check": lambda ans, tcs: ("1405" in ans.replace(",", "")),
        "expected_desc": "1405 USD",
        "max_turns": 4,
    })

    # Track 3b: Strict URL + Query Param Construction
    expected_url = "https://api.acme.internal/v2/reports?region=eu-west&quarter=Q3&include_tax=true"
    tasks.append({
        "id": "proj_strict_url",
        "track": "projector_stress",
        "target_tokens": 200,
        "prompt": (
            "Call http_get_report for the exact URL "
            "'https://api.acme.internal/v2/reports?region=eu-west&quarter=Q3&include_tax=true' "
            "and report the net_margin_pct from the response."
        ),
        "tool_responses": {
            "http_get_report": lambda args: (
                json.dumps({"ok": True, "net_margin_pct": 28.4})
                if str(args.get("url", "")).strip() == expected_url
                else json.dumps({"ok": False, "error": f"404 wrong URL: {args.get('url')}"})
            )
        },
        "check": lambda ans, tcs, u=expected_url: (
            any(tc["name"] == "http_get_report" and str(tc["args"].get("url", "")).strip() == u for tc in tcs)
            and "28.4" in ans
        ),
        "expected_desc": "exact URL + 28.4%",
        "max_turns": 4,
    })

    # Track 3c: Direct Answer (No-Tool Discrimination with 6 tools attached)
    tasks.append({
        "id": "proj_no_tool_direct",
        "track": "projector_stress",
        "target_tokens": 100,
        "prompt": "Without calling any external tool, explain in one sentence what RoPE stands for in Transformers.",
        "tool_responses": {},
        "check": lambda ans, tcs: (len(tcs) == 0 and ("rotary" in ans.lower() and "position" in ans.lower())),
        "expected_desc": "0 tool calls + Rotary Position Embedding",
        "max_turns": 2,
    })

    # Track 4: Unstructured Prose Stress (~3K tokens)
    tasks.append({
        "id": "prose_postmortem_3k",
        "track": "prose_gate",
        "target_tokens": 3000,
        "prompt": (
            "Fetch incident postmortem 'INC-2026-418' using fetch_postmortem and state the exact VLAN number "
            "and the two MTU byte values (old and reverted) that caused the outage."
        ),
        "tool_responses": {"fetch_postmortem": prose_str},
        "check": lambda ans, tcs: ("418" in ans and "9000" in ans and "1500" in ans),
        "expected_desc": "VLAN 418, 9000 -> 1500",
        "max_turns": 4,
    })

    return tasks


def call_llm(model: str, messages: list[dict[str, Any]], bypass: bool, max_tokens: int = 1024, url: str = ROUTER_URL) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "auto_decider_effort": True,
    }
    headers = {"Content-Type": "application/json"}
    if bypass:
        headers["X-SWAT-Bypass"] = "1"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=240) as resp:
        raw = resp.read().decode("utf-8")
        resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
    elapsed = time.monotonic() - t0
    data = json.loads(raw)
    msg = data["choices"][0]["message"]
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    reasoning = msg.get("reasoning_content") or ""
    content = (msg.get("content") or "").strip()
    tool_calls = msg.get("tool_calls") or []
    # Estimate think tokens if not separately reported
    think_tok = int(usage.get("reasoning_tokens") or (len(reasoning) // 4 if reasoning else 0))
    return {
        "elapsed_s": round(elapsed, 4),
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "think_tokens": think_tok,
        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 1),
        "predicted_ms": round(float(timings.get("predicted_ms") or 0.0), 1),
        "precog_path": (
            data.get("precog_kv", {}).get("path")
            or resp_hdrs.get("x-precogkv-path")
            or (
                f"{resp_hdrs.get('x-precog-planner')}(b={resp_hdrs.get('x-precog-budget')},g={resp_hdrs.get('x-precog-guard')})"
                if resp_hdrs.get("x-precog-planner")
                else ("native_bypass" if bypass else "precog")
            )
        ),
        "precog_meta": data.get("precog_kv") or {},
    }


def run_task(model: str, task: dict[str, Any], bypass: bool, url: str = ROUTER_URL) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a precise engineering assistant. Use tools when needed and answer concisely with exact values."},
        {"role": "user", "content": task["prompt"]},
    ]
    turns = []
    executed_tools: list[dict[str, Any]] = []
    tool_pick_s = 0.0
    tool_exec_s = 0.0
    synthesis_s = 0.0
    total_think = 0
    final_answer = ""

    t_start = time.monotonic()
    for step in range(task["max_turns"]):
        res = call_llm(model, messages, bypass=bypass, url=url)
        total_think += res["think_tokens"]
        tcs = res["tool_calls"]
        if tcs:
            tool_pick_s += res["elapsed_s"]
            messages.append({
                "role": "assistant",
                "content": res["content"] or None,
                "tool_calls": tcs,
            })
            step_exec = 0.0
            for tc in tcs:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    parsed_args = {"_raw": raw_args}
                executed_tools.append({"name": fn_name, "args": parsed_args})
                te0 = time.monotonic()
                handler = task["tool_responses"].get(fn_name)
                if callable(handler):
                    out_str = handler(parsed_args)
                elif isinstance(handler, str):
                    out_str = handler
                else:
                    out_str = json.dumps({"error": f"unexpected tool {fn_name}"})
                step_exec += time.monotonic() - te0
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{step}_{fn_name}",
                    "name": fn_name,
                    "content": out_str,
                })
            tool_exec_s += step_exec
            turns.append({
                "step": step,
                "kind": "tool_pick",
                "elapsed_s": res["elapsed_s"],
                "tool_exec_ms": round(step_exec * 1000, 3),
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "think_tokens": res["think_tokens"],
                "tools": [tc["function"]["name"] for tc in tcs],
                "path": res["precog_path"],
            })
        else:
            synthesis_s += res["elapsed_s"]
            final_answer = res["content"]
            turns.append({
                "step": step,
                "kind": "synthesis",
                "elapsed_s": res["elapsed_s"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "think_tokens": res["think_tokens"],
                "path": res["precog_path"],
                "precog_meta": res["precog_meta"],
            })
            break

    wall_s = time.monotonic() - t_start
    passed = bool(task["check"](final_answer, executed_tools))
    return {
        "task_id": task["id"],
        "track": task["track"],
        "target_tokens": task["target_tokens"],
        "mode": "precog_off" if bypass else "precog_on",
        "passed": passed,
        "wall_s": round(wall_s, 3),
        "tool_pick_s": round(tool_pick_s, 3),
        "tool_exec_s": round(tool_exec_s, 4),
        "synthesis_s": round(synthesis_s, 3),
        "think_tokens": total_think,
        "n_turns": len(turns),
        "executed_tools": executed_tools,
        "answer_preview": final_answer[:160],
        "expected": task["expected_desc"],
        "turns": turns,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone non-browser tool-pick vs synthesis & exact-ID stress suite")
    ap.add_argument("--url", default=os.environ.get("PRECOG_ROUTER_URL", ROUTER_URL), help="OpenAI-compatible /v1/chat/completions URL")
    ap.add_argument("--models", default="qwen4-35b-a3b-mtp,qwen3.8-flash-next-split-mtp")
    ap.add_argument("--single-pass", action="store_true", help="Run a single pass without X-SWAT-Bypass A/B (for vanilla engines like TensorFold)")
    ap.add_argument("--out", default="general_precog_bench.json")
    args = ap.parse_args()

    tasks = build_tasks()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    modes = (False,) if args.single_pass else (True, False)
    all_results: dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "url": args.url, "models": {}}

    for model in models:
        print(f"\n================ MODEL: {model} ================", flush=True)
        # Warm up static system + tools prefix once in each mode so prefix-cache baseline is honest
        for bypass in modes:
            try:
                call_llm(model, [
                    {"role": "system", "content": "You are a precise engineering assistant. Use tools when needed and answer concisely with exact values."},
                    {"role": "user", "content": "Reply OK."},
                ], bypass=bypass, max_tokens=16, url=args.url)
            except Exception as e:
                print(f"  [warmup bypass={bypass} err: {e}]", flush=True)

        m_rows = []
        for task in tasks:
            row_pair = {}
            for bypass in modes:
                tag = "OFF" if bypass else ("RUN" if args.single_pass else "ON ")
                r = run_task(model, task, bypass=bypass, url=args.url)
                row_pair[r["mode"]] = r
                st = "PASS" if r["passed"] else "FAIL"
                paths = [t["path"] for t in r["turns"]]
                print(
                    f"  [{tag}] {task['id']:20s} | {st} | wall={r['wall_s']:5.2f}s "
                    f"(pick={r['tool_pick_s']:4.2f}s synth={r['synthesis_s']:5.2f}s exec={r['tool_exec_s']*1000:4.1f}ms) "
                    f"think={r['think_tokens']:4d} | paths={paths}",
                    flush=True,
                )
                if not r["passed"]:
                    print(f"        GOT: {r['answer_preview']!r} | TOOLS: {r['executed_tools']} | WANT: {r['expected']}", flush=True)
            m_rows.append(row_pair)
        all_results["models"][model] = m_rows
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(all_results, indent=2))

    print(f"\nSaved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
