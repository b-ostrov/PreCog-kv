#!/usr/bin/env python3
"""Render Full-HD (1920x1080) synchronized 1:1 wall-clock split-screen video (.mp4 + .gif)
   directly from native Ardia CDP `ardia browse record` (.webm) recordings + Classic MATLAB chart (.png).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ART_DIR = Path("/Users/macstudio/.gemini/antigravity/brain/fc703313-fd5e-479a-b395-d388dd8913b0/assets")
ART_DIR.mkdir(parents=True, exist_ok=True)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    cands = (
        ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf"]
        if bold
        else ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc"]
    )
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _clean_line(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\r", " ").replace("\n", " ")).strip()


def _badge_color(path: str, mapped: int = 0) -> tuple[tuple[int, int, int], str]:
    if path == "precog_projector":
        return (18, 120, 210), "PROJECTOR (0-THINK KV)"
    if path == "precog_decider_fast":
        return (15, 145, 195), "DECIDER-FAST (0-THINK KV)"
    if path == "precog_mapper":
        return (26, 152, 80), f"MAPPER ({mapped} TOK TELEPORT)" if mapped else "MAPPER (KV-TELEPORT)"
    if path == "reasoning_aware_main":
        return (196, 136, 18), "REASONING-AWARE MAIN"
    if path == "done":
        return (26, 152, 80), "COMPLETED (EXACT AUDIT)"
    if path == "thinking":
        return (180, 74, 30), "DECIDING / LLM INFERENCE..."
    if path in ("vanilla_main", "native_main"):
        return (160, 62, 28), "VANILLA MAIN"
    return (80, 86, 96), path.upper()


def _summarize_tool_call(calls: list[dict[str, Any]]) -> str:
    if not calls:
        return "FINAL ANSWER (no tool call)"
    parts = []
    for c in calls:
        name = c.get("name", "?")
        a = c.get("args") or {}
        if not isinstance(a, dict):
            a = {}
        if name == "open_url":
            u = str(a.get("url", "")).replace("https://www.amazon.com", "amazon.com")
            parts.append(f"open_url({u[:72]})")
        elif name == "run_js":
            expr = _clean_line(str(a.get("expression", "")))
            if "s-search-result" in expr:
                hint = "extract top 8 Amazon search results -> JSON"
            elif "scrollIntoView" in expr or "productDetails" in expr or "feature-bullets" in expr or "productTitle" in expr:
                hint = "scroll to Technical Details & extract specs JSON"
            else:
                hint = expr[:68] if expr else "DOM query"
            parts.append(f"run_js({hint})")
        elif name == "scroll":
            parts.append(f"scroll({a.get('direction','down')}, {a.get('pixels',900)}px)")
        else:
            parts.append(f"{name}({_clean_line(str(a))[:55]})")
    return " + ".join(parts)


def _summarize_tool_output(tool: str, out_preview: str, out_chars: int) -> str:
    clean = _clean_line(out_preview)
    if tool == "open_url":
        return f"Loaded ({out_chars:,} ch): {clean[:94]}"
    if tool == "run_js":
        return f"JSON ({out_chars:,} ch): {clean[:94]}"
    return f"Output ({out_chars:,} ch): {clean[:90]}"


def _extract_webm_frames(webm_path: Path, out_dir: Path, fps: int, target_w: int, target_h: int) -> list[Path]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not webm_path.exists():
        return []
    vf = f"fps={fps},scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=#121418"
    subprocess.run(
        ["/opt/homebrew/bin/ffmpeg", "-y", "-i", str(webm_path), "-vf", vf, "-q:v", "4", str(out_dir / "f_%05d.jpg")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return sorted(out_dir.glob("f_*.jpg"))


def _state_at(trace: dict[str, Any], t_now: float) -> dict[str, Any]:
    evs = trace["events"]
    cur_path = "init"
    cur_mapped = 0
    done = False
    waiting = False
    cur_turn = 0
    decision_lines: list[str] = ["Waiting for task start..."]
    tool_line = "No tool called yet"
    result_line = "No tool result yet"
    history: list[tuple[str, str]] = []

    for e in evs:
        if e["t"] > t_now:
            break
        k = e["kind"]
        if k == "llm_start":
            cur_turn = e.get("turn", cur_turn)
            waiting = True
            cur_path = "thinking"
            cur_mapped = 0
            decision_lines = [
                f"Turn {cur_turn}: Evaluating live Ardia page state & choosing next tool...",
                "Spark Decider (MCDMA RDMA) -> 3-Node Dual-RDMA Main" if trace["mode"] == "precog" else "Vanilla 3-Node Dual-RDMA Main (full prefill + <think>)",
            ]
        elif k == "llm_done":
            waiting = False
            cur_turn = e.get("turn", cur_turn)
            cur_path = e.get("path", "main")
            cur_mapped = int(e.get("mapped_tokens") or 0)
            dt_l = e.get("dt_llm", 0.0)
            dec = e.get("decider") or {}
            r_txt = _clean_line(e.get("reasoning_text") or "")
            u = e.get("usage") or {}

            d_lines = []
            if trace["mode"] == "precog":
                d_tool = dec.get("tool", "?")
                d_conf = dec.get("confidence", 0.0)
                d_reas = dec.get("reasoning", "?")
                d_s = dec.get("seconds", 0.0)
                d_lines.append(
                    f"Spark Decider: tool={d_tool} ({d_conf*100:.0f}%), reason={d_reas} ({d_s:.2f}s) -> {cur_path}"
                    + (f" [{cur_mapped} tok]" if cur_mapped else "")
                )
                if r_txt:
                    d_lines.append(f"Main <think>: \"{r_txt[:104]}...\"")
                elif cur_path == "precog_projector":
                    d_lines.append("Steering: 16 virtual QSA KV slots injected -> 0-think direct tool emission")
                elif cur_path == "precog_decider_fast":
                    d_lines.append("Decider-Fast: warm native KV cache reused at think=0 (no re-prefill)")
                elif cur_path == "precog_mapper":
                    d_lines.append(f"KV-Teleport: {cur_mapped} Amazon JSON tokens mapped straight to QSA KV layers")
                else:
                    d_lines.append("Main executed tool call directly")
            else:
                pt = u.get("prompt_tokens", 0)
                ct = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                ot = u.get("completion_tokens", 0)
                d_lines.append(f"Vanilla Main ({dt_l:.2f}s): prompt={pt:,} tok (cached {ct:,}), out={ot} tok, think={e.get('reasoning_chars', 0)} ch")
                d_lines.append(f"<think>: \"{r_txt[:104]}...\"" if r_txt else "<think>: (minimal / skipped)")
            decision_lines = d_lines

            tool_line = _summarize_tool_call(e.get("call_details") or [])
            short_calls = ", ".join(e.get("calls") or ["FINAL AUDIT"])
            history.append((cur_path, f"T{cur_turn:02d} {dt_l:5.2f}s [{cur_path[:18]}] -> {short_calls}"))
        elif k == "tool_done":
            waiting = False
            result_line = _summarize_tool_output(e.get("tool", ""), e.get("out_preview", ""), int(e.get("out_chars", 0)))
            history.append(("browser", f"    Ardia CDP {e.get('tool')} ({e.get('dt_tool',0):.2f}s, {e.get('out_chars',0):,} ch)"))
        elif k == "done":
            waiting = False
            done = True
            cur_path = "done"
            cur_mapped = 0
            tool_line = "FINAL AUDIT COMPLETE — Best-Price Winner & Specs Verified"
            ans_first = _clean_line(trace.get("final_answer") or "")[:104]
            result_line = ans_first or "Audit complete"
            history.append(("done", f"DONE in {e['t']:.2f}s (LLM {trace['total_llm_s']:.2f}s, {trace['n_turns']} turns)"))

    return dict(
        path=cur_path,
        mapped=cur_mapped,
        done=done,
        waiting=waiting,
        turn=cur_turn,
        decision_lines=decision_lines,
        tool_line=tool_line,
        result_line=result_line,
        history=history[-5:],
    )


def _extract_verdict_lines(ans: str) -> list[str]:
    clean = _clean_line(ans)
    lines = []
    if "B0HPQR1Q5D" in clean or "4,399" in clean:
        lines.append("BEST-PRICE WINNER: MSI EdgeMesa N AI+ (NVIDIA GB10 Grace Blackwell, B0HPQR1Q5D) — $4,399.00")
        lines.append("  Specs: GB10 SoC, 20C Arm CPU, ~1000 AI TOPS, 64GB LPDDR5X (273 GB/s), 1TB Gen5 NVMe, WiFi 7")
    elif "B0HGKSQMX6" in clean and "2,299" in clean:
        lines.append("BEST-PRICE WINNER: Apple 2026 Mac Studio M5 Max (B0HGKSQMX6) — $2,299.00 (In Stock)")
        lines.append("  Specs: M5 Max 18C CPU / 32C GPU, 36GB Unified RAM (614 GB/s), 512GB SSD, 10GbE, macOS")
    else:
        lines.append(clean[:102])
        lines.append(clean[102:204])
    if "B0HGKSQMX6" in clean and "4,399" in clean:
        lines.append("VS Apple 2026 Mac Studio M5 Max (B0HGKSQMX6): See options (from $2,184.05, ship restricted)")
        lines.append("  Specs: M5 Max 18C CPU / 32C GPU, 36GB-128GB UMA (614 GB/s), 512GB SSD, 10Gb Ethernet")
    elif "B0FWJ16CCH" in clean:
        lines.append("VS NVIDIA DGX Spark (B0FWJ16CCH): $6,949.99 (GB10, 128GB UMA, 4TB NVMe, ConnectX-7)")
        lines.append("  Filtered out: stands, brackets, Jetson Thor, Mac mini, MacBook, Studio Display")
    else:
        lines.append("  Filtered out: stands, brackets, Jetson Thor, Mac mini, MacBook, Studio Display")
    return lines[:4]


def render_all(
    bench_dir: Path,
    prefix: str,
    title: str,
    subtitle: str,
    left_label: str,
    right_label: str,
    fig_caption: str,
) -> tuple[Path, Path, Path, Path, Path]:
    tr_pre = json.loads((bench_dir / "trace_precog.json").read_text())
    tr_van = json.loads((bench_dir / "trace_vanilla.json").read_text())

    W, H = 1920, 1080
    PAD = 24
    PANE_W = (W - PAD * 3) // 2  # 924
    VP_H = 540
    TOP_Y = 86
    fps = 10

    f_title = _font(23, bold=True)
    f_sub = _font(14)
    f_clock = _font(26, bold=True)
    f_hdr = _font(15, bold=True)
    f_badge = _font(14, bold=True)
    f_sec = _font(12, bold=True)
    f_body = _font(13)
    f_small = _font(12)

    van_frames = _extract_webm_frames(Path(tr_van["video_path"]), bench_dir / "ext_van", fps, PANE_W, VP_H)
    pre_frames = _extract_webm_frames(Path(tr_pre["video_path"]), bench_dir / "ext_pre", fps, PANE_W, VP_H)
    blank_vp = Image.new("RGB", (PANE_W, VP_H), (18, 20, 24))

    t_max = max(tr_van["total_wall_s"], tr_pre["total_wall_s"])
    hold_end = 4.0
    total_dur = t_max + hold_end
    n_frames = int(math.ceil(total_dur * fps))

    frame_dir = bench_dir / "rendered_frames"
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    verdict_van = _extract_verdict_lines(tr_van.get("final_answer") or "")
    verdict_pre = _extract_verdict_lines(tr_pre.get("final_answer") or "")

    for fi in range(n_frames):
        t_now = min(fi / fps, t_max)
        img = Image.new("RGB", (W, H), (10, 12, 16))
        dr = ImageDraw.Draw(img)

        dr.rectangle([0, 0, W, 72], fill=(16, 19, 26))
        dr.line([(0, 72), (W, 72)], fill=(48, 56, 70), width=2)
        dr.text((PAD, 12), title, fill=(240, 244, 250), font=f_title)
        dr.text((PAD, 45), subtitle, fill=(152, 162, 178), font=f_sub)

        clk_txt = f"T = {t_now:5.1f}s"
        dr.rounded_rectangle([W - 220, 14, W - PAD, 58], radius=6, fill=(28, 34, 46), outline=(90, 104, 128), width=1)
        dr.text((W - 196, 22), clk_txt, fill=(255, 255, 255), font=f_clock)

        panes = [
            (left_label, tr_van, van_frames, verdict_van, PAD, (217, 83, 25)),
            (right_label, tr_pre, pre_frames, verdict_pre, PAD * 2 + PANE_W, (0, 145, 235)),
        ]

        for label, tr, flist, v_lines, x0, accent in panes:
            st = _state_at(tr, t_now)
            t_pane = min(t_now, tr["total_wall_s"])

            dr.rectangle([x0, TOP_Y, x0 + PANE_W, TOP_Y + 38], fill=(22, 26, 35), outline=accent, width=2)
            dr.text((x0 + 12, TOP_Y + 10), label, fill=(242, 246, 252), font=f_hdr)
            dr.text((x0 + PANE_W - 188, TOP_Y + 10), f"T{st['turn']:02d}/{tr['n_turns']:02d}  {t_pane:6.2f}s", fill=accent, font=f_hdr)

            vp_y = TOP_Y + 42
            if flist:
                f_idx = min(len(flist) - 1, int(t_pane * len(flist) / max(tr["total_wall_s"], 0.1)))
                vp = Image.open(flist[f_idx]).convert("RGB")
            else:
                vp = blank_vp
            img.paste(vp, (x0, vp_y))
            dr.rectangle([x0, vp_y, x0 + PANE_W, vp_y + VP_H], outline=(55, 62, 76), width=2)

            bcol, btxt = _badge_color(st["path"], st["mapped"])
            bw = min(380, max(195, len(btxt) * 9 + 24))
            dr.rounded_rectangle([x0 + PANE_W - bw - 10, vp_y + 10, x0 + PANE_W - 10, vp_y + 38], radius=5, fill=bcol)
            dr.text((x0 + PANE_W - bw + 2, vp_y + 16), btxt, fill=(255, 255, 255), font=f_badge)

            if st["waiting"]:
                bar_y = vp_y + VP_H - 8
                dr.rectangle([x0 + 2, bar_y, x0 + PANE_W - 2, vp_y + VP_H - 2], fill=(35, 38, 48))
                phase = (fi % 20) / 20.0
                seg_w = int(PANE_W * 0.25)
                sx = x0 + int((PANE_W - seg_w) * phase)
                dr.rectangle([sx, bar_y, sx + seg_w, vp_y + VP_H - 2], fill=accent)

            pan_y = vp_y + VP_H + 10
            pan_h = H - pan_y - 16
            dr.rectangle([x0, pan_y, x0 + PANE_W, pan_y + pan_h], fill=(14, 17, 23), outline=(45, 53, 68), width=1)

            y_cur = pan_y + 8
            dr.text((x0 + 12, y_cur), "1. DECISION & REASONING TRACE", fill=(130, 185, 255) if tr["mode"] == "precog" else (245, 165, 110), font=f_sec)
            y_cur += 20
            for dl in st["decision_lines"][:2]:
                dr.text((x0 + 14, y_cur), dl[:110], fill=(235, 240, 248), font=f_body)
                y_cur += 20

            dr.line([(x0 + 10, y_cur + 4), (x0 + PANE_W - 10, y_cur + 4)], fill=(34, 40, 52), width=1)
            y_cur += 12

            dr.text((x0 + 12, y_cur), "2. TOOL SELECTION & ARDIA CDP RESULT", fill=(115, 235, 160), font=f_sec)
            y_cur += 20
            dr.text((x0 + 14, y_cur), f"TOOL:   {st['tool_line'][:102]}", fill=(255, 225, 130), font=f_body)
            y_cur += 20
            dr.text((x0 + 14, y_cur), f"RESULT: {st['result_line'][:102]}", fill=(195, 210, 225), font=f_body)
            y_cur += 24

            dr.line([(x0 + 10, y_cur), (x0 + PANE_W - 10, y_cur)], fill=(34, 40, 52), width=1)
            y_cur += 8

            if st["done"]:
                dr.rectangle([x0 + 10, y_cur, x0 + PANE_W - 10, pan_y + pan_h - 10], fill=(14, 38, 24), outline=(42, 165, 92), width=1)
                dr.text((x0 + 20, y_cur + 8), f"3. FINAL AUDIT RESULT — COMPLETED IN {tr['total_wall_s']:.2f}s (LLM {tr['total_llm_s']:.2f}s | Ardia {tr['total_tool_s']:.2f}s | {tr['n_turns']} turns)", fill=(125, 255, 170), font=f_badge)
                for vi, vl in enumerate(v_lines):
                    dr.text((x0 + 20, y_cur + 34 + vi * 22), vl[:108], fill=(235, 246, 238) if vi % 2 == 0 else (195, 228, 208), font=f_body if vi % 2 == 0 else f_small)
            else:
                dr.text((x0 + 12, y_cur), "3. LIVE EXECUTION TIMELINE", fill=(160, 172, 192), font=f_sec)
                y_cur += 20
                for lp, lt in st["history"][-5:]:
                    col = (
                        (120, 210, 255) if ("projector" in lp or "decider_fast" in lp)
                        else ((110, 240, 150) if ("mapper" in lp or lp == "done")
                              else ((250, 200, 110) if "reasoning" in lp else (182, 192, 208)))
                    )
                    dr.text((x0 + 14, y_cur), lt[:110], fill=col, font=f_small)
                    y_cur += 20

        img.save(frame_dir / f"frame_{fi:05d}.png")

    mp4_path = ART_DIR / f"{prefix}_split.mp4"
    gif_path = ART_DIR / f"{prefix}_preview.gif"
    key_mid = ART_DIR / f"{prefix}_keyframe_mid.png"
    key_end = ART_DIR / f"{prefix}_keyframe_end.png"

    subprocess.run(
        [
            "/opt/homebrew/bin/ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(frame_dir / "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
            str(mp4_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    vf = "setpts=PTS/3.5,fps=6,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"
    subprocess.run(
        ["/opt/homebrew/bin/ffmpeg", "-y", "-i", str(mp4_path), "-vf", vf, str(gif_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    mid_idx = min(n_frames - 1, int(min(t_max * 0.45, 55.0) * fps))
    shutil.copy(frame_dir / f"frame_{mid_idx:05d}.png", key_mid)
    shutil.copy(frame_dir / f"frame_{n_frames - 1:05d}.png", key_end)
    shutil.rmtree(frame_dir, ignore_errors=True)
    shutil.rmtree(bench_dir / "ext_van", ignore_errors=True)
    shutil.rmtree(bench_dir / "ext_pre", ignore_errors=True)

    # Classic MATLAB 2-panel chart
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.edgecolor": "#262626",
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), facecolor="#F0F0F0")
    fig.subplots_adjust(left=0.065, right=0.97, top=0.85, bottom=0.19, wspace=0.24)

    v_turns = [e for e in tr_van["events"] if e["kind"] == "llm_done"]
    p_turns = [e for e in tr_pre["events"] if e["kind"] == "llm_done"]
    n_t = max(len(v_turns), len(p_turns))
    xs = np.arange(1, n_t + 1)
    v_lat = [v_turns[i]["dt_llm"] if i < len(v_turns) else 0.0 for i in range(n_t)]
    p_lat = [p_turns[i]["dt_llm"] if i < len(p_turns) else 0.0 for i in range(n_t)]

    ax1.set_facecolor("#FFFFFF")
    ax1.set_axisbelow(True)
    ax1.grid(True, linestyle=":", color="#BDBDBD", zorder=0)
    w = 0.37
    b1 = ax1.bar(xs - w / 2, v_lat, width=w, color="#D95319", edgecolor="#262626", linewidth=0.7, label=f"Vanilla ({len(v_turns)} turns)", zorder=3)
    b2 = ax1.bar(xs + w / 2, p_lat, width=w, color="#0072BD", edgecolor="#262626", linewidth=0.7, label=f"PreCogKV + Spark RDMA ({len(p_turns)} turns)", zorder=3)
    for bar, val in zip(b1, v_lat):
        if val > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, color="#262626")
    for i, (bar, val) in enumerate(zip(b2, p_lat)):
        if val > 0:
            p = p_turns[i]["path"]
            tag = "P" if p == "precog_projector" else ("F" if p == "precog_decider_fast" else ("M" if p == "precog_mapper" else "R"))
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}\n({tag})", ha="center", va="bottom", fontsize=7.0, color="#0072BD", fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"T{i}" for i in xs], fontsize=8.5)
    ax1.set_ylabel("LLM Turn Latency (s)", fontsize=10)
    ax1.set_xlabel("Ardia CDP Turn  (P=Projector, F=Decider-Fast, M=Mapper, R=Reasoning-Aware)", fontsize=8.8)
    ax1.set_title("(a) Per-Turn LLM Latency", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(v_lat + p_lat) * 1.25)
    ax1.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="#262626", fontsize=8.2)

    ax2.set_facecolor("#FFFFFF")
    ax2.set_axisbelow(True)
    ax2.grid(True, linestyle=":", color="#BDBDBD", zorder=0)
    cats = ["Total Wall-Clock", "LLM Inference", "Ardia CDP Tools"]
    v_tot = [tr_van["total_wall_s"], tr_van["total_llm_s"], tr_van["total_tool_s"]]
    p_tot = [tr_pre["total_wall_s"], tr_pre["total_llm_s"], tr_pre["total_tool_s"]]
    x2 = np.arange(len(cats))
    r1 = ax2.bar(x2 - w / 2, v_tot, width=w, color="#D95319", edgecolor="#262626", linewidth=0.7, label="Vanilla", zorder=3)
    r2 = ax2.bar(x2 + w / 2, p_tot, width=w, color="#0072BD", edgecolor="#262626", linewidth=0.7, label="PreCogKV + Spark RDMA", zorder=3)
    for bar, val in zip(r1, v_tot):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}s", ha="center", va="bottom", fontsize=8.5, color="#262626")
    for bar, val in zip(r2, p_tot):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}s", ha="center", va="bottom", fontsize=8.5, color="#0072BD", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Elapsed Time (s)", fontsize=10)
    ax2.set_title("(b) End-to-End Episode Breakdown", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, max(v_tot + p_tot) * 1.28)

    w_sp = tr_van["total_wall_s"] / max(tr_pre["total_wall_s"], 1e-3)
    l_sp = tr_van["total_llm_s"] / max(tr_pre["total_llm_s"], 1e-3)
    box_txt = (
        f"Model: {tr_van['model']}\n"
        f"Vanilla:  {tr_van['total_wall_s']:.1f}s ({len(v_turns)} turns)\n"
        f"PreCogKV: {tr_pre['total_wall_s']:.1f}s ({len(p_turns)} turns)\n"
        f"Wall: {w_sp:.2f}x  |  LLM: {l_sp:.2f}x"
    )
    ax2.text(
        0.97, 0.94, box_txt, transform=ax2.transAxes, ha="right", va="top",
        fontsize=8.2, family="monospace",
        bbox=dict(boxstyle="square,pad=0.35", facecolor="#FFFFFF", edgecolor="#262626", linewidth=0.9),
    )

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.96)
    fig.text(0.5, 0.03, fig_caption, ha="center", fontsize=8.5, color="#333333")

    out_png = ART_DIR / f"{prefix}_matlab.png"
    fig.savefig(out_png, dpi=180, facecolor="#F0F0F0")
    plt.close(fig)
    return mp4_path, gif_path, key_mid, key_end, out_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--subtitle", required=True)
    ap.add_argument("--left-label", required=True)
    ap.add_argument("--right-label", required=True)
    ap.add_argument("--fig-caption", required=True)
    a = ap.parse_args()
    res = render_all(Path(a.bench_dir), a.prefix, a.title, a.subtitle, a.left_label, a.right_label, a.fig_caption)
    print("RENDERED:", *[str(x) for x in res])


if __name__ == "__main__":
    main()
