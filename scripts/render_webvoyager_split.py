#!/usr/bin/env python3
"""Render Full 5-Task Official WebVoyager Synchronized Split-View Race (<=30s Full-HD MP4 + <=30s GIF)
directly from `bench_webvoyager_split.py` native Ardia CDP `.webm` recordings + turn telemetry.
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


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\r", " ").replace("\n", " ")).strip()


def _wrap(txt: str, width: int = 104, max_lines: int = 2) -> list[str]:
    clean = _clean(txt)
    if not clean:
        return []
    out, cur = [], ""
    for w in clean.split(" "):
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            out.append(cur)
            cur = w
            if len(out) >= max_lines:
                break
    if cur and len(out) < max_lines:
        out.append(cur)
    return out[:max_lines]


def _badge_color(path: str, mapped: int = 0) -> tuple[tuple[int, int, int], str]:
    if path == "precog_projector":
        return (18, 120, 210), "PROJECTOR (0-THINK KV)"
    if path == "precog_decider_fast":
        return (15, 145, 195), "SPARK DECIDER-FAST (0-THINK)"
    if path in ("precog_mapper", "precog_mapper_spark"):
        lbl = "SPARK CUDA KV-TELEPORT" if path == "precog_mapper_spark" else "MAPPER KV-TELEPORT"
        return (26, 152, 80), f"{lbl} ({mapped}T)" if mapped else lbl
    if path == "reasoning_aware_main":
        return (196, 136, 18), "SPARK-GATED REASONING"
    if path == "done":
        return (26, 152, 80), "ALL 5 TASKS COMPLETE"
    if path == "thinking":
        return (180, 74, 30), "STREAMING INFERENCE..."
    if path in ("vanilla_main", "native_main", "vanilla"):
        return (160, 62, 28), "VANILLA MAIN"
    return (80, 86, 96), path.upper()


def _summarize_tool(calls: list[dict[str, Any]]) -> str:
    if not calls:
        return "FINAL TASK ANSWER (no tool call)"
    parts = []
    for c in calls:
        name = c.get("name", "?")
        a = c.get("args") or {}
        if not isinstance(a, dict):
            a = {}
        if name == "browser_open":
            u = str(a.get("url", "")).replace("https://www.", "").replace("https://", "")
            parts.append(f"open({u[:54]})")
        elif name == "browser_click":
            parts.append(f"click({a.get('ref', '?')})")
        elif name == "browser_fill":
            parts.append(f"fill({a.get('ref', '?')}, {str(a.get('value', ''))[:28]!r})")
        elif name == "browser_select":
            parts.append(f"select({a.get('ref', '?')}, {str(a.get('option', ''))[:24]!r})")
        elif name == "browser_read":
            parts.append(f"read({a.get('selector', '')[:24]})")
        else:
            parts.append(f"{name}({_clean(str(a))[:36]})")
    return " + ".join(parts)


def _extract_video_frames(webm_path: Path, out_dir: Path, sample_fps: float, target_w: int, target_h: int) -> list[Path]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not webm_path.exists() or webm_path.stat().st_size < 1000:
        return []
    vf = f"fps={sample_fps:.3f},scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=#121418"
    subprocess.run(
        ["/opt/homebrew/bin/ffmpeg", "-y", "-i", str(webm_path), "-vf", vf, "-q:v", "4", str(out_dir / "f_%05d.jpg")],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return sorted(out_dir.glob("f_*.jpg"))


def _build_side_timeline(rows: list[dict[str, Any]], side: str, ext_root: Path, sample_fps: float, vp_w: int, vp_h: int) -> dict[str, Any]:
    """Flatten 5 tasks sequentially into one continuous timeline [0 .. total_wall_s]."""
    segments: list[dict[str, Any]] = []
    t_off = 0.0
    total_llm = 0.0
    total_brw = 0.0
    total_think = 0
    total_turns = 0
    total_ok = 0

    for idx, row in enumerate(rows):
        tr = row[side]
        dur = max(0.5, float(tr.get("wall_s") or 0.5))
        frames = _extract_video_frames(Path(tr["video_path"]), ext_root / f"{side}_t{idx}", sample_fps, vp_w, vp_h)
        segments.append({
            "idx": idx,
            "task_id": row["task_id"],
            "short": row.get("short") or row["task_id"].split("--")[0],
            "ques": tr.get("ques") or "",
            "t0": t_off,
            "t1": t_off + dur,
            "dur": dur,
            "trace": tr,
            "frames": frames,
            "ok": bool(tr.get("heuristic_ok")),
        })
        t_off += dur
        total_llm += float(tr.get("llm_s") or 0.0)
        total_brw += float(tr.get("browser_s") or 0.0)
        total_think += int(tr.get("think_chars") or 0)
        total_turns += int(tr.get("turns") or 0)
        total_ok += int(bool(tr.get("heuristic_ok")))

    return {
        "side": side,
        "segments": segments,
        "total_wall_s": round(t_off, 2),
        "total_llm_s": round(total_llm, 2),
        "total_browser_s": round(total_brw, 2),
        "total_think_chars": total_think,
        "total_turns": total_turns,
        "total_ok": total_ok,
        "n_tasks": len(segments),
    }


def _state_at_multi(tl: dict[str, Any], t_now: float) -> dict[str, Any]:
    segs = tl["segments"]
    side = tl["side"]
    all_done = t_now >= tl["total_wall_s"]

    # Determine active segment & per-task statuses
    active_seg = segs[-1]
    cum_llm = 0.0
    cum_think = 0
    passed_so_far = 0
    done_tasks = 0
    task_pills: list[tuple[str, str, str]] = []  # (label, state: pass|fail|active|pending, dur_str)
    completed_summary: list[tuple[bool, str]] = []

    for seg in segs:
        tr = seg["trace"]
        if all_done or t_now >= seg["t1"] - 1e-3:
            is_gate = tr.get("outcome") == "captcha_blocked"
            state = "pass" if seg["ok"] else ("gate" if is_gate else "fail")
            task_pills.append((seg["short"], state, f"{seg['dur']:.0f}s"))
            cum_llm += float(tr.get("llm_s") or 0.0)
            cum_think += int(tr.get("think_chars") or 0)
            passed_so_far += int(seg["ok"])
            done_tasks += 1
            ans_s = _clean(tr.get("final_answer") or "")[:66]
            if is_gate:
                mark = "GATE"
                ans_s = "Amazon anti-bot checkpoint (stopped cleanly on both sides)"
            else:
                mark = "PASS" if seg["ok"] else "FAIL"
            completed_summary.append((seg["ok"], f"[{mark}] {seg['task_id']:14s} {seg['dur']:4.1f}s (LLM {tr['llm_s']:4.1f}s, {tr['turns']}t): {ans_s}"))
        elif t_now >= seg["t0"]:
            active_seg = seg
            task_pills.append((seg["short"], "active", f"{t_now - seg['t0']:.0f}s"))
        else:
            task_pills.append((seg["short"], "pending", ""))

    # Local time inside active segment
    t_loc = max(0.0, min(active_seg["dur"], t_now - active_seg["t0"]))
    tr = active_seg["trace"]
    evs = tr.get("events") or []
    done_by_turn = {int(e.get("turn", 0)): e for e in evs if e.get("kind") == "llm_done"}

    cur_path = "done" if all_done else "init"
    cur_mapped = 0
    waiting = False
    cur_turn = 0
    cur_tps = 0.0
    cur_turn_s = 0.0
    cur_dec_ms = 0.0
    seg_llm = 0.0
    seg_think = 0
    stream_lines: list[str] = [f"Starting {active_seg['task_id']}..."]
    tool_line = "Initializing browser..."
    result_line = "Opening starting URL..."
    history: list[tuple[str, str]] = []

    if not all_done:
        for e in evs:
            if e["t"] > t_loc:
                break
            k = e["kind"]
            if k == "llm_start":
                cur_turn = int(e.get("turn", cur_turn))
                waiting = True
                nxt = done_by_turn.get(cur_turn)
                if nxt is not None:
                    dt_tot = max(0.05, float(nxt["t"]) - float(e["t"]))
                    frac = max(0.0, min(1.0, (t_loc - float(e["t"])) / dt_tot))
                    cur_path = nxt.get("path", "thinking") if frac > 0.15 else "thinking"
                    cur_mapped = int(nxt.get("mapped_tokens") or 0) if frac > 0.2 else 0
                    cur_tps = float(nxt.get("decode_tps") or 0.0)
                    dec = nxt.get("decider") or {}
                    cur_dec_ms = float(dec.get("seconds", 0.0)) * 1000.0 if side == "precog" else 0.0
                    cur_turn_s = t_loc - float(e["t"])
                    r_txt = _clean(nxt.get("reasoning_text") or "")
                    c_txt = _clean(nxt.get("content_preview") or "")
                    call_txt = _summarize_tool(nxt.get("call_details") or [])
                    if r_txt:
                        show_n = max(14, int(len(r_txt) * min(1.0, frac * 1.15)))
                        stream_lines = _wrap(f"<think> {r_txt[:show_n]}" + (" ▌" if frac < 0.95 else " </think>"), 104, 2)
                    elif side == "precog":
                        d_reas = dec.get("reasoning", "none")
                        stream_lines = [
                            f"Spark 4B Gatekeeper ({cur_dec_ms:.0f}ms): reasoning={d_reas} -> 0-THINK direct ({cur_tps:.0f} tok/s)",
                            (f"Emitting: {call_txt[:92]} ▌" if nxt.get("calls") else (c_txt[:max(12, int(len(c_txt) * frac))] + " ▌")),
                        ]
                    else:
                        stream_lines = [
                            f"Vanilla Main streaming ({cur_tps:.0f} tok/s)...",
                            (c_txt[:max(12, int(len(c_txt) * frac))] + " ▌") if c_txt else f"Preparing: {call_txt[:90]} ▌",
                        ]
                    if frac > 0.65:
                        tool_line = call_txt
                else:
                    cur_path = "thinking"
                    stream_lines = [f"{active_seg['task_id']} Turn {cur_turn}: Evaluating page..."]
            elif k == "llm_done":
                waiting = False
                cur_turn = int(e.get("turn", cur_turn))
                cur_path = e.get("path", "main")
                cur_mapped = int(e.get("mapped_tokens") or 0)
                dt_l = float(e.get("dt_llm", 0.0))
                seg_llm += dt_l
                cur_turn_s = dt_l
                cur_tps = float(e.get("decode_tps") or 0.0)
                dec = e.get("decider") or {}
                cur_dec_ms = float(dec.get("seconds", 0.0)) * 1000.0 if side == "precog" else 0.0
                r_txt = _clean(e.get("reasoning_text") or "")
                seg_think += int(e.get("reasoning_chars") or len(r_txt))
                if r_txt:
                    stream_lines = _wrap(f"<think> {r_txt[:200]} </think>", 104, 2)
                elif side == "precog":
                    stream_lines = [f"Spark Gatekeeper ({cur_dec_ms:.0f}ms): 0-THINK direct in {dt_l:.2f}s ({cur_tps:.0f} tok/s)"]
                else:
                    stream_lines = [f"Vanilla Main ({dt_l:.2f}s, {cur_tps:.0f} tok/s): direct emission"]
                tool_line = _summarize_tool(e.get("call_details") or [])
                short_c = ", ".join(e.get("calls") or ["ANSWER"])
                history.append((cur_path, f"[{active_seg['short']}] T{cur_turn:02d} {dt_l:4.2f}s {cur_tps:4.0f}t/s [{cur_path[:16]}] -> {short_c}"))
            elif k == "tool_done":
                waiting = False
                result_line = f"{e.get('tool')} ({e.get('dt_tool', 0):.2f}s, {e.get('out_chars', 0):,} ch): {_clean(e.get('out_preview') or '')[:76]}"
            elif k == "done":
                waiting = False
                tool_line = f"{active_seg['task_id']} COMPLETE ({'PASS' if active_seg['ok'] else 'FAIL'})"
                result_line = _clean(e.get("answer") or "")[:100]
        cum_llm += seg_llm + (cur_turn_s if waiting else 0.0)
        cum_think += seg_think
    else:
        # Grab last turn tps/dec_ms for final HUD
        all_llm_evs = [e for s in segs for e in s["trace"].get("events", []) if e.get("kind") == "llm_done"]
        tps_vals = [float(e.get("decode_tps") or 0.0) for e in all_llm_evs if float(e.get("decode_tps") or 0.0) > 0]
        cur_tps = round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else 0.0
        dec_vals = [float((e.get("decider") or {}).get("seconds", 0.0)) * 1000.0 for e in all_llm_evs if (e.get("decider") or {}).get("seconds")]
        cur_dec_ms = round(sum(dec_vals) / len(dec_vals), 0) if (side == "precog" and dec_vals) else 0.0
        stream_lines = [
            f"FULL 5-TASK WEBVOYAGER RACE COMPLETE: {tl['total_ok']}/5 PASSED in {tl['total_wall_s']:.1f}s!",
            f"Total LLM: {tl['total_llm_s']:.1f}s | Browser: {tl['total_browser_s']:.1f}s | Turns: {tl['total_turns']} | <think>: {tl['total_think_chars']:,} ch",
        ]
        tool_line = f"Score: {tl['total_ok']}/5 OK  |  Avg Decode: {cur_tps:.1f} tok/s  |  Total Turns: {tl['total_turns']}"
        result_line = "All 5 live WebVoyager tasks (GitHub, ArXiv, HuggingFace, Apple, Amazon) finished."

    # Pick video frame from active segment
    flist = active_seg["frames"]
    frame_path: Path | None = None
    if flist:
        f_idx = min(len(flist) - 1, int(t_loc * len(flist) / max(active_seg["dur"], 0.1)))
        frame_path = flist[f_idx]

    return {
        "all_done": all_done,
        "active_seg": active_seg,
        "frame_path": frame_path,
        "task_pills": task_pills,
        "path": cur_path,
        "mapped": cur_mapped,
        "waiting": waiting,
        "turn": cur_turn,
        "tps": cur_tps,
        "turn_s": cur_turn_s,
        "dec_ms": cur_dec_ms,
        "cum_llm_s": cum_llm,
        "cum_think_ch": cum_think,
        "passed_so_far": passed_so_far,
        "done_tasks": done_tasks,
        "stream_lines": stream_lines,
        "tool_line": tool_line,
        "result_line": result_line,
        "history": history[-3:],
        "completed_summary": completed_summary[-5:],
    }


def render_webvoyager_race(
    ver_dir: Path,
    prefix: str,
    title: str,
    subtitle: str,
    left_label: str,
    right_label: str,
    target_seconds: float = 28.0,
) -> tuple[Path, Path, Path, Path]:
    manifest = json.loads((ver_dir / "manifest.json").read_text())
    rows = manifest["rows"]

    W, H = 1920, 1080
    PAD = 24
    PANE_W = (W - PAD * 3) // 2  # 924
    VP_H = 492
    TOP_Y = 82

    f_title = _font(23, bold=True)
    f_sub = _font(14)
    f_clock = _font(24, bold=True)
    f_hdr = _font(15, bold=True)
    f_pill = _font(12, bold=True)
    f_badge = _font(13, bold=True)
    f_sec = _font(12, bold=True)
    f_body = _font(13)
    f_small = _font(12)

    out_fps = 18
    hold_end_out_s = 3.2
    race_out_s = max(10.0, target_seconds - hold_end_out_s)

    # First compute total wall durations to choose clean extraction fps (matches output sampling rate!)
    raw_van_wall = sum(max(0.5, float(r["vanilla"]["wall_s"])) for r in rows)
    raw_pre_wall = sum(max(0.5, float(r["precog"]["wall_s"])) for r in rows)
    t_max = max(raw_van_wall, raw_pre_wall)
    speed_x = round(t_max / race_out_s, 2)
    sample_fps = max(1.5, min(8.0, out_fps / max(speed_x, 1.0) * 1.35))

    ext_root = ver_dir / "ext_frames"
    tl_van = _build_side_timeline(rows, "vanilla", ext_root, sample_fps, PANE_W, VP_H)
    tl_pre = _build_side_timeline(rows, "precog", ext_root, sample_fps, PANE_W, VP_H)
    t_max = max(tl_van["total_wall_s"], tl_pre["total_wall_s"])
    speed_x = round(t_max / race_out_s, 2)

    blank_vp = Image.new("RGB", (PANE_W, VP_H), (18, 20, 24))
    frame_dir = ver_dir / "rendered_race_frames"
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    n_race_frames = int(round(race_out_s * out_fps))
    n_hold_frames = int(round(hold_end_out_s * out_fps))
    n_total = n_race_frames + n_hold_frames

    wall_spd = tl_van["total_wall_s"] / max(tl_pre["total_wall_s"], 0.1)
    llm_spd = tl_van["total_llm_s"] / max(tl_pre["total_llm_s"], 0.1)
    thk_red = tl_van["total_think_chars"] / max(tl_pre["total_think_chars"], 1)

    for fi in range(n_total):
        t_now = t_max if fi >= n_race_frames else min(t_max, (fi / max(1, n_race_frames - 1)) * t_max)
        img = Image.new("RGB", (W, H), (10, 12, 16))
        dr = ImageDraw.Draw(img)

        # Header
        dr.rectangle([0, 0, W, 72], fill=(16, 19, 26))
        dr.line([(0, 72), (W, 72)], fill=(48, 56, 70), width=2)
        dr.text((PAD, 11), title, fill=(240, 244, 250), font=f_title)
        dr.text((PAD, 44), f"{subtitle}  |  Playback: {speed_x:.1f}x ({target_seconds:.0f}s race)", fill=(152, 162, 178), font=f_sub)

        # Synchronized 1:1 race clock
        clk_txt = f"RACE {t_now:5.1f}s"
        dr.rounded_rectangle([W - 245, 14, W - PAD, 58], radius=6, fill=(28, 34, 46), outline=(90, 104, 128), width=1)
        dr.text((W - 228, 22), clk_txt, fill=(255, 255, 255), font=f_clock)

        # Dynamic winner banner once either side finishes all 5 tasks (positioned cleanly with zero title overlap)
        if t_now >= min(tl_pre["total_wall_s"], tl_van["total_wall_s"]):
            if tl_pre["total_ok"] > tl_van["total_ok"] or (tl_pre["total_ok"] == tl_van["total_ok"] and tl_pre["total_llm_s"] <= tl_van["total_llm_s"]):
                win_txt = f"PRECOG WINS! {tl_pre['total_ok']}/5 vs {tl_van['total_ok']}/5 | {llm_spd:.2f}x LLM | -{thk_red:.1f}x THINK"
                dr.rounded_rectangle([W - 815, 16, W - 258, 56], radius=6, fill=(20, 118, 64), outline=(105, 240, 155), width=2)
                dr.text((W - 800, 27), win_txt, fill=(255, 255, 255), font=f_badge)

        panes = [
            (left_label, tl_van, PAD, (217, 83, 25)),
            (right_label, tl_pre, PAD * 2 + PANE_W, (0, 145, 235)),
        ]

        for label, tl, x0, accent in panes:
            st = _state_at_multi(tl, t_now)
            t_pane = min(t_now, tl["total_wall_s"])

            # Pane title bar
            dr.rectangle([x0, TOP_Y, x0 + PANE_W, TOP_Y + 34], fill=(22, 26, 35), outline=accent, width=2)
            dr.text((x0 + 12, TOP_Y + 8), label, fill=(242, 246, 252), font=f_hdr)
            r_stat = (
                f"DONE {tl['total_ok']}/5  {t_pane:5.1f}s"
                if st["all_done"]
                else f"TASK {st['active_seg']['idx'] + 1}/5  {t_pane:5.1f}s"
            )
            dr.text((x0 + PANE_W - 210, TOP_Y + 8), r_stat, fill=(105, 245, 155) if st["all_done"] else accent, font=f_hdr)

            # 5-Task Live Progress Pills Strip
            pill_y = TOP_Y + 38
            gap = 6
            pw = (PANE_W - gap * 4) // 5
            for pi, (pname, pstate, pdur) in enumerate(st["task_pills"]):
                px = x0 + pi * (pw + gap)
                if pstate == "pass":
                    bg, fg, brd = (18, 86, 48), (155, 255, 185), (56, 195, 112)
                    ptxt = f"{pi+1}.{pname} ✓ {pdur}"
                elif pstate == "gate":
                    bg, fg, brd = (78, 62, 20), (255, 224, 130), (195, 152, 48)
                    ptxt = f"{pi+1}.{pname} GATE"
                elif pstate == "fail":
                    bg, fg, brd = (96, 28, 28), (255, 175, 175), (205, 72, 72)
                    ptxt = f"{pi+1}.{pname} ✗ {pdur}"
                elif pstate == "active":
                    bg, fg, brd = (26, 44, 72) if tl["side"] == "precog" else (78, 38, 20), (255, 255, 255), accent
                    ptxt = f"▸{pi+1}.{pname} {pdur}"
                else:
                    bg, fg, brd = (20, 23, 30), (110, 120, 136), (44, 50, 62)
                    ptxt = f"{pi+1}.{pname}"
                dr.rounded_rectangle([px, pill_y, px + pw, pill_y + 26], radius=4, fill=bg, outline=brd, width=1)
                dr.text((px + 8, pill_y + 6), ptxt[:21], fill=fg, font=f_pill)

            # Live Ardia Browser Viewport
            vp_y = pill_y + 30
            if st["frame_path"] is not None:
                vp = Image.open(st["frame_path"]).convert("RGB")
            else:
                vp = blank_vp
            img.paste(vp, (x0, vp_y))
            dr.rectangle([x0, vp_y, x0 + PANE_W, vp_y + VP_H], outline=(42, 185, 102) if st["all_done"] else (55, 62, 76), width=3 if st["all_done"] else 2)

            # Active task tag (top-left of viewport)
            seg = st["active_seg"]
            t_tag = f"TASK {seg['idx']+1}/5: {seg['task_id']}"
            dr.rounded_rectangle([x0 + 10, vp_y + 10, x0 + 245, vp_y + 36], radius=4, fill=(14, 18, 26), outline=(85, 96, 118), width=1)
            dr.text((x0 + 20, vp_y + 16), t_tag, fill=(235, 240, 248), font=f_pill)

            # Active PreCogKV path badge (top-right of viewport)
            bcol, btxt = _badge_color(st["path"], st["mapped"])
            bw = min(380, max(190, len(btxt) * 8 + 26))
            dr.rounded_rectangle([x0 + PANE_W - bw - 10, vp_y + 10, x0 + PANE_W - 10, vp_y + 36], radius=4, fill=bcol)
            dr.text((x0 + PANE_W - bw + 2, vp_y + 16), btxt, fill=(255, 255, 255), font=f_badge)

            # Finish-ahead overlay banner
            if st["all_done"] and t_now < t_max:
                ahead = t_now - tl["total_wall_s"]
                ov = f"FINISHED ALL 5 TASKS IN {tl['total_wall_s']:.1f}s (+{ahead:.1f}s AHEAD!)"
                dr.rounded_rectangle([x0 + 14, vp_y + 44, x0 + 505, vp_y + 74], radius=5, fill=(16, 98, 54), outline=(120, 250, 170), width=1)
                dr.text((x0 + 24, vp_y + 52), ov, fill=(255, 255, 255), font=f_badge)

            if st["waiting"]:
                bar_y = vp_y + VP_H - 7
                dr.rectangle([x0 + 2, bar_y, x0 + PANE_W - 2, vp_y + VP_H - 2], fill=(35, 38, 48))
                phase = (fi % 18) / 18.0
                seg_w = int(PANE_W * 0.25)
                sx = x0 + int((PANE_W - seg_w) * phase)
                dr.rectangle([sx, bar_y, sx + seg_w, vp_y + VP_H - 2], fill=accent)

            # Live Telemetry HUD Bar
            hud_y = vp_y + VP_H + 6
            dr.rectangle([x0, hud_y, x0 + PANE_W, hud_y + 28], fill=(20, 25, 34), outline=(52, 62, 78), width=1)
            tps_str = f"{st['tps']:5.1f} tok/s" if st["tps"] > 0 else "   -- tok/s"
            dec_str = f"Spark:{st['dec_ms']:3.0f}ms" if tl["side"] == "precog" else "Spark: OFF"
            dr.text((x0 + 12, hud_y + 7), f"SPEED: {tps_str}", fill=(120, 240, 165) if st["tps"] >= 55 else (245, 200, 110), font=f_sec)
            dr.text((x0 + 205, hud_y + 7), f"Turn:{st['turn_s']:4.2f}s", fill=(235, 240, 248), font=f_sec)
            dr.text((x0 + 340, hud_y + 7), dec_str, fill=(115, 205, 255) if tl["side"] == "precog" else (140, 148, 160), font=f_sec)
            dr.text((x0 + 485, hud_y + 7), f"LLM:{st['cum_llm_s']:5.1f}s", fill=(255, 225, 130), font=f_sec)
            dr.text((x0 + 625, hud_y + 7), f"Think:{st['cum_think_ch']:,}ch", fill=(245, 165, 110) if st["cum_think_ch"] > 2000 else (170, 220, 250), font=f_sec)
            dr.text((x0 + 815, hud_y + 7), f"OK:{st['passed_so_far']}/5", fill=(125, 255, 170), font=f_sec)

            # Bottom Live Streaming + 5-Task Scoreboard Panel
            pan_y = hud_y + 32
            pan_h = H - pan_y - 12
            dr.rectangle([x0, pan_y, x0 + PANE_W, pan_y + pan_h], fill=(14, 17, 23), outline=(45, 53, 68), width=1)

            y_cur = pan_y + 7
            dr.text((x0 + 12, y_cur), "1. LIVE STREAMING REASONING (<think> / SPARK DECISION)", fill=(130, 185, 255) if tl["side"] == "precog" else (245, 165, 110), font=f_sec)
            y_cur += 17
            for dl in st["stream_lines"][:2]:
                dr.text((x0 + 14, y_cur), dl[:110], fill=(235, 240, 248), font=f_body)
                y_cur += 18

            dr.line([(x0 + 10, y_cur + 2), (x0 + PANE_W - 10, y_cur + 2)], fill=(34, 40, 52), width=1)
            y_cur += 7

            dr.text((x0 + 12, y_cur), "2. LIVE TOOL CALL & ARDIA BROWSER OUTPUT", fill=(115, 235, 160), font=f_sec)
            y_cur += 17
            dr.text((x0 + 14, y_cur), f"TOOL:   {st['tool_line'][:102]}", fill=(255, 225, 130), font=f_body)
            y_cur += 18
            dr.text((x0 + 14, y_cur), f"RESULT: {st['result_line'][:102]}", fill=(195, 210, 225), font=f_body)
            y_cur += 20

            dr.line([(x0 + 10, y_cur), (x0 + PANE_W - 10, y_cur)], fill=(34, 40, 52), width=1)
            y_cur += 6

            if st["all_done"]:
                dr.rectangle([x0 + 10, y_cur, x0 + PANE_W - 10, pan_y + pan_h - 8], fill=(14, 34, 24), outline=(42, 165, 92), width=1)
                dr.text((x0 + 18, y_cur + 5), f"3. 5-TASK WEBVOYAGER SCORECARD — {tl['total_ok']}/5 PASS | WALL {tl['total_wall_s']:.1f}s | LLM {tl['total_llm_s']:.1f}s | THINK {tl['total_think_chars']:,} ch", fill=(125, 255, 170), font=f_sec)
                for ci, (cok, cline) in enumerate(st["completed_summary"][:5]):
                    dr.text((x0 + 18, y_cur + 23 + ci * 18), cline[:108], fill=(225, 248, 232) if cok else (255, 185, 185), font=f_small)
            else:
                dr.text((x0 + 12, y_cur), "3. COMPLETED TASKS & LIVE EXECUTION LOG", fill=(160, 172, 192), font=f_sec)
                y_cur += 17
                rows_show = [(("done" if cok else "fail"), cline) for cok, cline in st["completed_summary"][-3:]] + st["history"][-3:]
                for lp, lt in rows_show[-5:]:
                    col = (
                        (120, 245, 160) if lp == "done"
                        else ((255, 150, 150) if lp == "fail"
                              else ((120, 210, 255) if ("projector" in lp or "decider_fast" in lp)
                                    else ((250, 200, 110) if "reasoning" in lp else (182, 192, 208))))
                    )
                    dr.text((x0 + 14, y_cur), lt[:110], fill=col, font=f_small)
                    y_cur += 18

        img.save(frame_dir / f"frame_{fi:05d}.png")

    mp4_path = ART_DIR / f"{prefix}_30s.mp4"
    gif_path = ART_DIR / f"{prefix}_30s.gif"
    key_mid = ART_DIR / f"{prefix}_keyframe_mid.png"
    key_end = ART_DIR / f"{prefix}_keyframe_end.png"

    subprocess.run(
        [
            "/opt/homebrew/bin/ffmpeg", "-y", "-framerate", str(out_fps),
            "-i", str(frame_dir / "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart",
            str(mp4_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    vf_gif = "fps=8,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"
    subprocess.run(
        ["/opt/homebrew/bin/ffmpeg", "-y", "-i", str(mp4_path), "-vf", vf_gif, str(gif_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    shutil.copy(frame_dir / f"frame_{int(n_race_frames * 0.55):05d}.png", key_mid)
    shutil.copy(frame_dir / f"frame_{n_total - 1:05d}.png", key_end)
    shutil.rmtree(frame_dir, ignore_errors=True)
    shutil.rmtree(ext_root, ignore_errors=True)
    return mp4_path, gif_path, key_mid, key_end


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ver-dir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--subtitle", required=True)
    ap.add_argument("--left-label", required=True)
    ap.add_argument("--right-label", required=True)
    ap.add_argument("--target-seconds", type=float, default=28.0)
    a = ap.parse_args()
    res = render_webvoyager_race(
        Path(a.ver_dir), a.prefix, a.title, a.subtitle, a.left_label, a.right_label, a.target_seconds
    )
    print("RENDERED:", *[str(x) for x in res])


if __name__ == "__main__":
    main()
