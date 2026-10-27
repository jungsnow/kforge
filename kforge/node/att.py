"""Summaries of a rocprofv3 thread-trace stats CSV (`stats_*.csv`, one row per instruction with hit count, latency
and stall cycles), small enough for an agent's prompt: cycles per pass of the hottest loop body, per instruction
class, the body split into MFMA runs and gaps, and the top stalls."""
from __future__ import annotations

import collections
import csv
from pathlib import Path

CLASSES = (("v_mfma", "M"), ("ds_read", "R"), ("ds_write", "W"), ("s_waitcnt", "w"), ("global_load", "G"),
           ("buffer_load", "G"), ("global_store", "S"), ("buffer_store", "S"), ("s_barrier", "B"), ("v_exp", "E"),
           ("v_perm", "P"), ("s_nop", "n"), ("v_accvgpr", "a"))
NAMES = {"M": "mfma", "R": "lds read", "W": "lds write", "w": "waitcnt", "G": "global load", "S": "global store",
         "B": "barrier", "E": "exp", "P": "v_perm", "n": "s_nop", "a": "agpr copy", "v": "other valu", "s": "salu"}


def cls(ins: str) -> str:
    m = ins.split()[0] if ins.split() else ""
    for prefix, c in CLASSES:
        if m.startswith(prefix):
            return c
    return "v" if m.startswith("v_") else "s"


def load(path: Path) -> list:
    with open(path) as f:
        return [r for r in csv.DictReader(f) if not r["Instruction"].startswith(";")]


def summarize(path: Path, top: int = 12) -> dict:
    rows = load(path)
    hits = collections.Counter(int(r["Hitcount"]) for r in rows)
    if not hits:
        return {"error": "empty trace"}
    # the loop body: the most-executed block of real size (> 50 instructions)
    body_h = max((h for h, n in hits.items() if n > 50), default=max(hits))
    body = [r for r in rows if int(r["Hitcount"]) >= body_h * 0.9]
    lat = [int(r["Latency"]) / max(int(r["Hitcount"]), 1) for r in body]
    stall = [int(r["Stall"]) / max(int(r["Hitcount"]), 1) for r in body]
    seq = [cls(r["Instruction"]) for r in body]
    total = sum(lat) or 1.0
    by = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for c, l, s in zip(seq, lat, stall):
        by[c][0] += 1
        by[c][1] += l
        by[c][2] += s
    # whole-kernel share of the body (per-row code is the rest)
    all_lat = sum(int(r["Latency"]) for r in rows)
    body_lat = sum(int(r["Latency"]) for r in body)
    out = {
        "body_hits": body_h, "body_insts": len(body), "cycles_per_pass": round(total),
        "mfma_per_pass": seq.count("M"), "body_share_of_traced_cycles": round(body_lat / max(all_lat, 1), 3),
        "classes": {NAMES[c]: {"n": n, "cycles": round(l), "stall": round(s)}
                    for c, (n, l, s) in sorted(by.items(), key=lambda kv: -kv[1][1])},
        "segments": segments(seq, lat, body),
        "top_stalls": [{"addr": int(r["Vaddr"]), "stall": round(s, 1), "inst": r["Instruction"][:90]}
                       for r, s in sorted(zip(body, stall), key=lambda x: -x[1])[:top]],
    }
    return out


def segments(seq: list, lat: list, body: list) -> list:
    """The body between its first two barriers (one tile of a barrier-per-tile loop; the whole body if it has fewer
    than two), split into MFMA runs (MFMAs with the LDS / v_perm / wait instructions between them) and gaps."""
    bars = [i for i, c in enumerate(seq) if c == "B"]
    a, b = (bars[0], bars[1]) if len(bars) >= 2 else (0, len(seq))
    out, i = [], a
    while i < b:
        j = i
        if seq[i] == "M":
            while j < b and seq[j] in "MPRWwn":
                j += 1
            while j > i and seq[j - 1] != "M":
                j -= 1
            kind = "mfma run"
        else:
            while j < b and seq[j] != "M":
                j += 1
            kind = "gap"
        hist = collections.Counter(seq[i:j])
        out.append({"kind": kind, "addr": int(body[i]["Vaddr"]), "n": j - i, "cycles": round(sum(lat[i:j])),
                    "mix": " ".join(f"{NAMES[k]}:{v}" for k, v in sorted(hist.items(), key=lambda kv: -kv[1]))})
        i = j
    return out


def text(s: dict) -> str:
    if "error" in s:
        return s["error"]
    lines = [f"loop body: {s['body_insts']} instructions run {s['body_hits']} times; {s['cycles_per_pass']} cycles "
             f"per pass, {s['mfma_per_pass']} MFMAs per pass; the body is {s['body_share_of_traced_cycles']:.0%} of "
             f"the traced cycles (the rest is per-row code)"]
    lines.append("cycles per pass by instruction class (stall = cycles spent waiting to issue):")
    for name, v in s["classes"].items():
        lines.append(f"  {name:12s} n={v['n']:4d} cycles={v['cycles']:6d} stall={v['stall']:6d}")
    lines.append("one tile (barrier to barrier), MFMA runs and the gaps between them:")
    for seg in s["segments"]:
        lines.append(f"  {seg['kind']:8s} @{seg['addr']:6d} n={seg['n']:3d} cycles={seg['cycles']:5d}  {seg['mix']}")
    lines.append("top stalls in the body:")
    for t in s["top_stalls"]:
        lines.append(f"  @{t['addr']:6d} {t['stall']:7.1f}  {t['inst']}")
    return "\n".join(lines)
