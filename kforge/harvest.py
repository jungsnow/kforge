"""Vendor bake-off: every kernel in ops/<op>/vendors.toml through the op's own harness, one leaderboard."""
from __future__ import annotations

import fnmatch
import json
import tomllib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from . import evaluate
from .config import Host, Op
from .decide import geomean, median


def load_vendors(op: Op) -> list:
    with open(op.root / "vendors.toml", "rb") as f:
        return tomllib.load(f)["vendor"]


def leaderboard(rows: list, prod: str, targets: list) -> dict:
    """Median time per (candidate, case) over runs; geomean speedup vs production over the target cases."""
    times, status, notes = defaultdict(lambda: defaultdict(list)), defaultdict(Counter), {}
    for r in rows:
        if r["candidate"] == "kf_warm":       # the discarded warm-up slot, not a vendor
            continue
        status[r["candidate"]][r["status"]] += 1
        if r["status"] == "ok" and r.get("us"):
            times[r["candidate"]][r["case"]].append(r["us"])
        elif r.get("notes"):
            notes.setdefault(r["candidate"], str(r["notes"])[:300])
    med = {c: {case: median(v) for case, v in d.items()} for c, d in times.items()}
    cases = sorted({case for d in med.values() for case in d})
    target = [c for c in cases if any(fnmatch.fnmatch(c, p) for p in targets)]
    speedup = {}
    for cand, d in med.items():
        both = [c for c in target if c in d and c in med.get(prod, {})]
        if both and len(both) == len(target):
            speedup[cand] = geomean([med[prod][c] / d[c] for c in both])
    best = {c: min((d[c], cand) for cand, d in med.items() if c in d)[1] for c in cases}
    return {"cases": cases, "target": target, "median": med, "speedup": speedup, "best": best,
            "status": {k: dict(v) for k, v in status.items()}, "notes": notes}


def render(lb: dict, vendors: list, title: str) -> str:
    note = {v["name"]: v.get("note", "") for v in vendors}
    lines = [f"# {title}", "", "Geomean speedup vs production over the target cases (higher is better); median of the "
             "runs per case.", "", "| candidate | x prod (targets) | status | note |", "|---|---|---|---|"]
    order = sorted(lb["status"], key=lambda c: -lb["speedup"].get(c, 0))
    for c in order:
        x = f"{lb['speedup'][c]:.2f}x" if c in lb["speedup"] else "-"
        st = ", ".join(f"{k} {n}" for k, n in sorted(lb["status"][c].items()))
        why = note.get(c.split("@")[0], "") or lb["notes"].get(c, "")
        lines.append(f"| {c} | {x} | {st} | {why} |")
    lines += ["", "| case | best | best us |" + "".join(f" {c} |" for c in order), "|---|---|---|" + "---|" * len(order)]
    for case in lb["cases"]:
        b = lb["best"][case]
        cells = "".join(f" {lb['median'].get(c, {}).get(case, float('nan')):.1f} |" for c in order)
        lines.append(f"| {case}{' *' if case in lb['target'] else ''} | {b} | {lb['median'][b][case]:.1f} |{cells}")
    lines += ["", "`*` = target case. Failures and unavailable candidates keep their reason in the JSON next to this "
              "file."]
    return "\n".join(lines) + "\n"


def run(repo: Path, op: Op, host: Host, repeats: int = 3, window: str = "both") -> Path:
    vendors = load_vendors(op)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    out = op.root / "bakeoff" / f"{stamp}-{host.name}"
    res = evaluate.submit(repo, op, host, f"bakeoff-{op.name}-{stamp}", "bakeoff", op.start, None, out,
                          list(op.target_cases), repeats, extra={"vendors": vendors, "window": window})
    if res.get("status") != "ok":
        raise RuntimeError(f"bake-off failed: {res.get('status')}: {str(res.get('reason'))[:1000]}")
    lb = leaderboard(res["rows"], op.node["prod"], list(op.target_cases))
    (out / "leaderboard.json").write_text(json.dumps({"leaderboard": lb, "vendor_status": res.get("vendor_status"),
                                                      "reason": res.get("reason", "")}, indent=1))
    md = out / "leaderboard.md"
    md.write_text(render(lb, vendors, f"{op.name} bake-off on {host.name}, {stamp}"))
    return md
