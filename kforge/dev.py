"""The person's (or a session's) fast dev loop: build, check and time a kernel directory against another one on a GPU
host, outside any run. Results print and go to dev/<op>/ledger.jsonl, so dev measurements are logged like attempts.

Modes: compile (ISA tables), check (edge suite + one trace case), bench (two cases, no fp32 reference, so it fits beside
a co-tenant's memory; --repeats separate jobs), explore (every target case with the full check, as the loop's explore
stage; one job timing --repeats passes), and the profilers counters (L2), power (watts and clock) and trace (thread
trace summary), each for the candidate next to the base, and roofline (the candidate's full thread trace, one HTML page
per traced launch under dev/<op>/roofline/). Speedups are base time / candidate time: > 1 = faster.
"""
from __future__ import annotations

import dataclasses
import json
import statistics
import time
import uuid
from pathlib import Path

from . import evaluate, profile
from .config import load_hosts, load_op
from .node import isa

MODES = {"compile": "compile", "check": "quick", "bench": "bench", "explore": "explore",
         "counters": "counters", "power": "power", "trace": "trace", "roofline": "roofline"}


def _speedups(res: dict, target_only: bool) -> dict:
    out = {}
    for case, t in sorted(res.get("timings", {}).items()):
        if target_only and not t.get("target"):
            continue
        runs = [r["inc_us"] / r["cand_us"] for r in t.get("runs", []) if r.get("cand_us")]
        if runs:
            out[case] = {"speedup": statistics.median(runs), "runs": runs,
                         "cand_us": statistics.median(r["cand_us"] for r in t["runs"])}
    return out


def run(repo: Path, op_name: str, host_name: str, mode: str, cand: Path, base: Path, repeats: int = 1,
        gate: bool = True, log=print, extra: dict | None = None) -> list[dict]:
    """Submit `repeats` jobs (compile and check: one) and return their result dicts; log each to the dev ledger."""
    cand, base = Path(cand).resolve(), Path(base).resolve()
    for d in (cand, base):
        if not (d / "kernel.cu").exists():
            raise SystemExit(f"{d} has no kernel.cu")
    if mode == "roofline":              # broken stage marks fail here, before any GPU time
        from .roofline.marks import parse_marks
        parse_marks("kernel.cu", (cand / "kernel.cu").read_text())
    op = load_op(repo, op_name)
    host = load_hosts(repo)[host_name]
    if not gate:
        host = dataclasses.replace(host, gate=False)
    # bench: one timing pass per job, so --repeats separate jobs; explore: one job timing --repeats passes;
    # roofline: one job per case.
    n = repeats if mode == "bench" else 1
    node_repeats = repeats if mode == "explore" else 1
    extras = [extra] * n
    if mode == "roofline" and len((extra or {}).get("cases") or []) > 1:
        extras = [dict(extra, cases=[c]) for c in extra["cases"]]
        n = len(extras)
    results = []
    for i, extra in enumerate(extras):
        tag = f"dev-{mode}-{cand.name}-{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:4]}"
        out = _out_dir(repo, op_name, cand, tag)
        res = evaluate.submit(repo, op, host, tag, MODES[mode], cand, base, out, list(op.target_cases),
                              node_repeats, poll_s=5, extra=extra)
        results.append(res)
        _report(mode, res, log, f"run {i + 1}/{n} " if n > 1 else "")
        if mode == "roofline":
            from .roofline import run as roofline
            try:
                for page in roofline.build_pages(repo, op_name, cand, out, res):
                    log(f"page: {page}")
            except Exception as e:  # noqa: BLE001 - the capture is on disk: say where, and how to draw it again
                log(f"page build failed: {type(e).__name__}: {e}\nthe capture is in {out}; after a fix, draw it again "
                    f"with: uv run python -m kforge.roofline.run {op_name} {cand} {out}")
        _ledger(repo, op_name, host_name, mode, cand, base, gate, res, out)
    return results


def _out_dir(repo: Path, op: str, cand: Path, tag: str) -> Path:
    """Where a job's local copy goes: next to the kernel, unless the kernel is inside the repo's ops/ (a published
    checkpoint), whose files are part of the package pushed to the GPU host and of git."""
    ops = (repo / "ops").resolve()
    return (repo / "dev" / op / "eval" / tag) if cand.is_relative_to(ops) else (cand / "eval" / tag)


def _report(mode: str, res: dict, log, prefix: str) -> None:
    if mode in profile.MODES:
        log(profile.render(mode, res))
        return
    status = res.get("status")
    b = res.get("build", {})
    if mode == "compile" or not b.get("cand", {}).get("ok", True):
        if not b.get("cand", {}).get("ok"):
            log("BUILD FAILED " + str(status) + "\n" + str(b.get("cand", {}).get("log") or res.get("reason"))[:6000])
            return
        log("candidate:\n" + isa.table(b["cand"].get("resources", {})))
        if b.get("inc", {}).get("resources"):
            log("base:\n" + isa.table(b["inc"]["resources"]))
        return
    if status != "ok":
        log(f"{prefix}status {status}: {str(res.get('reason'))[:2000]}")
    for c in res.get("checks", []):
        if mode == "check" or not c.get("passed"):
            note = {k: v for k, v in c.items() if k not in ("passed", "set")}
            log(f"{prefix}{'PASS' if c.get('passed') else 'FAIL'} {note}")
    sp = _speedups(res, target_only=(mode == "explore"))
    for case, v in sp.items():
        runs = [round(x, 4) for x in v["runs"]]
        log(f"{prefix}{case:12s} {v['speedup']:.4f}x  runs {runs}  cand {v['cand_us']:.0f} us")
    if sp:
        log(f"{prefix}geomean {statistics.geometric_mean(v['speedup'] for v in sp.values()):.4f}x")
    gpu = res.get("gpu") or {}
    if gpu.get("after") and (gpu["after"].get("busy") or 0) > 0.05:
        log(f"{prefix}warning: GPU busy {gpu['after'].get('busy')} right after the job (a co-tenant?)")


def _ledger(repo: Path, op: str, host: str, mode: str, cand: Path, base: Path, gate: bool, res: dict,
            out: Path) -> None:
    d = repo / "dev" / op
    d.mkdir(parents=True, exist_ok=True)
    sp = _speedups(res, target_only=(mode == "explore"))
    row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": mode, "host": host, "gate": gate,
           "cand": str(cand), "base": str(base), "out": str(out), "status": res.get("status"),
           "reason": str(res.get("reason"))[:500],
           "checks_failed": [c.get("case") for c in res.get("checks", []) if not c.get("passed")],
           "checks": len(res.get("checks", [])),
           "speedups": {k: round(v["speedup"], 4) for k, v in sp.items()},
           "cand_us": {k: round(v["cand_us"], 1) for k, v in sp.items()},
           "resources": (res.get("build", {}).get("cand") or {}).get("resources"), "profile": res.get("profile")}
    with open(d / "ledger.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
