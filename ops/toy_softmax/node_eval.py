"""Toy evaluator: correctness against a float64 reference, then perf_counter timing of 20 calls, candidate and
incumbent alternating within each run. CPU only; no GPU, no subprocesses."""
from __future__ import annotations

import ast
import math
import random
import time
import types
from pathlib import Path

CASES = {"rows64x256": (64, 256), "rows512x64": (512, 64), "rows7x1000": (7, 1000), "rows2000x3": (2000, 3)}
EDGE = {"edge_huge": [[1000.0, -1000.0, 999.0]], "edge_one": [[5.0]], "edge_equal": [[2.0] * 17]}


def rows(name: str, seed: int = 0) -> list:
    n, m = CASES[name]
    rnd = random.Random(f"{name}-{seed}")
    return [[rnd.uniform(-50, 50) for _ in range(m)] for _ in range(n)]


def reference(x: list) -> list:
    out = []
    for row in x:
        m = max(row)
        e = [math.exp(v - m) for v in row]
        s = math.fsum(e)
        out.append([v / s for v in e])
    return out


def load(path: Path):
    """The kernel module, or an error string. Only `import math` is allowed (the toy's identity rule)."""
    src = path.read_text()
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return f"syntax error: {e}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            if names != ["math"]:
                return f"forbidden import: {names}"
    mod = types.ModuleType("toy_kernel")
    exec(compile(tree, str(path), "exec"), mod.__dict__)
    if not callable(getattr(mod, "softmax_rows", None)):
        return "kernel.py defines no softmax_rows"
    return mod


def check(fn, name: str, x: list, set_: str) -> dict:
    try:
        got, want = fn(x), reference(x)
        err = max(abs(g - w) / max(abs(w), 1e-300) for gr, wr in zip(got, want) for g, w in zip(gr, wr))
        ok = len(got) == len(want) and all(len(a) == len(b) for a, b in zip(got, want)) and err <= 1e-12
        return {"case": name, "set": set_, "passed": ok, "note": "" if ok else f"max rel err {err:.2e}"}
    except Exception as e:  # noqa: BLE001
        return {"case": name, "set": set_, "passed": False, "note": f"{type(e).__name__}: {e}"}


def timed(fn, x: list, calls: int) -> float:
    t0 = time.perf_counter()
    for _ in range(calls):
        fn(x)
    return (time.perf_counter() - t0) / calls * 1e6


def evaluate(job) -> dict:
    cand = load(job.cand / "kernel.py")
    out = {"build": {"cand": {"ok": not isinstance(cand, str), "log": cand if isinstance(cand, str) else "",
                              "resources": {}}}, "checks": [], "timings": {}, "identity": {"ok": True, "detail": ""}}
    if isinstance(cand, str):
        return {**out, "status": "build_fail", "reason": cand}
    if job.mode == "compile":
        return {**out, "status": "ok"}
    out["checks"] = [check(cand.softmax_rows, n, x, "edge") for n, x in EDGE.items()]
    visible = [c for c in CASES if c in job.cases]
    out["checks"] += [check(cand.softmax_rows, c, rows(c), "visible") for c in visible]
    if job.mode in ("quick",) or not all(c["passed"] for c in out["checks"]):
        return {**out, "status": "ok"}
    inc = load(job.inc / "kernel.py")
    if isinstance(inc, str):
        return {**out, "status": "error", "reason": f"incumbent: {inc}"}
    hidden = list(job.confirm.get("hidden", [])) if job.mode in ("confirm", "noise") else []
    out["checks"] += [check(cand.softmax_rows, c, rows(c, seed=7), "hidden") for c in hidden]
    calls = int(job.cfg.get("calls", 20))
    for case in visible + hidden:
        x = rows(case)
        runs = []
        for r in range(job.repeats):
            pair = [("cand_us", cand), ("inc_us", inc)]
            if r % 2:
                pair.reverse()
            runs.append({k: timed(m.softmax_rows, x, calls) for k, m in pair})
        out["timings"][case] = {"target": case in visible, "hidden": case in hidden, "floor_us": None, "runs": runs}
    return {**out, "status": "ok"}
