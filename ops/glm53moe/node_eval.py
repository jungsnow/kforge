"""glm53moe evaluator, run on the GPU host by `python -m kforge.node run <job>`.

The op is the FP8 fused MoE of GLM-5.3-Flash at decode batch sizes (TP4 shape) on MI355X. A candidate is one HIP
source, kernel.cu, built with hipcc into a shared library and called through ctypes (see CONTRACT.md); variant.txt
holds the variant argument of its entry point. The clock and the reference are the campaign's op test: wall time per
call of a replayed CUDA graph of 64 calls over 16 rotated weight copies, and the model math (bf16 activations,
clamped SiLU, dequantized e4m3 weights). The candidate and the incumbent are timed in one process per run, in
alternating order across runs. GPU work runs in subprocesses (node_harness.py, node_profile_run.py), so a faulting
kernel cannot kill the job and the GPU is released before the co-tenant check.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from kforge.node import att, gpu, hipext, inline, isa

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import node_moe as M  # noqa: E402 - stdlib-only at import time

CAND, INC = "kf_cand", "kf_inc"
FLAGS = ["-O3", "-std=c++17"]
SDK_HIPCC = "/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/bin/hipcc"     # the vLLM ROCm image
ALWAYS_OK = ("__amd_rocclr_", "Memcpy", "Memset")
TIMEOUT = "harness timed out"
X_SCALES = (1.0, 13.0)          # 13: gate and up pass the swiglu limit, so the clamp is active
TCC = ("TCC_HIT_sum", "TCC_MISS_sum", "TCC_REQ_sum", "TCC_EA0_RDREQ_sum")
FINISH_GRACE_S = 120
RUN_TIMEOUT_S = 300          # one profiled run takes under a minute; a hung profiler must not hold the GPU lock


# -- pure helpers (tested on the Mac) ---------------------------------------------------------------------------------
def kernel_base(symbol: str) -> str:
    """Function name of a kernel symbol: `_Z11k1h_i512_t14Args.kd` -> k1h_i512_t1; `_ZN12_GLOBAL__N_13fooE4Args` ->
    foo (the last identifier of a nested name); an unmangled (extern "C") symbol is its own name."""
    s = symbol.split(".")[0]
    if not s.startswith("_Z"):
        return s
    nested = s.startswith("_ZN")
    i, name = (3 if nested else 2), ""
    while i < len(s) and s[i].isdigit():
        j = i
        while j < len(s) and s[j].isdigit():
            j += 1
        n = int(s[i:j])
        name, i = s[j:j + n], j + n
        if not nested:
            break
    return name


def launched_base(name: str) -> str:
    """Function name in a profiler kernel name: `k1h_i512_t1(Args) [clone .kd]` -> k1h_i512_t1; a mangled name goes
    through kernel_base. Template arguments and namespaces are dropped."""
    if name.startswith("_Z"):
        return kernel_base(name)
    head, depth, out = name.replace("(anonymous namespace)", "").split("(", 1)[0], 0, ""
    for ch in head:
        depth += ch == "<"
        if depth == 0:
            out += ch
        depth -= ch == ">"
    return out.split()[-1].split("::")[-1] if out.split() else ""


def variant(src_dir: Path) -> int:
    """The variant argument of the entry point, from variant.txt (one integer; 3 when the file is absent)."""
    p = Path(src_dir) / "variant.txt"
    if not p.exists():
        return 3
    toks = p.read_text().split()
    if len(toks) != 1 or not re.fullmatch(r"\d{1,6}", toks[0]):
        raise ValueError(f"variant.txt must hold one non-negative integer, got {p.read_text()[:40]!r}")
    return int(toks[0])


def floors(experts: int, tok: int, cfg: dict) -> tuple:
    """(hard floor, speed of light) in us. The op must read the weights of its distinct experts once and they are
    cold, so the floor is those bytes at the data-sheet HBM rate. Speed of light is the longer of the bytes at the
    best measured read rate and the FLOPs at the measured bf16 MFMA rate (the bytes win: the op is memory-bound)."""
    nbytes = experts * sum(M.EXPERT_BYTES)
    flops = 2 * tok * M.TOPK * sum(M.EXPERT_BYTES)
    floor = nbytes / (cfg["spec_hbm_tbps"] * 1e12) * 1e6
    sol = max(nbytes / (cfg["measured_hbm_tbps"] * 1e12), flops / (cfg["measured_bf16_tflops"] * 1e12)) * 1e6
    return floor, sol


def identity(rows: list, own: list) -> dict:
    """Every kernel the candidate's timed call launched must be one its own library defines, or a rocclr blit."""
    allowed = set(own)
    if not allowed:
        return {"ok": False, "detail": "no kernel symbols found in the candidate's build"}
    bad = sorted({k[0] for r in rows if r.get("candidate") == CAND for k in (r.get("kernels") or [])
                  if not k[0].startswith(ALWAYS_OK) and launched_base(k[0]) not in allowed})
    return {"ok": not bad, "detail": f"launched kernels the candidate does not define: {bad[:5]}" if bad else ""}


def checks_of(rows: list, sets: dict, expected: list, err: str) -> list:
    """Check rows -> kforge checks, one per (case, input scale) of the candidate; an incumbent that fails is listed
    too (set "base"): it means the evaluator and the checkpoint disagree. A case with no candidate row failed."""
    out, seen = [], set()
    for r in rows:
        if r.get("kind") != "check":
            continue
        ok = r.get("status") == "ok"
        name = f"{r['case']}@x{r['x_scale']:g}"
        if r["candidate"] == CAND:
            seen.add(r["case"])
            out.append({"case": name, "set": sets.get(r["case"], "edge"), "passed": ok, "l2": r.get("l2"),
                        "note": "" if ok else str(r.get("notes"))[:400]})
        elif not ok:
            out.append({"case": f"base {name}", "set": "base", "passed": False, "l2": r.get("l2"),
                        "note": "the incumbent fails this case: " + str(r.get("notes"))[:300]})
    for case in expected:
        if case not in seen:
            out.append({"case": case, "set": sets.get(case, "edge"), "passed": False,
                        "note": ("no result (crash or timeout?) " + err)[:600]})
    return out


def merge(rows: list, targets: list, hidden: list, cfg: dict, timings: dict, checks: list) -> str:
    """Fold one timing process into timings. Returns an error message when the incumbent failed (the run proves
    nothing), else ''. A failing candidate becomes a failed check."""
    by_case: dict = {}
    for r in rows:
        if r.get("kind") == "time":
            by_case.setdefault(r["case"], {})[r["candidate"]] = r
    for case, c in by_case.items():
        inc, cand = c.get(INC), c.get(CAND)
        if inc is None or inc.get("status") != "ok":
            return f"{case}: incumbent {inc.get('status') if inc else 'missing'}: {str((inc or {}).get('notes'))[:300]}"
        if cand is None or cand.get("status") != "ok":
            checks.append({"case": case, "set": "timing", "passed": False,
                           "note": f"timing run: {str((cand or {}).get('notes') or 'no row (crash?)')[:400]}"})
            continue
        t = timings.get(case)
        if t is None:
            floor, sol = floors(cand["experts"], M.parse_case(case)[0], cfg)
            t = timings[case] = {"target": case in targets, "hidden": case in hidden, "floor_us": floor,
                                 "sol_us": sol, "experts": cand["experts"], "runs": [],
                                 "kernels": {"cand": cand.get("kernels"), "inc": inc.get("kernels")}}
        t["runs"].append({"cand_us": cand["us"], "inc_us": inc["us"]})
        if all(c.get(k, {}).get("status") == "ok" for k in ("floor_k1", "floor_k2", "floor_all")):
            # pure reads of the same bytes in this process: two launches (as the two-kernel design) and one launch
            t.update(read_k1_us=c["floor_k1"]["us"], read_k2_us=c["floor_k2"]["us"],
                     read2_us=c["floor_k1"]["us"] + c["floor_k2"]["us"], read1_us=c["floor_all"]["us"])
    return ""


def whole(rows: list, top: int = 12) -> dict:
    """A thread-trace stats table summed over the whole kernel (att.summarize looks at the hottest loop body only;
    a streaming kernel is one long straight line): cycles and stall cycles per instruction class, and the
    instructions that cost the most."""
    by, tot_l, tot_s = {}, 0, 0
    for r in rows:
        c, lat, st = att.NAMES[att.cls(r["Instruction"])], int(r["Latency"]), int(r["Stall"])
        v = by.setdefault(c, {"n": 0, "cycles": 0, "stall": 0})
        v["n"] += 1
        v["cycles"] += lat
        v["stall"] += st
        tot_l += lat
        tot_s += st
    best = sorted(rows, key=lambda r: -int(r["Latency"]))[:top]
    return {"insts": len(rows), "cycles": tot_l, "stall": tot_s,
            "hits_max": max((int(r["Hitcount"]) for r in rows), default=0),
            "classes": dict(sorted(by.items(), key=lambda kv: -kv[1]["cycles"])),
            "top": [{"addr": int(r["Vaddr"]), "hits": int(r["Hitcount"]), "cycles": int(r["Latency"]),
                     "stall": int(r["Stall"]), "inst": r["Instruction"][:90]} for r in best]}


# -- builds (CPU) -----------------------------------------------------------------------------------------------------
_TOOLCHAIN: dict = {}


def hipcc() -> str:
    return shutil.which("hipcc") or SDK_HIPCC


def toolchain() -> str:
    cc = hipcc()
    if cc not in _TOOLCHAIN:
        try:
            out = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=300).stdout
        except (OSError, subprocess.TimeoutExpired) as e:
            out = f"unknown {type(e).__name__}"
        _TOOLCHAIN[cc] = cc + " " + " ".join(out.split()[:14])
    return _TOOLCHAIN[cc]


def build(job, src_dir: Path, source: str = "kernel.cu", extra: tuple = ()):
    """hipcc -shared of one HIP source. The build directory is keyed by the hash of the source, the flags and the
    compiler, so a stale library can never answer for new source. `extra` flags (the roofline's line tables) are part
    of the key, and such a build keeps its device objects for the symbolizer."""
    src = Path(src_dir) / source
    try:
        flags = FLAGS + (hipext.read_flags(src_dir) if source == "kernel.cu" else []) + list(extra)
    except ValueError as e:
        return hipext.Built(False, "", log=str(e))
    sha = hipext.source_sha([src], flags, f"{toolchain()} {job.arch}")
    bdir = Path(job.cache) / sha[:24]
    so, meta = bdir / f"kf_{sha[:16]}.so", bdir / "built.json"
    if not meta.exists():
        bdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, bdir / "kernel.cu")
        cmd = [hipcc(), *flags, f"--offload-arch={job.arch}", "-fPIC", "-shared", "-save-temps", "kernel.cu", "-o",
               so.name]
        try:
            p = subprocess.run(cmd, cwd=bdir, capture_output=True, text=True, timeout=1500)
        except subprocess.TimeoutExpired:
            return hipext.Built(False, sha, log="hipcc timed out after 1500 s")
        if p.returncode != 0 or not so.exists():
            return hipext.Built(False, sha, log="\n".join((p.stdout + p.stderr).splitlines()[-150:]))
        resources, code = isa.resources(bdir, job.arch), isa.code_sha(bdir, job.arch)
        if not extra:
            hipext.trim(bdir, job.arch)
        tmp = bdir / "built.json.tmp"
        tmp.write_text(json.dumps({"resources": resources, "isa_sha": code}))
        os.replace(tmp, meta)
    m = json.loads(meta.read_text())
    return hipext.Built(True, sha, name=so.stem, so=str(so), resources=m["resources"],
                        globals=sorted({kernel_base(k) for k in m["resources"]}), isa_sha=m["isa_sha"])


def built_info(b) -> dict:
    return {"ok": b.ok, "sha": b.sha[:16], "name": b.name, "so": b.so, "log": b.log[-6000:],
            "resources": b.resources, "globals": b.globals, "isa_sha": b.isa_sha}


def foreign(job) -> str:
    """The op's own arch when the host's differs from it, else "". The op's kernels use instructions of its own arch
    (FP8 conversion, MFMA 16x16x32), so on another arch they do not build; the fixed pure-read kernel (binding.cu) is
    plain HIP and does."""
    op_arch = getattr(job, "op_arch", "") or job.arch
    return op_arch if op_arch != job.arch else ""


def pure_read_only(job) -> bool:
    """A roofline job whose every case names the op's pure read (T1::floor@256): it needs no kernel of the op."""
    if job.mode != "roofline":
        return False
    try:
        specs = profile_specs(job.extra.get("cases") or job.cfg.get("profile_cases") or ["T1"])
    except ValueError:
        return False
    return bool(specs) and all(any(a.split("@")[0] == "floor" for a in aliases or []) for _, _, aliases in specs)


def prebuild(job) -> None:
    """Called by the node job before it takes the GPU lock: builds are CPU work and must not hold the GPU."""
    if foreign(job):                    # only the pure read builds on this arch: see _evaluate
        if pure_read_only(job):
            build(job, HERE, "binding.cu", extra=tuple(job.cfg.get("roofline_debug_flags", ["-gline-tables-only"])[:1]))
            build(job, HERE, "binding.cu")
        return
    for d in (job.cand, job.inc):
        if (d / "kernel.cu").exists():
            build(job, d)
    if job.mode == "roofline":          # the traced copies (line tables), of the candidate and of the pure read
        extra = tuple(job.cfg.get("roofline_debug_flags", ["-gline-tables-only"])[:1])
        if (job.cand / "kernel.cu").exists():
            build(job, job.cand, extra=extra)
        build(job, HERE, "binding.cu", extra=extra)
    build(job, HERE, "binding.cu")


# -- GPU subprocesses -------------------------------------------------------------------------------------------------
def _env(job) -> dict:
    return dict(os.environ, HIP_VISIBLE_DEVICES=str(job.gpu), PYTHONUNBUFFERED="1")


def _rows(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def harness(job, mods: list, mode: str, cases: list, tag: str, floor=None, warm: bool = False) -> tuple:
    """One harness process. mods: [(alias, Built, variant)] in timing order. Returns (rows, error text)."""
    d = job.work / tag
    d.mkdir(parents=True, exist_ok=True)
    out = d / "rows.jsonl"
    out.unlink(missing_ok=True)
    spec = {"optests": job.cfg["optests"], "mods": [[a, b.so, v] for a, b, v in mods],
            "floor": floor.so if floor is not None else None, "cases": cases, "mode": mode,
            "x_scales": list(X_SCALES), "rotate": int(job.cfg.get("rotate", 16)),
            "replays": int(job.cfg.get("replays", 60)), "max_l2": float(job.cfg.get("max_l2", 0.01)), "warm": warm,
            "out": str(out)}
    (d / "spec.json").write_text(json.dumps(spec, indent=1))
    try:
        p = subprocess.run([sys.executable, str(HERE / "node_harness.py"), str(d / "spec.json")], cwd=d,
                           env=_env(job), capture_output=True, text=True,
                           timeout=job.cfg.get("harness_timeout_s", 2400))
    except subprocess.TimeoutExpired:
        return _rows(out), TIMEOUT
    (d / "stdout.log").write_text(p.stdout[-200000:])
    (d / "stderr.log").write_text(p.stderr[-200000:])
    return _rows(out), "" if p.returncode == 0 else f"rc {p.returncode}: {p.stderr[-1500:]}"


def _settle(job, max_s: float = 12.0) -> None:
    """A harness process holds tens of GiB and the driver releases them a moment after it exits: wait until the
    GPU's memory use stops falling, so the job's co-tenant check does not read our own leftovers as a co-tenant."""
    last, t0 = None, time.time()
    while time.time() - t0 < max_s:
        v = gpu.state(job.gpu).get("vram")
        if v is None or (last is not None and v >= last - 1e-4):
            return
        last = v
        time.sleep(0.5)


# -- modes ------------------------------------------------------------------------------------------------------------
def evaluate(job) -> dict:
    out = _evaluate(job)
    if job.mode not in ("compile",) and out.get("status") != "build_fail":
        _settle(job)
    return out


def _evaluate(job) -> dict:
    op_arch = foreign(job)
    if op_arch:
        out = {"build": {}, "checks": [], "timings": {}, "identity": {"ok": True, "detail": ""}}
        if not pure_read_only(job):
            return {**out, "status": "error",
                    "reason": f"the kernels of glm53moe need {op_arch}; on {job.arch} only the pure-read cases of the "
                              f"roofline mode run, e.g. --cases T1::floor@256"}
        floor = build(job, HERE, "binding.cu")
        out["build"]["floor"] = built_info(floor)
        if not floor.ok:
            return {**out, "status": "error", "reason": "the floor kernel did not build: " + floor.log[-1500:]}
        return {**out, "status": "ok", "profile": PROFILERS["roofline"](job, [], floor)}
    cand = build(job, job.cand)
    out = {"build": {"cand": built_info(cand)}, "checks": [], "timings": {}, "identity": {"ok": True, "detail": ""}}
    inc = build(job, job.inc) if (job.inc / "kernel.cu").exists() else None
    if inc is not None:
        out["build"]["inc"] = built_info(inc)
    if job.mode == "compile":
        return {**out, "status": "ok" if cand.ok else "build_fail"}
    if not cand.ok:
        return {**out, "status": "build_fail", "reason": "the candidate did not build"}
    try:
        vc = variant(job.cand)
    except ValueError as e:
        out["build"]["cand"].update(ok=False, log=str(e))
        return {**out, "status": "build_fail", "reason": str(e)}
    vi = variant(job.inc) if inc is not None else 3
    floor = build(job, HERE, "binding.cu")
    if not floor.ok:
        return {**out, "status": "error", "reason": "the floor kernel did not build: " + floor.log[-1500:]}
    if job.mode in PROFILERS:
        # a base that is the same program as the candidate (same build, same variant) is not profiled twice
        same = inc is not None and inc.ok and (inc.sha, vi) == (cand.sha, vc)
        mods = [("cand", cand, vc)] + ([("base", inc, vi)] if inc is not None and inc.ok and not same else [])
        return {**out, "status": "ok", "profile": PROFILERS[job.mode](job, mods, floor)}
    if inc is None or not inc.ok:
        return {**out, "status": "error", "reason": "no incumbent build to compare with"}
    both = [(CAND, cand, vc), (INC, inc, vi)]
    if job.mode == "bench":                     # a rough timing for exploration: not a verdict, no checks
        cases = [c for c in str(job.cfg.get("bench_cases", "T1,T16")).split(",") if c]
        rows, err = harness(job, both, "time", cases, "bench", warm=True)
        if err and not rows:
            return {**out, "status": "error", "reason": err}
        bad = merge(rows, cases, [], job.cfg, out["timings"], out["checks"])
        return {**out, "status": "error", "reason": bad} if bad else {**out, "status": "ok"}
    targets = list(job.cases)
    hidden = [c for c in job.confirm.get("hidden", []) if c not in targets] if job.mode in ("confirm", "noise") else []
    edge = [c for c in job.cfg.get("edge_cases", []) if c not in targets and c not in hidden]
    if job.mode != "noise":
        sets = {**{c: "edge" for c in edge}, **{c: "hidden" for c in hidden}, **{c: "visible" for c in targets}}
        mods = both if job.mode == "quick" else [(CAND, cand, vc)]
        rows, err = harness(job, mods, "check", targets + edge + hidden, "check")
        out["checks"] = checks_of(rows, sets, targets + edge + hidden, err)
        if job.mode == "quick" or not all(c["passed"] for c in out["checks"]):
            return {**out, "status": "ok"}
    # The candidate goes first in run 0 for half the jobs, so an odd number of runs carries no order bias.
    start, all_rows = int(hashlib.sha1(job.id.encode()).hexdigest(), 16) % 2, []
    for r in range(job.repeats):
        order = both if (r + start) % 2 == 0 else both[::-1]
        rows, err = harness(job, order, "time", targets + hidden, f"time-r{r}", floor=floor if r == 0 else None,
                            warm=True)
        all_rows += rows
        bad = merge(rows, targets, hidden, job.cfg, out["timings"], out["checks"])
        if bad or err:
            return {**out, "status": "error", "reason": bad or err}
        if not all(c["passed"] for c in out["checks"]):
            break
    return {**out, "status": "ok", "identity": identity(all_rows, cand.globals)}


# -- profiling modes: L2 counters, power and clock, thread trace ------------------------------------------------------
def _runner(job, b, v, case: str, how: str, amount) -> list:
    return [sys.executable, str(HERE / "node_profile_run.py"), job.cfg["optests"], b.so, str(v), case, how,
            str(amount)]


def _kernels(b) -> str:
    return "|".join(re.escape(g) for g in b.globals) or "."


def _spawn(cmd: list, job, log: Path) -> subprocess.Popen:
    """A GPU subprocess in its own process group (rocprofv3 starts the app as a child), output to `log`."""
    with open(log, "w") as f:
        return subprocess.Popen(cmd, cwd=job.work, env=_env(job), stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)


def _kill_group(p: subprocess.Popen) -> None:
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def _text(log: Path) -> str:
    return log.read_text(errors="replace") if log.exists() else ""


def _run_group(cmd: list, job, log: Path, timeout: float) -> str:
    """Run to completion or kill the whole group at `timeout`; returns the output's tail for error messages."""
    p = _spawn(cmd, job, log)
    try:
        p.wait(timeout=timeout)
        return _text(log)[-800:]
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout:.0f} s: " + _text(log)[-600:]
    finally:
        _kill_group(p)


def profile_specs(cases: list) -> list:
    """`--cases` entries CASE[:PASS+PASS[:ALIAS+ALIAS]] -> [(case, pass indices or None, aliases or None)];
    T16:0+1:cand = case T16, counter passes 0 and 1, the candidate only. None means all."""
    out = []
    for c in cases:
        parts = c.split(":")
        if len(parts) > 3:
            raise ValueError(f"a profile case looks like T16, T16:0+1 or T16:0+1:cand+floor, not {c!r}")
        M.parse_case(parts[0])
        passes = [int(x) for x in parts[1].split("+")] if len(parts) > 1 and parts[1] else None
        aliases = [x for x in parts[2].split("+") if x] if len(parts) > 2 else None
        out.append((parts[0], passes, aliases or None))
    return out


def _profile_cases(job) -> list:
    return [c for c, _, _ in profile_specs(job.extra.get("cases") or job.cfg.get("profile_cases") or ["T1", "T16"])]


def counters(job, mods: list, floor) -> dict:
    """Counters of one cold call per case, summed and per kernel, for the candidate, the base and the op's pure read
    of the same bytes ("floor": the calibration, since its bytes are known). One rocprofv3 run per counter list of
    cfg["pmc"]: a list that does not fit one pass makes rocprofv3 fail."""
    out = {}
    specs = profile_specs(job.extra.get("cases") or job.cfg.get("profile_cases") or ["T1", "T16"])
    for alias, b, v in list(mods) + [("floor", floor, "floor")]:
        for case, passes, aliases in specs:
            if aliases is not None and alias not in aliases:
                continue
            vals, per, errs, ran = {}, {}, [], ""
            for n, pmc in enumerate(job.cfg.get("pmc") or [list(TCC)]):
                if passes is not None and n not in passes:
                    continue
                d = job.work / f"ctr_{alias}_{case}_{n}"
                d.mkdir(parents=True, exist_ok=True)
                log = job.work / f"ctr_{alias}_{case}_{n}.log"
                cmd = ["rocprofv3", "--pmc", *pmc, "--kernel-include-regex", _kernels(b), "-d", str(d), "-o", "run",
                       "--output-format", "csv", "--", *_runner(job, b, v, case, "once", 1)]
                err = _run_group(cmd, job, log, RUN_TIMEOUT_S)
                ran = ran or next((ln for ln in _text(log).splitlines() if ln.startswith("ran ")), "")
                got = False
                for f in d.rglob("*counter_collection.csv"):
                    with open(f) as fh:
                        for r in csv.DictReader(fh):
                            got = True
                            name, val = r["Counter_Name"], float(r["Counter_Value"])
                            vals[name] = vals.get(name, 0.0) + val
                            k = per.setdefault(launched_base(r.get("Kernel_Name") or r.get("Function") or "?"), {})
                            k[name] = k.get(name, 0.0) + val
                if not got:
                    errs.append(f"{' '.join(pmc)}: {err[-400:]}")
            if not vals:
                out.setdefault(alias, {})[case] = {"error": "; ".join(errs)}
                continue
            hit, miss = vals.get("TCC_HIT_sum", 0.0), vals.get("TCC_MISS_sum", 0.0)
            m = re.search(r"experts (\d+) bytes (\d+)", ran)
            out.setdefault(alias, {})[case] = {
                **vals, "l2_hit_rate": hit / (hit + miss) if hit + miss else None, "kernels": per,
                "experts": int(m.group(1)) if m else None, "bytes_model": int(m.group(2)) if m else None,
                **({"partial_error": "; ".join(errs)} if errs else {})}
    return out


def _smi(index: int) -> tuple:
    """(socket watts, mean GFX clock MHz over the XCDs) from one amd-smi sample."""
    p = subprocess.run(["amd-smi", "metric", "-g", str(index), "--power", "--clock"], capture_output=True, text=True,
                       timeout=30)

    def num(t: str):
        try:
            return float(t.split(":", 1)[1].split()[0])
        except (IndexError, ValueError):             # "N/A" or an empty field
            return None

    watts, clocks, in_gfx = None, [], False
    for line in p.stdout.splitlines():
        t = line.strip()
        if t.startswith("SOCKET_POWER"):
            watts = num(t)
        if re.match(r"GFX_\d+:", t):
            in_gfx = True
            continue
        if in_gfx and t.startswith("CLK:"):
            if num(t) is not None:
                clocks.append(num(t))
            in_gfx = False
    return watts, (sum(clocks) / len(clocks) if clocks else None)


def power(job, mods: list, floor) -> dict:
    """Socket power and GFX clock while each library replays its graph back to back on one case, two rounds in
    alternating order; the pure read of the same bytes runs too ("floor"), as the reference of a kernel that only
    streams."""
    case = _profile_cases(job)[0]
    secs = float(job.extra.get("seconds", 12))
    try:
        smi, note = gpu.smi_index(job.gpu), ""
    except Exception as e:  # noqa: BLE001 - sample by the HIP number, and say so
        smi, note = job.gpu, f"amd-smi number of HIP GPU {job.gpu} unknown ({e}); sampled amd-smi GPU {job.gpu}"
    runs = list(mods) + [("floor", floor, "floor")]
    out = {alias: {"case": case, "watts": [], "mhz": [], "us_per_call": []} for alias, _, _ in runs}
    for rnd in range(2):
        for alias, b, v in (runs if rnd == 0 else list(reversed(runs))):
            log = job.work / f"power_{alias}_{rnd}.log"
            p = _spawn(_runner(job, b, v, case, "loop", secs), job, log)
            try:
                deadline = time.time() + 900               # weights, rotation copies and warm-up
                while p.poll() is None and "start" not in _text(log) and time.time() < deadline:
                    time.sleep(0.5)
                if "start" not in _text(log):
                    out[alias]["error"] = "the runner never started its loop: " + _text(log)[-600:]
                    continue
                t0 = time.time()
                time.sleep(3)                               # let the clock settle
                while p.poll() is None and time.time() - t0 < secs - 1:
                    try:
                        w, mhz = _smi(smi)
                    except (OSError, ValueError, subprocess.TimeoutExpired):
                        w = mhz = None
                    if w is not None:
                        out[alias]["watts"].append(w)
                    if mhz is not None:
                        out[alias]["mhz"].append(mhz)
                    time.sleep(1)
                p.wait(timeout=secs + FINISH_GRACE_S)
                m = re.search(r"us_per_call ([\d.]+)", _text(log))
                if m:
                    out[alias]["us_per_call"].append(float(m.group(1)))
                elif p.returncode:
                    out[alias]["error"] = _text(log)[-800:]
            except subprocess.TimeoutExpired:
                out[alias]["error"] = "the runner did not finish its loop (hang?)"
            finally:
                _kill_group(p)                              # never leave a runner on the GPU
    for v in out.values():
        for k in ("watts", "mhz", "us_per_call"):
            v[k] = round(sum(v[k]) / len(v[k]), 2) if v[k] else None
        if note:
            v["note"] = note
    time.sleep(6)       # the GPU-busy reading lags: let our own load decay before the job's co-tenant check
    return out


def trace(job, mods: list, floor) -> dict:
    """Thread trace of one call of one case: one summary per traced kernel dispatch (whole kernel, by instruction
    class), plus att.summarize of the largest one for `kforge dev trace`."""
    case = _profile_cases(job)[0]
    lib = job.cfg.get("att_decoder")
    if not lib:
        return {"error": "this host has no att_decoder path in its op config (hosts.toml)"}
    out = {}
    for alias, b, v in mods:
        d = job.work / f"att_{alias}"
        d.mkdir(parents=True, exist_ok=True)
        cmd = ["rocprofv3", "--att", "--att-library-path", lib, "--att-activity", "10", "--kernel-include-regex",
               _kernels(b), "-d", str(d), "--", *_runner(job, b, v, case, "once", 1)]
        err = _run_group(cmd, job, job.work / f"att_{alias}.log", RUN_TIMEOUT_S)
        stats = sorted(d.rglob("stats_*.csv"), key=lambda f: f.stat().st_size)
        if not stats:
            out[alias] = {"error": err}
            continue
        try:
            body = att.summarize(stats[-1])
        except Exception as e:  # noqa: BLE001 - the whole-kernel tables below still stand
            body = {"error": f"loop-body summary failed: {type(e).__name__}: {e}"}
        files = {}
        for f in stats:
            try:
                files[str(f.relative_to(d))] = whole(att.load(f))
            except Exception as e:  # noqa: BLE001
                files[str(f.relative_to(d))] = {"error": f"{type(e).__name__}: {e}"}
        out[alias] = {"case": case, **body, "files": files, "dir": str(d)}
    return out


# -- roofline: the candidate's full thread trace for `kforge dev roofline` ---------------------------------------------
ROOFLINE_TAR = "roofline_cand.tar"
REGIMES = ("replay", "warm", "first")


def regime_args(regime: str, cfg: dict) -> tuple:
    """(runner mode, amount, rocprofv3 --kernel-iteration-range or None) of a roofline regime: a call inside a replayed
    graph (replay), an eager call after warm-up calls on rotated weights (warm), or the first call (first)."""
    if regime == "replay":
        return "replay", int(cfg.get("roofline_replays", 6)), str(cfg.get("roofline_iteration", "[330-330]"))
    if regime == "warm":
        n = int(cfg.get("roofline_warm_calls", 40))
        return "warm", n, f"[{n}-{n}]"
    if regime == "first":
        return "once", 1, None
    raise ValueError(f"a roofline regime is one of {', '.join(REGIMES)}, not {regime!r}")


def roofline_check(timed: str, traced: str):
    """None when the traced build runs the timed build's instructions, else the reason to stop."""
    if not timed or not traced:
        return "cannot compare the traced build's instruction stream with the timed build's (no device assembly)"
    if timed != traced:
        return f"the traced build's instruction stream differs from the timed build's ({timed} != {traced})"
    return None


def kernel_trace(d: Path) -> dict:
    """{kernel: workgroups} of every dispatch rocprofv3 --kernel-trace listed under d."""
    out = {}
    for f in sorted(Path(d).rglob("*kernel_trace.csv")) if Path(d).exists() else []:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                name = launched_base(r.get("Kernel_Name") or "")
                try:
                    wg = 1
                    for ax in "XYZ":
                        g, w = int(r.get(f"Grid_Size_{ax}") or 1), int(r.get(f"Workgroup_Size_{ax}") or 1)
                        wg *= -(-g // max(w, 1))
                except ValueError:
                    wg = 0
                if name:
                    out[name] = wg
    return out


def roofline_launches(d: Path, launched: list, grids: dict) -> tuple:
    """([{kernel, dispatch, dir, waves, grid}] for every traced dispatch with waves, [launched kernels with none])."""
    d = Path(d)
    out, traced = [], set()
    for ld in sorted(p for p in d.rglob("ui_output_agent_*_dispatch_*") if p.is_dir()):
        kernel = ""
        stats = ld.parent / f"stats_{ld.name}.csv"
        if stats.exists():
            with open(stats) as fh:
                row = next((r for r in csv.DictReader(fh) if r["Instruction"].startswith(";")), None)
            kernel = launched_base(row["Instruction"][1:].strip()) if row else ""
        waves = sum(1 for f in ld.iterdir() if re.fullmatch(r"se\d+_sm\d+_sl\d+_wv\d+\.json", f.name))
        m = re.search(r"_dispatch_(\d+)$", ld.name)
        if kernel and waves:
            traced.add(kernel)
            out.append({"kernel": kernel, "dispatch": int(m.group(1)) if m else 0, "dir": ld.relative_to(d).as_posix(),
                        "waves": waves, "grid": grids.get(kernel)})
    return out, [k for k in launched if k not in traced]


def roofline_passes(job, traced, runner: list, d: Path, only: str) -> list:
    """The --kernel-include-regex of each traced run. A traced dispatch slows the start of the dispatch right after
    it (MI355X, 2026-12-03: k2 at one token took 7.95 us traced after a traced k1h and 4.28 us traced alone, its first
    instruction 0.66 us against 13 ns after the wave began), so every kernel the case launches gets its own run, in
    launch order; one run lists them first, without the thread trace. A build of one kernel, or --trace-only, needs
    no list."""
    if only:
        return [only]
    if len(traced.globals) <= 1:
        return [_kernels(traced)]
    lst = d / "list"
    lst.mkdir(parents=True, exist_ok=True)
    _run_group(["rocprofv3", "--kernel-include-regex", _kernels(traced), "--kernel-trace", "--output-format", "csv",
                "-d", str(lst), "--", *runner], job, job.work / "roofline_list.log", RUN_TIMEOUT_S)
    order = [k for k in kernel_trace(lst) if k in set(traced.globals)]
    return [re.escape(k) for k in order] or [_kernels(traced)]


INLINE_MATCH = 0.9       # share of the decoder's own source lines an object's inline chains must reproduce


def _vaddrs(d: Path, launches: list) -> tuple:
    """(every code address of the traced launches, {address: (file, line)} the decoder itself gave)."""
    out, src = set(), {}
    for la in launches:
        rows = json.loads((d / la["dir"] / "code.json").read_text()).get("code", [])
        src.update(inline.sources(rows))
        for row in rows:
            try:
                out.add(int(row[5]))
            except (IndexError, TypeError, ValueError):
                pass
    return sorted(out), src


def roofline(job, mods: list, floor) -> dict:
    """Thread trace of the candidate's launches in one case, packed with what the Mac needs to draw them: every launch
    directory, the inline chains of its code addresses and a manifest. The traced build adds line tables
    (cfg roofline_debug_flags) and must run the timed build's instruction stream, or nothing is traced. A case spec
    with the alias floor or floor@<gx> (`T1::floor@512`) traces the op's pure read instead, with gx workgroups."""
    case, _, aliases = profile_specs(job.extra.get("cases") or job.cfg.get("profile_cases") or ["T1"])[0]
    target = next((a for a in aliases or [] if a.split("@")[0] == "floor"), "cand")   # T1::floor@512: the pure read
    regime = str(job.extra.get("regime", "replay"))
    flags = list(job.cfg.get("roofline_debug_flags", ["-gline-tables-only"]))
    if target == "cand":
        _, cand, v = mods[0]
        src_dir, source = job.cand, "kernel.cu"
    else:
        cand, v, src_dir, source = floor, target, HERE, "binding.cu"
    man = {"case": case, "regime": regime, "target": target, "isa_same": False,
           "debug_flag": flags[0] if flags else "", "launches": [], "untraced": [], "error": None,
           "build": cand.sha[:16] if cand is not None else "", "arch": job.arch,
           "machine": getattr(job, "machine", ""),
           "resources": cand.resources if cand is not None else {}}
    lib = job.cfg.get("att_decoder")
    try:
        how, amount, rng = regime_args(regime, job.cfg)
    except ValueError as e:
        return {"cand": {**man, "error": str(e)}, "artifacts": []}
    if "@" in target and not target.split("@", 1)[1].isdigit():
        return {"cand": {**man, "error": f"{target}: the pure read takes a workgroup count, e.g. floor@512"},
                "artifacts": []}
    if cand is None or not cand.ok:
        return {"cand": {**man, "error": f"no {target} build to trace"}, "artifacts": []}
    if not lib:
        return {"cand": {**man, "error": "this host has no att_decoder path in its op config (hosts.toml)"},
                "artifacts": []}
    only = str(job.extra.get("trace_only") or "")
    if only:
        try:
            keep = [g for g in cand.globals if re.search(only, g)]
        except re.error as e:
            return {"cand": {**man, "error": f"--trace-only {only!r} is not a regular expression: {e}"}, "artifacts": []}
        if not keep:
            return {"cand": {**man, "error": f"--trace-only {only!r} matches none of {', '.join(cand.globals)}"},
                    "artifacts": []}
        man["trace_only"] = only
    traced = build(job, src_dir, source, extra=tuple(flags[:1]))
    if not traced.ok:
        return {"cand": {**man, "error": "the traced build failed: " + traced.log[-1500:]}, "artifacts": []}
    timed_sha, traced_sha = (inline.insn_sha(Path(b.so).parent, job.arch) for b in (cand, traced))
    man.update(traced_build=traced.sha[:16], isa_sha={"timed": cand.isa_sha, "traced": traced.isa_sha},
               insn_sha={"timed": timed_sha, "traced": traced_sha})
    bad = roofline_check(timed_sha, traced_sha)
    if bad:
        return {"cand": {**man, "error": bad}, "artifacts": []}
    man["isa_same"] = True
    d = job.work / "roofline"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    pick = ["--kernel-iteration-range", rng] if rng else []
    runner = _runner(job, traced, v, case, how, amount)
    man["passes"] = passes = roofline_passes(job, traced, runner, d, only)
    errs = []
    for n, rx in enumerate(passes):
        cmd = ["rocprofv3", "--att", "--att-library-path", lib, "--att-activity", "10", "--kernel-include-regex", rx,
               *pick, "--kernel-trace", "--output-format", "csv", "-d", str(d / f"pass{n}"), "--", *runner]
        errs.append(_run_group(cmd, job, job.work / f"roofline_{n}.log", RUN_TIMEOUT_S))
    err = " | ".join(e for e in errs if e)
    grids = kernel_trace(d)
    launched = [k for k in grids if k in set(traced.globals)] or list(traced.globals)
    if only:                                    # kernels left out on purpose are not "untraced"
        launched = [k for k in launched if re.search(only, k)]
    man["launches"], man["untraced"] = roofline_launches(d, launched, grids)
    man["kernel_trace"] = grids
    if not man["launches"]:
        man["error"] = "no traced dispatch has a wave on the traced compute unit: " + err[-600:]
    chains, notes, rates = {}, [], {}
    symbolizer = job.cfg.get("llvm_symbolizer") or shutil.which("llvm-symbolizer") or \
        "/opt/rocm/llvm/bin/llvm-symbolizer"
    addrs, src = _vaddrs(d, man["launches"])
    bdir = Path(traced.so).parent
    # The linked code object (.out) first: the trace's addresses are its addresses. Chains from another object (a .o
    # has its code at 0) still resolve, so an object counts only when its innermost frames give the decoder's lines.
    objs = sorted((p for p in bdir.glob(f"*amdgcn*{job.arch}*") if p.suffix in (".out", ".o")),
                  key=lambda p: (p.suffix != ".out", p.name))
    for elf in objs:
        got = inline.chains(elf, addrs, symbolizer)
        if not got:
            continue
        rates[elf.name] = rate = inline.match_rate(got, src)
        if rate is None or rate >= INLINE_MATCH:
            chains, man["inline_object"] = got, elf.name
            if rate is None:
                notes.append(f"inline chains from {elf.name} not checked: the trace gives no source line")
            break
    man["inline_match"] = rates
    if addrs and not chains:
        notes.append(f"no inline chains: no device object in {bdir} gave {symbolizer} chains that match the trace's "
                     f"own lines (match {rates or 'none'}, need {INLINE_MATCH})")
    man["error"] = "; ".join(x for x in [man["error"], *notes] if x) or None
    (d / "inline.json").write_text(json.dumps({str(a): [list(f) for f in fr] for a, fr in chains.items()}))
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    with tarfile.open(job.dir / ROOFLINE_TAR, "w:gz") as tar:     # gzip: the wave files are JSON
        for name in ("manifest.json", "inline.json"):
            tar.add(d / name, arcname=name)
        for la in man["launches"]:
            ld = d / la["dir"]
            tar.add(ld, arcname=la["dir"])
            stats = ld.parent / f"stats_{ld.name}.csv"
            if stats.exists():
                tar.add(stats, arcname=stats.relative_to(d).as_posix())
    return {"cand": {k: v for k, v in man.items() if k != "resources"}, "artifacts": [ROOFLINE_TAR]}


PROFILERS = {"counters": counters, "power": power, "trace": trace, "roofline": roofline}
