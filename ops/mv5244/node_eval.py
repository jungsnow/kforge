"""MV-5244 (decode) evaluator, run on the GPU host by `python -m kforge.node run <job>`. A copy of MV-5243's with
the decode phase: trace configs as targets, a graph-size sweep (B 1 / 16 / 256) hidden in the confirm stage.

Phuc's MV-5181 op-test (`ops.test_sparse_mla`) is the clock and the reference: aiter perftest device time,
cache-cold KV rotation, the fp32 `run_torch`. The candidate and the incumbent are registered into its registry and
timed in one process per run, in alternating order across runs. GPU work runs in subprocesses (node_harness.py,
node_edge.py), so a faulting kernel cannot kill the job and the GPU is released before the co-tenant check.
"""
from __future__ import annotations

import collections
import csv
import fnmatch
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from kforge.node import att, gpu, hipext
from kforge.node.fetch import fetch

HERE = Path(__file__).resolve().parent
CAND, INC, WARM = "kf_cand", "kf_inc", "kf_warm"
ALWAYS_OK = ("__amd_rocclr_",)          # hipMemsetAsync / hipMemcpyAsync blits
# A process that dies like this while the incumbent (which passed these runs before) shares it: blame the candidate.
TIMEOUT = "harness timed out"
CRASH = re.compile(r"memory access fault|illegal memory access|hipError|core dumped|segmentation fault|SIGSEGV|SIGABRT",
                   re.I)


def built_info(b) -> dict:
    return {"ok": b.ok, "sha": b.sha[:16], "name": b.name, "so": b.so, "log": b.log[-6000:],
            "resources": b.resources, "globals": b.globals, "isa_sha": getattr(b, "isa_sha", "")}


def build(job, src: Path):
    return hipext.build(src, HERE / "binding.cpp", job.arch, job.cache)


# -- pure helpers (tested on the Mac) -------------------------------------------------------------------------------
def harness_argv(mode: str, window: str, isls: list, cases: str, candidates: list, check: bool, extra=()) -> list:
    argv = ["--mode", mode, "--phase", "decode", "--window", window, "--isl", *map(str, isls), "--cases", cases,
            "--candidates", ",".join(candidates), *extra]
    return argv + ([] if check else ["--no-check"])


def floors(row: dict, cfg: dict) -> tuple:
    """(physics floor, speed of light) in us for one case, from the harness's useful FLOP / byte models.

    The floor is FLOPs at the spec-sheet MFMA rate: the byte model counts gathered rows per query row, which L2
    reuse across the rows of a request can legitimately beat, so it is no physical bound. Speed of light (the
    ticket's metric) is the longer of useful bytes at measured HBM and FLOPs at measured MFMA.
    """
    fl, by = row.get("flops_model"), row.get("bytes_model")
    if not fl or not by:
        return None, None
    floor = fl / (cfg["spec_bf16_tflops"] * 1e12) * 1e6
    sol = max(by / (cfg["measured_hbm_tbps"] * 1e12), fl / (cfg["measured_bf16_tflops"] * 1e12)) * 1e6
    return floor, sol


def symbol_base(mangled: str) -> str:
    """Function name of a kernel symbol: `_ZN12_GLOBAL__N_125sparse_mla_prefill_kernelILi2E...` -> the last
    <length><identifier> of the nested name; an unmangled (extern "C") symbol is its own name."""
    if not mangled.startswith("_Z"):
        return mangled.split(".")[0]
    i, name = 3 if mangled.startswith("_ZN") else 2, ""
    while i < len(mangled) and mangled[i].isdigit():
        j = i
        while mangled[j].isdigit():
            j += 1
        n = int(mangled[i:j])
        name, i = mangled[j:j + n], j + n
    return name


def launched_base(name: str) -> str:
    """Function name in a profiler kernel name -> `k`. Template kernels carry their return type
    (`void (anonymous namespace)::k<2, 8>(...) [clone .kd]`), plain functions do not (`(anonymous namespace)::k(...)`):
    drop the anonymous namespaces, then everything from the argument list on, then the template arguments."""
    head, depth, out = name.replace("(anonymous namespace)", "").split("(", 1)[0], 0, ""
    for ch in head:                                     # drop template arguments, nested ones included
        depth += ch == "<"
        if depth == 0:
            out += ch
        depth -= ch == ">"
    return out.split()[-1].split("::")[-1] if out.split() else ""


def identity(rows: list, symbols) -> dict:
    """Every kernel the candidate's timed call launched must be one its own code object defines (exact function
    name), or a rocclr blit."""
    allowed = {symbol_base(s) for s in symbols}
    if not allowed:
        return {"ok": False, "detail": "no kernel symbols found in the candidate's build"}
    bad = sorted({n for r in rows if r.get("candidate") == CAND for n in (r.get("kernel_names") or [])
                  if not n.startswith(ALWAYS_OK) and launched_base(n) not in allowed})
    return {"ok": not bad, "detail": f"launched kernels the candidate does not define: {bad[:5]}" if bad else ""}


def merge(rows: list, run: int, set_: str, targets: list, cfg: dict, timings: dict, checks: list) -> str:
    """Fold one harness run into timings / checks. Returns an error message when the incumbent failed (the run
    proves nothing), else ''. A failing candidate shows up as a failed check."""
    by_case: dict = {}
    for r in rows:
        if r.get("kind", "time") == "time":
            by_case.setdefault(r["case"], {})[r["candidate"]] = r
    for case, cands in sorted(by_case.items()):
        inc, cand, prod = cands.get(INC), cands.get(CAND), cands.get(cfg.get("prod"))
        if inc is None or inc.get("status") != "ok":
            return f"{case}: incumbent {inc.get('status') if inc else 'missing'}: {str((inc or {}).get('notes'))[:300]}"
        if cand is None:
            checks.append({"case": case, "set": set_, "passed": False, "note": "candidate produced no row (crash?)"})
            continue
        if run == 0 or cand.get("status") != "ok":
            checks.append({"case": case, "set": set_, "passed": cand.get("status") == "ok",
                           "head_cos_diff_max": cand.get("head_cos_diff_max"),
                           "inc_head_cos_diff_max": inc.get("head_cos_diff_max"),
                           "note": "" if cand.get("status") == "ok" else f"{cand.get('status')}: "
                                                                          f"{str(cand.get('notes'))[:300]}"})
        if cand.get("status") != "ok" or cand.get("us") is None:
            continue
        t = timings.get(case)
        if t is None:
            floor, sol = floors(cand, cfg)
            t = timings[case] = {"target": set_ == "visible" and any(fnmatch.fnmatch(case, p) for p in targets),
                                 "hidden": set_ == "hidden", "floor_us": floor, "sol_us": sol, "runs": []}
        elif t["hidden"] != (set_ == "hidden"):
            continue                                       # a sweep step that is also a trace step: keep the first
        run_row = {"cand_us": cand["us"], "inc_us": inc["us"]}
        if prod is not None and prod.get("us"):
            run_row["prod_us"] = prod["us"]
        t["runs"].append(run_row)
    return ""


# -- GPU subprocesses --------------------------------------------------------------------------------------------------
def _env(job) -> dict:
    env = dict(os.environ, HIP_VISIBLE_DEVICES=str(job.gpu), PYTHONUNBUFFERED="1")
    env.pop("AITER_LOG_MORE", None)            # would switch perftest to a torch.cuda.Event loop
    return env


def harness(job, modules: list, argv: list, tag: str, adapters: list = (), warm=None) -> tuple:
    """One op-test process. modules: [(alias, Built)] in registration order; warm: a Built timed first in every
    case and discarded (see node_harness.py). Returns (rows, error text)."""
    d = job.work / tag
    d.mkdir(parents=True, exist_ok=True)
    if warm is not None:
        modules = [(WARM, warm)] + list(modules)
        i = argv.index("--candidates") + 1
        argv = argv[:i] + [f"{WARM},{argv[i]}"] + argv[i + 1:]
    spec = {"optests": job.cfg["optests"], "modules": [[a, b.name, b.so] for a, b in modules],
            "adapters": list(adapters), "warm": WARM if warm is not None else None,
            "argv": argv + ["--out", str(d), "--tag", tag]}
    (d / "spec.json").write_text(json.dumps(spec, indent=1))
    try:
        p = subprocess.run([sys.executable, str(HERE / "node_harness.py"), str(d / "spec.json")],
                           cwd=job.cfg["optests"], env=_env(job), capture_output=True, text=True,
                           timeout=job.cfg.get("harness_timeout_s", 2700))
    except subprocess.TimeoutExpired:
        return [], TIMEOUT
    (d / "stdout.log").write_text(p.stdout)
    (d / "stderr.log").write_text(p.stderr)
    rows = [json.loads(ln) for f in sorted(d.rglob("time_*.jsonl")) for ln in f.read_text().splitlines()
            if ln.strip()]
    return rows, "" if p.returncode == 0 else f"rc {p.returncode}: {p.stderr[-1500:]}"


def edge_suite(job, cand, inc) -> list:
    d = job.work / "edge"
    d.mkdir(parents=True, exist_ok=True)
    spec = {"optests": job.cfg["optests"], "cand": [cand.name, cand.so], "inc": [inc.name, inc.so] if inc else None}
    (d / "spec.json").write_text(json.dumps(spec))
    try:
        p = subprocess.run([sys.executable, str(HERE / "node_edge.py"), str(d / "spec.json")],
                           cwd=job.cfg["optests"], env=_env(job), capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return [{"case": "edge", "set": "edge", "passed": False, "note": "edge suite timed out (hang?)"}]
    (d / "stderr.log").write_text(p.stderr)
    if p.returncode != 0:
        return [{"case": "edge", "set": "edge", "passed": False, "note": f"edge suite crashed: {p.stderr[-800:]}"}]
    return json.loads(p.stdout.strip().splitlines()[-1])


# -- modes -------------------------------------------------------------------------------------------------------------
def evaluate(job) -> dict:
    if job.mode == "bakeoff":
        return bakeoff(job)
    cand = build(job, job.cand)
    out = {"build": {"cand": built_info(cand)}, "checks": [], "timings": {}, "identity": {"ok": True, "detail": ""}}
    has_inc = (job.inc / "kernel.cu").exists()
    inc = build(job, job.inc) if has_inc else None
    if inc is not None:
        out["build"]["inc"] = built_info(inc)
    if job.mode == "compile":
        return {**out, "status": "ok" if cand.ok else "build_fail"}
    if not cand.ok:
        return {**out, "status": "build_fail", "reason": "the candidate did not build"}
    if job.mode in PROFILERS:
        mods = [("cand", cand)] + ([("base", inc)] if inc is not None and inc.ok else [])
        return {**out, "status": "ok", "profile": PROFILERS[job.mode](job, mods)}
    if inc is None or not inc.ok:
        return {**out, "status": "error", "reason": "no incumbent build to compare with"}
    if job.mode == "bench":                     # an agent's own rough timing: not a verdict, no checks
        rows, err = harness(job, [(CAND, cand), (INC, inc)],
                            harness_argv("time", "trace", job.cfg["isls"], job.cfg.get("bench_cases", "D8K_B192r129_tr,D100k_B128r112_tr"),
                                         [CAND, INC], False), "bench", warm=inc)
        if err and not rows:
            return {**out, "status": "error", "reason": err}
        merge(rows, 1, "visible", list(job.cases), job.cfg, out["timings"], out["checks"])
        return {**out, "status": "ok"}
    if job.mode != "noise":
        out["checks"] = edge_suite(job, cand, inc)
        if job.mode == "quick" or not all(c["passed"] for c in out["checks"]):
            if job.mode == "quick":
                rows, err = harness(job, [(CAND, cand), (INC, inc)],
                                    harness_argv("check", "trace", [8192], "D8K_B192r129_tr", [CAND, INC], True),
                                    "quick")
                if err and not rows:
                    out["checks"].append({"case": "D8K_B192r129_tr", "set": "visible", "passed": False, "note": err})
                else:
                    merge(rows, 0, "visible", [], job.cfg, {}, out["checks"])
            return {**out, "status": "ok"}
    return {**out, **measure(job, cand, inc)}


def measure(job, cand, inc) -> dict:
    cfg, timings, checks, all_rows = job.cfg, {}, [], []
    plan = [("visible", "trace", cfg["isls"], ",".join(job.cases), [])]
    if job.mode in ("confirm", "noise") and job.confirm.get("hidden_isls"):
        plan.append(("hidden", "sweep", job.confirm["hidden_isls"], "all", job.confirm.get("sweep_args", [])))
    # The candidate goes first in run 0 for half the jobs, so an odd number of runs carries no order bias.
    start = int(hashlib.sha1(job.id.encode()).hexdigest(), 16) % 2
    for set_, window, isls, cases, extra in plan:
        # Correctness in a process of its own: the fp32 reference's heavy GPU work perturbs whatever is timed after it.
        rows, err = harness(job, [(CAND, cand), (INC, inc)], harness_argv("check", window, isls, cases, [CAND, INC],
                                                                          True, extra), f"{set_}-check")
        if err and (CRASH.search(err) or not any(x.get("candidate") == CAND for x in rows)) and err != TIMEOUT:
            checks.append({"case": f"{set_} check", "set": set_, "passed": False, "note": err})
            return {"status": "ok", "timings": timings, "checks": checks, "identity": {"ok": True, "detail": ""}}
        bad = merge(rows, 0, set_, list(job.cases), cfg, {}, checks)
        if bad or err:
            return {"status": "error", "reason": bad or err, "timings": timings, "checks": checks}
        if not all(c["passed"] for c in checks):
            return {"status": "ok", "timings": timings, "checks": checks, "identity": {"ok": True, "detail": ""}}
        for r in range(job.repeats):
            order = [(CAND, cand), (INC, inc)] if (r + start) % 2 == 0 else [(INC, inc), (CAND, cand)]
            names = [a for a, _ in order]
            rows, err = harness(job, order, harness_argv("time", window, isls, cases, names, False, extra),
                                f"{set_}-r{r}", warm=inc)
            all_rows += rows
            if err == TIMEOUT:
                return {"status": "error", "reason": f"{set_} run {r}: {err}", "timings": timings, "checks": checks}
            if err and (CRASH.search(err) or not any(x.get("candidate") == CAND for x in rows)):
                checks.append({"case": f"{set_} run {r}", "set": set_, "passed": False, "note": err})
                return {"status": "ok", "timings": timings, "checks": checks, "identity": identity(all_rows, cand.resources)}
            bad = merge(rows, r + 1, set_, list(job.cases), cfg, timings, checks)
            if bad or err:
                return {"status": "error", "reason": bad or err, "timings": timings, "checks": checks}
            if not all(c["passed"] for c in checks):
                return {"status": "ok", "timings": timings, "checks": checks, "identity": identity(all_rows, cand.resources)}
    if job.mode in ("confirm", "noise") and cfg.get("prod"):
        add_prod(job, inc, plan, timings)
    if job.mode == "confirm":
        variants = [["--seed", str(s)] for s in job.confirm.get("check_seeds", [])]
        variants += [["--q-scale", str(q)] for q in job.confirm.get("check_q_scales", [])]
        for i, extra in enumerate(variants):
            rows, err = harness(job, [(CAND, cand), (INC, inc)],
                                harness_argv("check", "trace", cfg["isls"], ",".join(job.cases), [CAND, INC], True,
                                             extra), f"hidden-check-{i}")
            if err and not rows:
                checks.append({"case": f"hidden check {i}", "set": "hidden", "passed": False, "note": err})
            elif bad := merge(rows, 0, "hidden", [], cfg, {}, checks):
                return {"status": "error", "reason": bad, "timings": timings, "checks": checks}
    return {"status": "ok", "timings": timings, "checks": checks, "identity": identity(all_rows, cand.resources)}


def add_prod(job, inc, plan: list, timings: dict) -> None:
    """Production's time per case for the scoreboard, in a process of its own (after the warm-up slot), so its
    2-second Triton runs never sit between the two kernels being compared."""
    for set_, window, isls, cases, extra in plan:
        rows, _ = harness(job, [], harness_argv("time", window, isls, cases, [job.cfg["prod"]], False, extra),
                          f"{set_}-prod", warm=inc)
        for r in rows:
            t = timings.get(r["case"])
            if r.get("candidate") == job.cfg["prod"] and r.get("status") == "ok" and t and t["runs"]:
                t["runs"][0]["prod_us"] = r["us"]


def bakeoff(job) -> dict:
    """Every vendor in job.extra["vendors"] (ops/mv5244/vendors.toml) through the same op-test, repeated runs."""
    modules, adapters, names, status = [], [], [], {}
    for v in job.extra.get("vendors", []):
        if v["kind"] == "builtin":
            names.append(v["name"])
        elif v["kind"] == "checkpoint":
            b = build(job, HERE / v["path"])
            status[v["name"]] = "ok" if b.ok else f"build failed: {b.log[-300:]}"
            if b.ok:
                modules.append((v["name"], b))
                names.append(v["name"])
        elif v["kind"] == "source":
            for ref in v["refs"]:
                alias = f"{v['name']}@{ref[:7]}"
                try:
                    src = fetch(v["repo"], ref, v["paths"], job.cache / "vendors")
                except Exception as e:  # noqa: BLE001 - one unreachable repo must not cancel the bake-off
                    status[alias] = f"fetch failed: {type(e).__name__}: {str(e)[:300]}"
                    continue
                adapters.append([alias, str(HERE / "adapters" / f"{v['adapter']}.py"), str(src), v.get("env", {})])
                names.append(alias)
    window = job.extra.get("window", "both")
    rows, errors = [], []
    for r in range(job.repeats):
        got, err = harness(job, modules, harness_argv("time", window, job.cfg["isls"], "all", names, r == 0),
                           f"bakeoff-r{r}", adapters, warm=next((b for _, b in modules), None))
        rows += [dict(x, run=r) for x in got]
        if err:
            errors.append(f"run {r}: {err[-600:]}")
    keep = ("case", "candidate", "status", "us", "head_cos_diff_max", "err_ratio", "cos_diff", "notes", "flops_model",
            "bytes_model", "run")
    return {"status": "ok" if rows else "error", "reason": "; ".join(errors), "vendor_status": status,
            "rows": [{k: x.get(k) for k in keep} for x in rows]}


def prebuild(job) -> None:
    """Called by the node job before it takes the GPU lock: builds are CPU work and must not hold the GPU."""
    if job.mode == "bakeoff":
        return
    for d in (job.cand, job.inc):
        if (d / "kernel.cu").exists():
            build(job, d)


# -- profiling modes: L2 counters, power and clock, thread trace (agent tools and `kforge dev`) ------------------------
TCC = ("TCC_HIT_sum", "TCC_MISS_sum", "TCC_REQ_sum", "TCC_EA0_RDREQ_sum")
FINISH_GRACE_S = 120          # power: how long a runner may overrun its loop before it counts as hung


def profile_case(name: str) -> tuple:
    """D8K_B192r129_tr -> (8192, the label); D100k_B16 -> (100000, the label). k means thousands and K 1024s, as in
    the harness's case names; the runner finds the scenario by its label (trace or sweep window)."""
    m = re.fullmatch(r"D(\d+)([kK])_B\d+\w*", name)
    if not m:
        raise ValueError(f"a profile case looks like D8K_B192r129_tr or D100k_B16, not {name!r}")
    return int(m.group(1)) * (1000 if m.group(2) == "k" else 1024), name


def _runner(b, case: str, how: str, amount) -> list:
    isl, label = profile_case(case)
    return [sys.executable, str(HERE / "node_profile_run.py"), b.so, str(isl), label, how, str(amount)]


def _kernels(b) -> str:
    return "|".join(re.escape(g) for g in b.globals) or "."


def _spawn(cmd: list, job, log: Path) -> subprocess.Popen:
    """A GPU subprocess in its own process group (rocprofv3 starts the app as a child), output to `log`."""
    with open(log, "w") as f:
        return subprocess.Popen(cmd, cwd=job.cfg["optests"], env=_env(job), stdout=f, stderr=subprocess.STDOUT,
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


def counters(job, mods: list) -> dict:
    """TCC (L2) request, hit, miss and memory-read counts of one call per case, candidate and base."""
    out = {}
    for alias, b in mods:
        for case in job.extra.get("cases") or ["D8K_B192r129_tr", "D100k_B128r112_tr"]:
            d = job.work / f"ctr_{alias}_{case}"
            d.mkdir(parents=True, exist_ok=True)
            cmd = ["rocprofv3", "--pmc", *TCC, "--kernel-include-regex", _kernels(b), "-d", str(d), "-o", "run",
                   "--output-format", "csv", "--", *_runner(b, case, "once", 1)]
            err = _run_group(cmd, job, job.work / f"ctr_{alias}_{case}.log", 900)
            vals = collections.defaultdict(float)
            for f in d.rglob("*counter_collection.csv"):
                with open(f) as fh:
                    for r in csv.DictReader(fh):
                        vals[r["Counter_Name"]] += float(r["Counter_Value"])
            if not vals:
                out.setdefault(alias, {})[case] = {"error": err}
                continue
            hit, miss = vals.get("TCC_HIT_sum", 0.0), vals.get("TCC_MISS_sum", 0.0)
            out.setdefault(alias, {})[case] = {**{k: vals[k] for k in TCC if k in vals},
                                              "l2_hit_rate": hit / (hit + miss) if hit + miss else None}
    return out


def _smi(gpu: int) -> tuple:
    """(socket watts, mean GFX clock MHz over the XCDs) from one amd-smi sample."""
    p = subprocess.run(["amd-smi", "metric", "-g", str(gpu), "--power", "--clock"], capture_output=True, text=True,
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


def power(job, mods: list) -> dict:
    """Socket power and GFX clock while each module runs back to back on one case, two rounds in alternating order.
    At the 750 W cap the time follows energy: a change that lowers the clock spends more energy per cycle."""
    case = (job.extra.get("cases") or ["D8K_B192r129_tr"])[0]
    secs = float(job.extra.get("seconds", 12))
    try:
        smi, note = gpu.smi_index(job.gpu), ""
    except Exception as e:  # noqa: BLE001 - sample by the HIP number, and say so
        smi, note = job.gpu, f"amd-smi number of HIP GPU {job.gpu} unknown ({e}); sampled amd-smi GPU {job.gpu}"
    out = {alias: {"case": case, "watts": [], "mhz": [], "us_per_call": []} for alias, _ in mods}
    for rnd in range(2):
        for alias, b in (mods if rnd == 0 else list(reversed(mods))):
            log = job.work / f"power_{alias}_{rnd}.log"
            p = _spawn(_runner(b, case, "loop", secs), job, log)
            try:
                deadline = time.time() + 900               # input building and warm-up
                while p.poll() is None and "start" not in _text(log) and time.time() < deadline:
                    time.sleep(0.5)
                if "start" not in _text(log):
                    out[alias]["error"] = "the runner never started its loop: " + _text(log)[-600:]
                    continue
                t0 = time.time()
                time.sleep(3)                               # let the clock settle at the cap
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
            v[k] = round(sum(v[k]) / len(v[k]), 1) if v[k] else None
        if note:
            v["note"] = note
    time.sleep(6)       # the GPU-busy reading lags: let our own load decay before the job's co-tenant check
    return out


def trace(job, mods: list) -> dict:
    """Thread trace of one call (D8K_B192r129_tr unless --cases says otherwise), summarized per loop pass and tile."""
    case = (job.extra.get("cases") or ["D8K_B192r129_tr"])[0]
    lib = job.cfg.get("att_decoder")
    if not lib:
        return {"error": "this host has no att_decoder path in its op config (hosts.toml)"}
    out = {}
    for alias, b in mods:
        d = job.work / f"att_{alias}"
        d.mkdir(parents=True, exist_ok=True)
        cmd = ["rocprofv3", "--att", "--att-library-path", lib, "--att-activity", "10", "--kernel-include-regex",
               _kernels(b), "-d", str(d), "--", *_runner(b, case, "once", 1)]
        err = _run_group(cmd, job, job.work / f"att_{alias}.log", 1500)
        stats = sorted(d.rglob("stats_*.csv"), key=lambda f: f.stat().st_size)
        if not stats:
            out[alias] = {"error": err}
            continue
        out[alias] = {"case": case, **att.summarize(stats[-1])}
    return out


PROFILERS = {"counters": counters, "power": power, "trace": trace}
