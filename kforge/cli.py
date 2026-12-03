"""kforge command line. Run `kforge -h` for the list; the README walks through a run."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tomllib
from collections import Counter
from pathlib import Path

from . import evaluate, harvest, inbox, knowledge, museum, profile, publish, report, selftest, side
from .config import Beam, RunCfg, _beam, load_hosts, load_op, load_run
from .loop import Loop, _alive, init_run
from .node import isa
from .prompt import render_board
from .transport import make_transport

REPO = Path(os.environ.get("KFORGE_REPO") or Path(__file__).resolve().parents[1])
DEFAULT_BEAMS = [Beam("exploit", "exploit", 2, "small focused changes to the incumbent"),
                 Beam("near-miss", "near_miss", 1, "finish what a near-miss started")]


def run_dir(name: str) -> Path:
    """A run by name (REPO/runs/NAME) or by path (a run kept in another worktree, e.g. for publish from main)."""
    d = Path(name).expanduser().resolve()
    if not (d / "run.toml").exists():
        d = (REPO / "runs" / name).resolve()
    if not (d / "run.toml").exists():
        sys.exit(f"no run {name!r} (expected {d}/run.toml); create it with `kforge init-run`")
    return d


def op_beams(op: str) -> list:
    path = REPO / "ops" / op / "beams.toml"
    if not path.exists():
        return DEFAULT_BEAMS
    with open(path, "rb") as f:
        return [_beam(b, path) for b in tomllib.load(f)["beams"]]


# -- runs
def cmd_init_run(a):
    load_op(REPO, a.op)
    load_hosts(REPO)[a.host]
    cfg = RunCfg(name=a.run, op=a.op, host=a.host, beams=op_beams(a.op), model=a.model, effort=a.effort,
                 budget_usd=a.budget, parallel=a.parallel)
    init_run(REPO, REPO / "runs" / a.run, cfg)
    print(f"created runs/{a.run}/run.toml (edit beams there; it is re-read before every attempt)")


def cmd_run(a):
    Loop(REPO, run_dir(a.run)).run(a.attempts)


def cmd_noise(a):
    d = run_dir(a.run)
    pid = d / "loop.pid"
    if pid.exists() and _alive(int(pid.read_text() or 0)):
        sys.exit(f"a loop runs for {a.run} (pid {pid.read_text()}); stop it first: calibration rewrites the run's state")
    print(json.dumps(Loop(REPO, d).calibrate(), indent=1))


def cmd_status(a):
    d = run_dir(a.run)
    loop = Loop(REPO, d)
    st, rows = loop.ledger.state(), loop.ledger.rows()
    inc = st["incumbent"]
    print(f"run {a.run}: op {loop.cfg.op} on {loop.cfg.host}; incumbent {inc['id']} ({inc['dir']})")
    print(render_board(inc.get("board", [])))
    print(f"\n{len(rows)} attempts, {st['promotions']} promotions, {st['since_promotion']} since the last one; "
          f"verdicts {dict(Counter(r['verdict'] for r in rows))}; cost ${sum(r.get('cost_usd') or 0 for r in rows):.2f}")
    flags = [f for f in ("PAUSE", "STOP") if (d / f).exists()]
    pending = [i for i in inbox.items(d) if i.kind != "note" and i.id not in st["inbox_done"]]
    pid_file = d / "loop.pid"
    running = pid_file.exists() and _alive(int(pid_file.read_text().strip() or 0))
    print(f"flags: {flags or 'none'}; inbox pending: {len(pending)}; loop running: {running}")
    tsv = d / "results.tsv"
    if tsv.exists():
        print("\n" + "\n".join(tsv.read_text().splitlines()[-a.last - 1:]))


def cmd_inbox(kind):
    def go(a):
        d = run_dir(a.run)
        waive = getattr(a, "waive", None)
        if waive is not None and not waive.strip():
            sys.exit("--waive-complexity needs a reason")
        p = inbox.add(d, kind, " ".join(a.text) if isinstance(a.text, list) else (a.text or ""),
                      Path(a.file) if getattr(a, "file", None) else None, waive)
        print(f"queued {kind}: {p.name}")
    return go


def cmd_flag(name, present):
    def go(a):
        f = run_dir(a.run) / name
        if present:
            f.touch()
        else:
            f.unlink(missing_ok=True)
        print(f"{name} {'set' if present else 'cleared'} for {a.run}")
    return go


# -- the attempt wrappers (./compile and ./check inside an attempt directory)
TOOL_TIMEOUT_S = 540        # under the agent's 10-minute Bash limit; the node gives up waiting for the GPU sooner


def _attempt_job(a, mode: str, extra: dict | None = None) -> dict:
    """An agent's tool call. Only run-owned files are trusted: the agent can write anything in its attempt dir."""
    run, adir = Path(a.run).resolve(), Path(a.attempt).resolve()
    meta = run / "meta" / f"{adir.name}.json"
    if adir.parent != run / "attempts" or not meta.exists():
        sys.exit(f"{adir} is not an attempt directory of run {run}")
    loop = Loop(run.parent.parent, run)
    n = len(list((adir / "eval").glob(f"{mode}-*"))) if (adir / "eval").exists() else 0
    return evaluate.submit(run.parent.parent, loop.op, loop.host, f"{run.name}-{adir.name}-{mode}{n}", mode, adir,
                           Path(json.loads(meta.read_text())["parent_dir"]), adir / "eval" / f"{mode}-{n}",
                           list(loop.op.target_cases), 1, poll_s=5, timeout_s=TOOL_TIMEOUT_S, extra=extra)


def cmd_compile(a):
    res = _attempt_job(a, "compile")
    b = res.get("build", {})
    if res.get("status") not in ("ok", "build_fail"):
        sys.exit(f"compile job {res.get('status')}: {str(res.get('reason'))[:2000]}")
    if not b.get("cand", {}).get("ok"):
        print("BUILD FAILED\n" + (b.get("cand", {}).get("log") or res.get("reason") or ""))
        sys.exit(1)
    print("Your kernel:\n" + isa.table(b["cand"].get("resources", {})))
    if b.get("inc", {}).get("resources"):
        print("\nParent:\n" + isa.table(b["inc"]["resources"]))


def cmd_check(a):
    res = _attempt_job(a, "quick")
    if res.get("status") != "ok":
        print(f"check job {res.get('status')}: {str(res.get('reason'))[:3000]}")
        sys.exit(1)
    if not res.get("build", {}).get("cand", {}).get("ok", True):
        print("BUILD FAILED\n" + res["build"]["cand"].get("log", ""))
        sys.exit(1)
    bad = 0
    for k in res.get("checks", []):
        bad += not k.get("passed")
        hd = k.get("head_cos_diff_max")
        print(f"{'PASS' if k.get('passed') else 'FAIL'} {k['case']}: {k.get('note', '')}"
              + (f" head_cos_diff_max {hd:.2e}" if hd is not None else ""))
    print("ALL PASS" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)


def cmd_bench(a):
    res = _attempt_job(a, "bench")
    if res.get("status") != "ok":
        print(f"bench job {res.get('status')}: {str(res.get('reason'))[:2000]}")
        sys.exit(1)
    if not res.get("build", {}).get("cand", {}).get("ok", True):
        print("BUILD FAILED\n" + res["build"]["cand"].get("log", ""))
        sys.exit(1)
    print("Rough timing, one run, for your own exploration only (the evaluator decides with more runs and cases):")
    for case, t in res.get("timings", {}).items():
        r = t["runs"][0]
        print(f"{case}: yours {r['cand_us']:.1f} us, parent {r['inc_us']:.1f} us, speedup {r['inc_us'] / r['cand_us']:.3f}x")


def _profile_extra(a) -> dict:
    extra = {}
    if getattr(a, "cases", None):
        extra["cases"] = [c.strip() for c in a.cases.split(",") if c.strip()]
    if getattr(a, "seconds", None):
        extra["seconds"] = a.seconds
    if getattr(a, "mode", None) == "roofline":
        extra["regime"] = a.regime
        if getattr(a, "trace_only", ""):
            extra["trace_only"] = a.trace_only
    return extra


def cmd_profile(mode: str):
    def go(a):
        res = _attempt_job(a, mode, _profile_extra(a))
        print(profile.render(mode, res))
        prof = res.get("profile") or {}
        if res.get("status") != "ok" or "error" in prof or "error" in (prof.get("cand") or {}):
            sys.exit(1)
    return go


def cmd_dev(a):
    from . import dev
    dev.run(REPO, a.op, a.host, a.mode, Path(a.cand), Path(a.base), a.repeats, gate=not a.no_gate,
            extra=_profile_extra(a))


# -- hosts and knowledge
def cmd_sync(a):
    host = load_hosts(REPO)[a.host]
    t = make_transport(host)
    pkg = evaluate.ensure_package(REPO, host, t)
    print(f"package at {host.name}:{pkg}")
    for op in a.op or []:
        remote = t.check(f"{host.env + '; ' if host.env else ''}cd {pkg} && {host.python} -m kforge.node sha {op}")
        local = evaluate.evaluator_sha(REPO, op)
        print(f"{op}: evaluator {remote.strip()} (local {local}) {'OK' if remote.strip() == local else 'MISMATCH'}")


def cmd_report(a):
    print(report.write(run_dir(a.run)))


def cmd_publish(a):
    print(publish.publish(REPO, run_dir(a.run), a.checkpoint, a.name))


def cmd_repro(a):
    ckpt = Path(a.checkpoint).resolve()
    op = load_op(REPO, ckpt.parents[1].name)
    md = publish.repro(REPO, op, load_hosts(REPO)[a.host], ckpt, Path(a.against) if a.against else None, a.repeats)
    print(md.read_text())


def cmd_harvest(a):
    print(harvest.run(REPO, load_op(REPO, a.op), load_hosts(REPO)[a.host], a.repeats, a.window).read_text())


def cmd_selftest(a):
    rows, md = selftest.run(REPO, load_op(REPO, a.op), load_hosts(REPO)[a.host])
    print(md.read_text())
    sys.exit(0 if all(r["ok"] for r in rows) else 1)


def _side(kind: str, inputs: dict, work: Path, model: str, a) -> Path:
    res = side.run(REPO, kind, inputs, work, model, a.effort, a.budget)
    if not (work / "OUTPUT.md").exists() and not (work / "lessons").exists():
        sys.exit(f"the {kind} agent wrote nothing ({res.error or 'no error reported'}); transcript in {work}")
    return work


def cmd_advise(a):
    d = run_dir(a.run)
    work = _side("advise", side.run_inputs(REPO, d), d / "side" / f"advise-{side.stamp()}", load_run(d).model, a)
    dest = d / "proposals" / f"{work.name}.md"
    dest.parent.mkdir(exist_ok=True)
    shutil.copyfile(work / "OUTPUT.md", dest)
    print(dest.read_text() + f"\n(saved to {dest}; paste the beams you want into {d / 'run.toml'})")


def cmd_distill(a):
    d = run_dir(a.run)
    work = _side("distill", side.run_inputs(REPO, d), d / "side" / f"distill-{side.stamp()}", load_run(d).model, a)
    dest = REPO / "knowledge" / "lessons" / "drafts" / f"{a.run}-{work.name}"
    dest.mkdir(parents=True)
    for p in sorted((work / "lessons").glob("*.md")) if (work / "lessons").exists() else []:
        shutil.copyfile(p, dest / p.name)
    print(f"lesson drafts in {dest} (review, then move the good ones to knowledge/lessons/):")
    for p in sorted(dest.glob("*.md")):
        print(f"- {p.name}")


def cmd_scout(a):
    work = _side("scout", side.op_inputs(REPO, a.op), REPO / "runs" / "_scout" / f"{a.op}-{side.stamp()}", "opus", a)
    dest = REPO / "ops" / a.op / "scout" / work.name
    shutil.copytree(work, dest, ignore=shutil.ignore_patterns("inputs", "transcript.jsonl", "TASK.md"))
    print(f"proposals in {dest}: OUTPUT.md + adapters/ (review, then merge into vendors.toml and adapters/)")


def cmd_museum_index(a):
    print(museum.write_index(REPO))


def cmd_knowledge_fetch(a):
    print("fetched:", ", ".join(knowledge.fetch(REPO)) or "nothing (no sources.toml entries)")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="kforge", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_, *args):
        p = sub.add_parser(name, help=help_)
        for spec in args:
            names, kw = spec if isinstance(spec, tuple) else ((spec,), {})
            p.add_argument(*names, **kw)
        p.set_defaults(fn=fn)
        return p

    add("init-run", cmd_init_run, "create runs/RUN from an op and a host", "run",
        (("--op",), {"required": True}), (("--host",), {"required": True}), (("--model",), {"default": "opus"}),
        (("--effort",), {"default": "high"}), (("--budget",), {"type": float, "default": 5.0}),
        (("--parallel",), {"type": int, "default": 1}))
    add("run", cmd_run, "run the loop", "run", (("--attempts",), {"type": int, "default": None}))
    add("status", cmd_status, "scoreboard, verdict counts, recent attempts", "run",
        (("--last",), {"type": int, "default": 10}))
    add("noise", cmd_noise, "A/A calibration of the incumbent (noise per case, scoreboard)", "run")
    add("idea", cmd_inbox("idea"), "queue one human-beam attempt with this idea", "run",
        (("text",), {"nargs": "+"}))
    add("note", cmd_inbox("note"), "add a note every later prompt shows", "run", (("text",), {"nargs": "+"}))
    add("try", cmd_inbox("try"), "evaluate your own kernel file as an attempt", "run", "file",
        (("--note",), {"dest": "text", "default": "hand-written kernel"}),
        (("--waive-complexity",), {"dest": "waive", "default": None, "metavar": "REASON",
                                   "help": "judge without the per-line bar; the reason is kept in the ledger"}))
    add("pause", cmd_flag("PAUSE", True), "send no GPU job and start no attempt until `resume`; an agent working "
        "now finishes, and its kernel waits", "run")
    add("resume", cmd_flag("PAUSE", False), "continue a paused run", "run")
    add("stop", cmd_flag("STOP", True), "end the loop after the attempts in flight", "run")
    tool = ((("--run",), {"required": True}), (("--attempt",), {"required": True}))
    add("compile", cmd_compile, "(agent tool) build on the GPU host, print the ISA table", *tool)
    add("check", cmd_check, "(agent tool) correctness on small cases", *tool)
    add("bench", cmd_bench, "(agent tool) rough timing against the parent on two cases", *tool)
    prof = ((("--cases",), {"default": None, "help": "comma-separated case names as the scoreboard shows them"}),
            (("--seconds",), {"type": float, "default": None, "help": "power: seconds per kernel per round"}))
    add("counters", cmd_profile("counters"), "(agent tool) L2 counters of your kernel and the parent", *tool, *prof)
    add("power", cmd_profile("power"), "(agent tool) watts, GFX clock and time per call, yours and the parent's",
        *tool, *prof)
    add("trace", cmd_profile("trace"), "(agent tool) thread-trace summary of yours and the parent (one case)",
        *tool, *prof)
    add("dev", cmd_dev, "fast dev loop outside any run: compile / check / bench / explore a kernel dir against another",
        (("mode",), {"choices": ("compile", "check", "bench", "explore", "counters", "power", "trace", "roofline")}),
        "cand", "base", (("--op",), {"required": True}), (("--host",), {"required": True}),
        (("--repeats",), {"type": int, "default": 2}), *prof,
        (("--regime",), {"choices": ("replay", "warm", "first"), "default": "replay",
                         "help": "roofline: which call is traced: a call inside a replayed graph (replay), an eager "
                                 "call after warm-up calls (warm), or the first call of the process (first)"}),
        (("--trace-only",), {"default": "", "help": "roofline: trace only the kernels whose name matches this regular "
                                                   "expression; the others still run, untraced (a traced dispatch "
                                                   "slows the start of the dispatch after it)"}),
        (("--no-gate",), {"action": "store_true", "help": "skip the GPU idle gate (shared GPU: a rough signal only)"}))
    add("sync", cmd_sync, "push the evaluator snapshot to a host, compare evaluator hashes", "host",
        (("--op",), {"action": "append"}))
    add("report", cmd_report, "write runs/RUN/report.md (scoreboard, promotions, predictions vs results)", "run")
    add("publish", cmd_publish, "copy a run checkpoint into ops/<op>/checkpoints with README, diff, repro.sh", "run",
        "checkpoint", (("--name",), {"default": None, "help": "words for the published name (default: the run "
                                                              "checkpoint's)"}))
    add("repro", cmd_repro, "re-measure a checkpoint (confirm stage) against its predecessor", "checkpoint",
        (("--host",), {"required": True}), (("--against",), {"default": None}),
        (("--repeats",), {"type": int, "default": None, "help": "default: the op's confirm_repeats"}))
    add("harvest", cmd_harvest, "vendor bake-off from ops/<op>/vendors.toml; writes a leaderboard", "op",
        (("--host",), {"required": True}), (("--repeats",), {"type": int, "default": 3}),
        (("--window",), {"default": "both", "choices": ("trace", "sweep", "both")}))
    add("selftest", cmd_selftest, "check the evaluator against known-bad mutants (ops/<op>/selftest.toml)", "op",
        (("--host",), {"required": True}))
    side_args = ((("--effort",), {"default": "max"}), (("--budget",), {"type": float, "default": 10.0}))
    add("advise", cmd_advise, "a stronger-effort agent proposes new beams for a stalled run", "run", *side_args)
    add("distill", cmd_distill, "draft lesson cards from a run into knowledge/lessons/drafts/", "run", *side_args)
    add("scout", cmd_scout, "search vendor repos for more candidates; drafts vendors.toml entries and adapters",
        "op", *side_args)
    add("museum-index", cmd_museum_index, "regenerate museum/INDEX.md and index.json")
    add("knowledge-fetch", cmd_knowledge_fetch, "fetch the pinned external corpora into third_party/")
    return ap


def main(argv=None) -> None:
    a = parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
