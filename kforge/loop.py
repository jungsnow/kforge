"""The run loop: schedule, one agent attempt, evaluate, decide, promote, log. Code owns every step but the edit."""
from __future__ import annotations

import dataclasses
import difflib
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from fnmatch import fnmatch
from pathlib import Path

from . import agent, evaluate, inbox, knowledge
from .beams import CORRECT, MAX_EXPAND, near_misses, pick_beam, pick_parent, stack_candidates
from .config import Beam, RunCfg, load_hosts, load_op, load_run, write_run
from .decide import Verdict, bar as bar_of, decide, equal_tol, geomean, median, speedups
from .ledger import Ledger
from .node import isa
from .prompt import PROFILE_TOOLS, TOOLS, PromptCtx, build_task

BURY = ("check_fail", "regress", "neutral")      # evidence that an idea does not work; never inconclusive results
                                                 # (structural beams: only check_fail; slower steps are their lineage)
POLL_S = 10
BUSY = ("gpu_busy", "contaminated")              # someone else's work: evaluate the same candidate again later
DRIFT = 0.06                                     # incumbent slower than calibrated by this much: contention


@dataclass
class Task:
    beam: Beam
    parent: dict
    idea: str = ""
    file: Path | None = None        # a person's kernel to evaluate as is (kforge try)
    item: str | None = None         # inbox item id: requeued if the attempt dies of an infrastructure failure
    inc: dict | None = None         # the incumbent when the task was made: the attempt is judged against it
    waive: str | None = None        # operator's reason to judge a hand-written kernel without the per-line bar
    stack: tuple = ()               # stack beam: the near-miss attempt ids to combine
    plan_step: int | None = None    # planned structural beam: the step this attempt takes


def plan_of(state: dict, beam: str) -> dict:
    """A planned beam's progress: {"step": next step index, "head": the row that did the last step}."""
    p = state.get("plans", {}).get(beam, {"step": 0, "head": None})
    return p if isinstance(p, dict) else {"step": int(p), "head": None}


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def loc(text: str, python: bool = False) -> int:
    """Lines of code: comments and blank lines are free, so the simplicity rule never punishes explanation.
    C-style comments for kernels (`#pragma` is code there), `#` comments for Python."""
    n, in_block = 0, False
    for ln in text.splitlines():
        s = ln.strip()
        if python:
            n += bool(s) and not s.startswith("#")
            continue
        if in_block:
            if "*/" not in s:
                continue
            in_block, s = False, s.split("*/", 1)[1].strip()
        if s.startswith("/*"):
            if "*/" not in s[2:]:
                in_block = True
                continue
            s = s[2:].split("*/", 1)[1].strip()
        n += bool(s) and not s.startswith("//")
    return n


def diff(old_dir: Path, new_dir: Path, files) -> tuple:
    """(added lines of code, unified diff) of new_dir against old_dir over the editable files."""
    dlines, patch = 0, []
    for f in files:
        a = (old_dir / f).read_text() if (old_dir / f).exists() else ""
        b = (new_dir / f).read_text() if (new_dir / f).exists() else ""
        dlines += loc(b, f.endswith(".py")) - loc(a, f.endswith(".py"))
        patch += difflib.unified_diff(a.splitlines(True), b.splitlines(True), f"a/{f}", f"b/{f}")
    return dlines, "".join(patch)


def board(result: dict, key: str = "inc_us") -> list:
    """Per visible case: median time of one side (the new incumbent is the candidate of its confirm result),
    production time, speed of light, and the host that measured it."""
    out = []
    for case, t in result.get("timings", {}).items():
        if t.get("hidden") or not t.get("runs"):
            continue
        us = median([r[key] for r in t["runs"]])
        prod = [r["prod_us"] for r in t["runs"] if r.get("prod_us")]
        out.append({"case": case, "target": bool(t.get("target")), "us": us, "host": result.get("host"),
                    "prod_us": median(prod) if prod else None, "sol_us": t.get("sol_us")})
    return out


def score_us(result: dict, key: str = "cand_us") -> float | None:
    """Geomean of median target-case times: comparable across attempts, unlike speedups vs moving incumbents."""
    meds = [median([r[key] for r in t["runs"]]) for t in result.get("timings", {}).values()
            if t.get("target") and t.get("runs")]
    return geomean(meds) if meds else None


def hidden_alias(result: dict) -> dict:
    """Case names an agent must not see -> hidden-N. A name that also appears as a visible case (the hidden checks
    rerun the visible trace steps with other seeds) stays: agents know it already."""
    visible = {c for c, t in result.get("timings", {}).items() if not t.get("hidden")}
    visible |= {k["case"] for k in result.get("checks", []) if k.get("set") in ("visible", "edge")}
    hidden = {c for c, t in result.get("timings", {}).items() if t.get("hidden")}
    hidden |= {k["case"] for k in result.get("checks", []) if k.get("set") == "hidden"}
    return {c: f"hidden-{i + 1}" for i, c in enumerate(sorted(hidden - visible))}


def scrub(v: Verdict, alias: dict) -> Verdict:
    """The verdict as agents may read it: hidden case names replaced in reasons and per-case speedups."""
    def fix(text: str) -> str:
        for name, a in sorted(alias.items(), key=lambda x: -len(x[0])):
            text = text.replace(name, a)
        return text
    return Verdict(v.verdict, v.objective, {alias.get(c, c): x for c, x in v.per_case.items()},
                   [fix(r) for r in v.reasons])


def slug(text: str, n: int = 32) -> str:
    """Directory-safe name from the first words of an idea, cut at a word boundary."""
    out = ""
    for w in re.sub(r"[^a-z0-9]+", " ", text.lower()).split():
        if len(out) + len(w) + 1 > n:
            break
        out = f"{out}-{w}" if out else w
    return out or "change"


def init_run(repo: Path, run_dir: Path, cfg: RunCfg) -> None:
    """A new run starts from the op's starting checkpoint as the incumbent."""
    if (Path(run_dir) / "run.toml").exists():
        raise FileExistsError(f"{run_dir} already has a run.toml")
    write_run(run_dir, cfg)
    op = load_op(repo, cfg.op)
    led = Ledger(run_dir)
    led.update_state(lambda s: s.update(incumbent={"id": f"ckpt-{op.start.name}", "dir": str(op.start)}))
    seed = op.root / "seed_graveyard.md"           # dead ends measured before kforge (by people or other sessions)
    if seed.exists():
        led.bury_lines([ln for ln in seed.read_text().splitlines() if ln.startswith("- ")])


class Loop:
    def __init__(self, repo: Path, run_dir: Path, submit=None, agent_fn=None, reachable=None):
        self.repo, self.dir = Path(repo), Path(run_dir)
        self.ledger = Ledger(self.dir)
        self.submit = submit or self._remote_submit
        self.agent_fn = agent_fn or self._claude
        self.reachable = reachable or self._host_ready
        self.sched = threading.RLock()       # scheduling and promotion
        self.gpu = threading.Lock()          # one evaluation at a time per run (the node also flocks the GPU)
        self.busy_wait_s, self.busy_tries = 300, 12     # a GPU taken by someone else: up to an hour of retries
        self.poll_s = POLL_S                 # run() sets it; waits inside an attempt poll STOP / PAUSE this often
        self.failures = 0                    # consecutive infrastructure failures, for the backoff
        self._good, self._warned = {}, {}

    # -- config, re-read on every use so a person can edit run.toml mid-run; a bad edit keeps the last good one
    def _keep(self, name: str, load):
        try:
            value = load()
        except Exception as e:  # noqa: BLE001 - a typo saved mid-run must not end the run
            if name not in self._good:
                raise
            msg = f"{name} unreadable ({type(e).__name__}: {e}); keeping the last good one"
            if self._warned.get(name) != msg:
                self.log(msg)
                self._warned[name] = msg
            return self._good[name]
        self._good[name] = value
        self._warned.pop(name, None)
        return value

    @property
    def cfg(self):
        return self._keep("run.toml", lambda: load_run(self.dir))

    @property
    def op(self):
        return self._keep("op.toml", lambda: load_op(self.repo, self.cfg.op))

    @property
    def host(self):
        return self._keep("hosts.toml", lambda: load_hosts(self.repo)[self.cfg.host])

    def path(self, d: str) -> Path:
        return Path(d) if Path(d).is_absolute() else self.dir / d

    def log(self, msg: str) -> None:
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(self.dir / "loop.log", "a") as f:
            f.write(line + "\n")

    # -- the two outside actors
    def _remote_submit(self, job_id, mode, cand, inc, out_dir, cases, repeats) -> dict:
        return evaluate.submit(self.repo, self.op, self.host, job_id, mode, cand, inc, out_dir, cases, repeats)

    def _claude(self, adir: Path, cfg, ro_dirs: list) -> agent.AgentResult:
        cmd = agent.command(cfg.model, cfg.effort, cfg.budget_usd, ro_dirs, wrappers=tuple(self.wrappers().values()))
        return agent.run(cmd, adir, cfg.agent_timeout_s, adir / "transcript.jsonl")

    def _host_ready(self) -> bool:
        """Reachable, and its GPU idle by the host's gate limits (someone else's job means: wait, spend nothing)."""
        host = self.host
        if not evaluate.reachable(host):
            return False
        if self.gpu.locked():                # our own evaluation is on the GPU: not a co-tenant
            return True
        ok, st = evaluate.gpu_ready(self.repo, host)
        if not ok and st != getattr(self, "_last_busy", None):
            self.log(f"GPU {host.gpu} on {host.name} not idle: {st}")
            self._last_busy = st
        return ok

    def ro_dirs(self) -> list:
        return [self.repo / d for d in ("museum", "knowledge", "third_party") if (self.repo / d).exists()]

    def evaluate(self, mode: str, cand: Path, inc: Path | None, tag: str, repeats: int, pinned: bool = True,
                 board: list | None = None) -> dict:
        """One node job; if the GPU is busy with someone else's work, the same candidate waits and tries again.
        pinned=False is for calibration, which re-pins the evaluator and the incumbent's times itself. `board` is the
        calibrated scoreboard of the incumbent `inc` holds (default: the run's current one)."""
        for attempt in range(1, self.busy_tries + 1):
            self.wait_while_paused(self.poll_s)           # a paused run sends no job; the attempt waits for resume
            if (self.dir / "PAUSE").exists():             # stopped while paused: send nothing more
                return {"status": "error", "reason": "the run was stopped while paused; no job sent"}
            if attempt > 1 and self.stopped():
                return res
            out = (cand if mode != "noise" else self.dir) / "eval" / f"{mode}-{tag}-{attempt}"
            job_id = f"{self.dir.name}-{tag}-{mode}-{attempt}-{datetime.now().strftime('%H%M%S')}"
            host = self.cfg.host                  # stamped on the result: noise and times belong to one GPU
            with self.gpu:
                self.log(f"{tag}: {mode} on {host}" + (f" (try {attempt})" if attempt > 1 else ""))
                res = dict(self.submit(job_id, mode, cand, inc, out, list(self.op.target_cases), repeats), host=host)
            res = self.sanity(res, pinned, board)
            if res.get("status") not in BUSY or self.stopped() or attempt == self.busy_tries:
                return res
            self.log(f"{tag}: {res['status']} ({str(res.get('reason'))[:160]}); retrying in {self.busy_wait_s} s")
            deadline = time.time() + self.busy_wait_s
            while time.time() < deadline and not self.stopped() and not (self.dir / "PAUSE").exists():
                time.sleep(min(self.poll_s, max(0.0, deadline - time.time())))
        return res

    def sanity(self, res: dict, pinned: bool = True, board: list | None = None) -> dict:
        """Results the run must not decide on: from another evaluator or harness than the run was calibrated with
        (unless calibrating), from another host than the scoreboard, missing a target case, or with the incumbent
        drifting from its calibrated time (a co-tenant's burst inside a job slows every kernel in it; the
        before/after checks cannot see it). `board` is the scoreboard of the incumbent the job timed; calibration has
        none and is checked against the op's cases."""
        if res.get("status") != "ok":
            return res
        st = self.ledger.state()
        if pinned:
            for key in ("evaluator_sha", "harness_sha"):
                if st.get(key) and res.get(key) and res[key] != st[key]:
                    return {"status": "invalid", "reason": f"{key} {res[key]} is not the run's {st[key]}: the "
                                                           f"evaluator or the harness changed; recalibrate with "
                                                           f"`kforge noise`"}
        ref = board if board is not None else (st["incumbent"].get("board", []) if pinned else [])
        others = {b.get("host") for b in ref} - {None, res.get("host")}
        if res.get("host") and others:
            return {"status": "error", "reason": f"ran on {res['host']}, but its scoreboard was measured on "
                                                 f"{', '.join(sorted(others))}: the run changed hosts; the loop "
                                                 f"recalibrates before its next attempt"}
        board_us = {b["case"]: b["us"] for b in ref if b.get("target")}
        timings = res.get("timings") or {}
        if board_us:
            missing = sorted(c for c in board_us if c not in timings)
        else:
            missing = [p for p in self.op.target_cases if not any(fnmatch(c, p) for c in timings)]
        if missing:
            return dict(res, status="error", reason=f"target cases missing from the result: {missing}")
        if not board_us:
            return res
        drift = [median([r["inc_us"] for r in t["runs"]]) / board_us[c] - 1
                 for c, t in timings.items() if c in board_us and t.get("runs")]
        if drift and median(drift) > DRIFT:
            return dict(res, status="contaminated",
                        reason=f"incumbent ran {median(drift):+.1%} against its calibration: GPU contention?")
        return res

    # -- calibration: A/A against itself gives the noise per case and the scoreboard
    def calibrate(self) -> dict:
        self.wait_for_host()
        op, inc = self.op, self.ledger.state()["incumbent"]
        res = self.evaluate("noise", self.path(inc["dir"]), self.path(inc["dir"]), "aa", op.gates.confirm_repeats,
                            pinned=False)
        if res.get("status") != "ok":
            raise RuntimeError(f"calibration failed: {res.get('status')}: {str(res.get('reason'))[:500]}")
        # twice the median deviation: one clock step in one run must not widen a case's tolerance for the whole run
        noise = {c: 2 * median([abs(s - 1) for s in runs]) for c, runs in speedups(res["timings"]).items() if runs}
        isa_text = isa.table(res.get("build", {}).get("inc", {}).get("resources", {}))

        def save(s):
            s["noise"] = noise
            s["evaluator_sha"], s["harness_sha"] = res.get("evaluator_sha"), res.get("harness_sha")
            s["incumbent"].update(board=board(res), score_us=score_us(res, "inc_us"), isa=isa_text)
            s["incumbent"].setdefault("perf_id", s["incumbent"]["id"])

        self.ledger.update_state(save)
        self.log(f"calibrated: noise {json.dumps({k: round(v, 4) for k, v in noise.items()})}")
        return noise

    def ensure_calibrated(self) -> None:
        """Calibrate when the run has no scoreboard yet, or when run.toml names another host than the one that
        measured it (a scoreboard from before hosts were recorded is kept)."""
        with self.sched:
            b = self.ledger.state()["incumbent"].get("board")
            others = {x.get("host") for x in b or []} - {None, self.cfg.host}
            if others:
                self.log(f"the run moved from {', '.join(sorted(others))} to {self.cfg.host}: recalibrating")
            if not b or others:
                self.calibrate()

    # -- scheduling
    def next_task(self) -> Task:
        with self.sched:
            cfg, st = self.cfg, self.ledger.state()
            inc = st["incumbent"]
            if st.get("pending_tidy"):
                self.ledger.update_state(lambda s: s.pop("pending_tidy", None))
                return Task(Beam("tidy", "tidy"), inc, inc=dict(inc))
            done = set(st["inbox_done"])
            for item in inbox.items(self.dir):
                if item.kind == "note" or item.id in done:
                    continue
                self.ledger.update_state(lambda s, i=item.id: s["inbox_done"].append(i))
                file = self.dir / "inbox" / item.file if item.file else None
                return Task(Beam("human", "human"), inc, idea=item.text, file=file, item=item.id, inc=dict(inc),
                            waive=item.waive if file else None)
            rows = self.ledger.rows()
            bar = bar_of(self.op.gates, self._target_noise(), self.op.gates.repeats)   # decide()'s explore bar
            stack = stack_candidates(rows, st["expanded"], set(st.get("stacked", [])), self._ancestry(inc["id"]),
                                     bar) if any(b.kind == "stack" for b in cfg.beams) else []
            avail = {b.name for b in cfg.beams
                     if b.kind in ("exploit", "structural") or (b.kind == "near_miss" and near_misses(rows, st["expanded"]))
                     or (b.kind == "stack" and stack)}
            swrr = dict(st["swrr"])
            beam = pick_beam(cfg.beams, swrr, avail)
            plan = plan_of(st, beam.name) if beam.kind == "structural" and beam.steps else None
            parent = pick_parent(beam, rows, inc, st["expanded"], plan)
            ids = tuple(r["id"] for r in stack) if beam.kind == "stack" else ()

            def save(s):
                s["swrr"] = swrr
                if beam.kind == "near_miss":
                    s["expanded"][parent["id"]] = s["expanded"].get(parent["id"], 0) + 1
                if ids:                                    # stacked once: a parallel attempt must not stack them too
                    s.setdefault("stacked", []).extend(ids)

            self.ledger.update_state(save)
            return Task(beam, parent, inc=dict(inc), stack=ids, plan_step=plan["step"] if plan else None)

    # -- one attempt
    def wrappers(self) -> dict:
        """The agent's tools: scripts outside every attempt directory (an agent can rewrite its own files), with the
        run baked in, run by Python in isolated mode (no current directory on sys.path)."""
        bindir = self.dir / "bin"
        bindir.mkdir(exist_ok=True)
        out = {}
        for name in TOOLS:
            w = bindir / name
            args = ' "$@"' if name in PROFILE_TOOLS else ""       # the profilers take --cases / --seconds
            # The agent's arguments go first: argparse keeps the last --run / --attempt, so they cannot be redirected.
            body = (f'#!/bin/sh\nexec "{sys.executable}" -I -m kforge.cli {name}{args} --run "{self.dir}" '
                    f'--attempt "$PWD"\n')
            if not w.exists() or w.read_text() != body:
                w.unlink(missing_ok=True)                      # it is read-only (0o555)
                w.write_text(body)
                w.chmod(0o555)
            out[name] = str(w)
        return out

    def _prepare(self, adir: Path, parent_dir: Path) -> None:
        op = self.op
        adir.mkdir(parents=True)
        for f in op.editable:
            if (parent_dir / f).exists():
                shutil.copyfile(parent_dir / f, adir / f)
        main = Path(op.editable[0])
        shutil.copyfile(parent_dir / main, adir / f"{main.stem}.parent{main.suffix}")
        meta = self.dir / "meta"
        meta.mkdir(exist_ok=True)
        (meta / f"{adir.name}.json").write_text(json.dumps({"parent_dir": str(parent_dir)}))

    def _parent_isa(self, parent: dict) -> str:
        inc = self.ledger.state()["incumbent"]
        if parent["id"] == inc["id"] and inc.get("isa"):
            return inc["isa"]
        d = self.path(parent["dir"])
        found = sorted(d.glob("eval/*/result.json")) + sorted(d.glob("result.json"))
        for p in reversed(found):
            res = json.loads(p.read_text()).get("build", {}).get("cand", {}).get("resources")
            if res:
                return isa.table(res)
        return ""

    def _task_text(self, aid: str, task: Task, rebased_on: str = "", landed: bool = False) -> str:
        op, st, rows = self.op, self.ledger.state(), self.ledger.rows()
        prow = next((r for r in rows if r["id"] == task.parent["id"]), {})
        grave = self.dir / "graveyard.md"
        ctx = PromptCtx(
            attempt_id=aid, beam=task.beam, parent=task.parent, idea=task.idea,
            rules=(self.repo / "prompts" / "attempt.md").read_text(), contract=(op.root / "CONTRACT.md").read_text(),
            tools=self.wrappers(),
            board=st["incumbent"].get("board", []),
            parent_isa=st["incumbent"].get("isa", "") if rebased_on or landed else self._parent_isa(task.parent),
            parent_reasons=prow.get("reasons", []), rows=rows,
            graveyard=[ln for ln in grave.read_text().splitlines() if ln.startswith("- ")] if grave.exists() else [],
            notes=[i.text for i in inbox.items(self.dir) if i.kind == "note"],
            reading=knowledge.reading_list(self.repo, set(op.tags) | set(task.beam.tags)), rebased_on=rebased_on,
            parent_landed=landed, stack=[r for r in rows if r["id"] in task.stack],
            plan=task.beam.steps, plan_step=task.plan_step or 0)
        return build_task(op, ctx, self.repo)

    def run_task(self, task: Task) -> dict:
        aid = self.ledger.next_id()
        row = {"id": aid, "beam": task.beam.name, "kind": task.beam.kind, "parent": task.parent["id"],
               "dir": f"attempts/{aid}", "started": now(), "idea": task.idea, "inbox_item": task.item}
        if task.stack:
            row["stack"] = list(task.stack)
        if task.plan_step is not None:
            row["plan_step"] = task.plan_step
        try:
            row = self._attempt(row, task)
            if task.plan_step is not None and row.get("verdict") in CORRECT and row.get("changed"):
                self._advance_plan(task.beam.name, task.plan_step, row["id"])
            if task.stack and row.get("verdict") == "inconclusive" and row.get("infra"):
                self.ledger.update_state(lambda s: s.__setitem__(      # never really tried: they may stack again
                    "stacked", [i for i in s.get("stacked", []) if i not in task.stack]))
            return row
        except Exception as e:  # noqa: BLE001 - logged as an inconclusive attempt; the run goes on
            self.log(f"{aid}: loop error\n{traceback.format_exc()}")
            row["infra"] = True
            return self._finish(row, Verdict("inconclusive", reasons=[f"loop error: {type(e).__name__}: {e}"]),
                                bury=False)

    def _advance_plan(self, beam: str, step: int, row_id: str) -> None:
        """A correct attempt that changed the kernel did step `step`: the next attempt takes step + 1 from this row
        (unless a parallel attempt of the same beam got there first)."""
        def save(s):
            if plan_of(s, beam)["step"] == step:
                s.setdefault("plans", {})[beam] = {"step": step + 1, "head": row_id}
        self.ledger.update_state(save)

    def _ancestry(self, row_id: str) -> set:
        """Ids of a row and its parents (tidies and promotions included): every change in that kernel."""
        parent = {r["id"]: r.get("parent") for r in self.ledger.rows()}
        out = set()
        while row_id and row_id not in out:
            out.add(row_id)
            row_id = parent.get(row_id)
        return out

    def _start_from(self, task: Task) -> tuple:
        """(directory the attempt starts from, incumbent it was rebased on or None, whether the parent's change has
        landed). A near-miss or structural parent judged against an older incumbent lacks every promotion since:
        editing it would measure their absence, so the attempt starts from the incumbent with the parent's diff to
        re-apply. A parent already in the incumbent's lineage needs no diff."""
        parent_dir = self.path(task.parent["dir"])
        inc = task.inc or self.ledger.state()["incumbent"]
        if task.file is not None or task.beam.kind not in ("near_miss", "structural") or task.parent["id"] == inc["id"]:
            return parent_dir, None, False
        if task.parent["id"] in self._ancestry(inc["id"]):
            return self.path(inc["dir"]), None, True
        prow = next((r for r in self.ledger.rows() if r["id"] == task.parent["id"]), {})
        patch = parent_dir / "diff.patch"
        if prow.get("vs") and prow["vs"] != inc["id"] and patch.exists() and patch.read_text().strip():
            return self.path(inc["dir"]), inc, False
        return parent_dir, None, False

    def _snapshot(self, aid: str, name: str, src: Path | None = None) -> Path:
        """Run-owned copy of a directory's editable files as the attempt saw them (an agent can rewrite anything in
        its own directory, and a tidy rewrites the incumbent's checkpoint in place)."""
        d = self.dir / "meta" / f"{aid}.{name}"
        if src is not None:
            d.mkdir(parents=True, exist_ok=True)
            for f in self.op.editable:
                if (src / f).exists():
                    shutil.copyfile(src / f, d / f)
        return d

    def _attempt(self, row: dict, task: Task) -> dict:
        aid = row["id"]
        adir = self.dir / "attempts" / aid
        src, base, landed = self._start_from(task)
        self._prepare(adir, src)
        self._snapshot(aid, "start", src)
        self._snapshot(aid, "inc", self.path((task.inc or self.ledger.state()["incumbent"])["dir"]))
        if base is not None:
            shutil.copyfile(self.path(task.parent["dir"]) / "diff.patch", adir / "parent.diff.patch")
            row["rebased_on"] = base["id"]
        for sid in task.stack:
            patch = self.dir / "attempts" / sid / "diff.patch"
            if patch.exists():
                shutil.copyfile(patch, adir / f"stack-{sid}.diff.patch")
        if task.file is not None:
            shutil.copyfile(task.file, adir / self.op.editable[0])
            row["source"] = "human"
        else:
            (adir / "TASK.md").write_text(self._task_text(aid, task, base["id"] if base is not None else "", landed))
            self.log(f"{aid}: agent ({task.beam.name}, parent {task.parent['id']})")
            b = task.beam                               # a beam may run longer, costlier agents than the run's
            cfg = dataclasses.replace(self.cfg, budget_usd=b.budget_usd or self.cfg.budget_usd,
                                      agent_timeout_s=b.agent_timeout_s or self.cfg.agent_timeout_s)
            res = self.agent_fn(adir, cfg, self.ro_dirs())
            row.update(cost_usd=round(res.cost_usd, 3), agent_s=round(res.seconds), turns=res.turns,
                       denials=res.denials)
            if res.answer:
                a = res.answer
                row.update(idea=a.get("idea", "") or task.idea, expected_gain_pct=a.get("expected_gain_pct"),
                           arithmetic=a.get("arithmetic", ""), tags=a.get("tags", []), risk=a.get("risk", ""))
            row["changed"] = bool(diff(self._snapshot(aid, "start"), adir, self.op.editable)[1])
            if not res.ok:
                if not row["changed"]:
                    row["infra"] = not res.cost_usd       # no answer and no spend: the API was not reachable
                    return self._finish(row, Verdict("inconclusive", reasons=[f"agent: {res.error}"]), bury=False)
                row["idea"] = row.get("idea") or f"(the agent ended without an answer: {res.error[:120]})"
                self.log(f"{aid}: agent ended without an answer ({res.error[:80]}); evaluating its kernel anyway")
        return self._judge(row, adir, task)

    def _judge(self, row: dict, adir: Path, task: Task) -> dict:
        op, st = self.op, self.ledger.state()
        inc = st["incumbent"]
        # An attempt made against an incumbent that has since been replaced is judged against the one it started
        # from: against the new one it would only measure the promotion it lacks, and bury a sound idea.
        start = task.inc or inc
        moved = start.get("perf_id", start["id"]) != inc.get("perf_id", inc["id"])
        tidy = task.beam.kind == "tidy"
        if moved and tidy:
            return self._finish(row, Verdict("inconclusive", reasons=["the incumbent changed before this tidy of "
                                                                      "the old one was judged"]), bury=False)
        if moved:
            inc = start
        inc_dir = self.path(inc["dir"])
        snap = self._snapshot(row["id"], "inc")           # the incumbent's files as they were when the task began
        dlines, patch = diff(snap if snap.exists() else inc_dir, adir, op.editable)
        (adir / "diff.patch").write_text(patch)
        row.update(dlines=dlines, vs=inc["id"])
        if task.waive:
            row["waived"] = task.waive
        bar_lines = min(dlines, 0) if task.waive else dlines   # a waiver drops the per-line bar, not the "simpler" path
        if not patch:
            return self._finish(row, Verdict("neutral", reasons=["no change to the incumbent"]), bury=False)

        def keep(v: Verdict) -> bool:
            if not tidy:
                return v.promote
            same = v.objective is not None and v.objective >= -equal_tol(op.gates, self._target_noise())
            return v.verdict in ("win", "simpler", "neutral") and same

        if tidy:
            built = self._same_program(adir, inc_dir, row["id"])
            if built is not None:                       # the same program: nothing to time or check on the GPU
                v = Verdict("simpler" if dlines < 0 else "neutral", 0.0, {},
                            [f"compiles to the same device and host assembly as {inc['id']}: no GPU timing needed"])
                row.update(explore=v.verdict, same_isa=True)
                with self.sched:
                    if self.ledger.state()["incumbent"]["id"] != task.parent["id"]:
                        v = Verdict("inconclusive", 0.0, {}, ["the incumbent changed before this tidy was judged"])
                    else:
                        self._promote(row, adir, built, tidy)
                return self._finish(row, v, bury=False)

        res = self.evaluate("explore", adir, inc_dir, row["id"], op.gates.repeats, board=inc.get("board"))
        row["infra"] = res.get("status") in ("error", "gpu_busy", "contaminated")
        v = decide(res, op.gates, st["noise"], bar_lines)
        row.update(score_us=score_us(res), explore=v.verdict)
        if moved:
            if v.promote:
                v = Verdict("near_miss", v.objective, v.per_case,
                            [f"won against {inc['id']}, the incumbent it started from, which "
                             f"{st['incumbent']['id']} replaced meanwhile: port the change to the new incumbent"])
            return self._finish(row, v)
        if keep(v):
            raw = self.evaluate("confirm", adir, inc_dir, row["id"], op.gates.confirm_repeats, board=inc.get("board"))
            row["infra"] = raw.get("status") in ("error", "gpu_busy", "contaminated")
            v = decide(raw, op.gates, st["noise"], bar_lines)
            if keep(v):
                with self.sched:
                    now_inc = self.ledger.state()["incumbent"]
                    if now_inc.get("perf_id", now_inc["id"]) != inc.get("perf_id", inc["id"]) or \
                            (tidy and now_inc["id"] != task.parent["id"]):
                        v = Verdict("near_miss", v.objective, v.per_case,
                                    ["the incumbent changed during evaluation; build on it against the new one"])
                    else:
                        self._promote(row, adir, raw, tidy)
            v = scrub(v, hidden_alias(raw))
        return self._finish(row, v)

    def _same_program(self, adir: Path, inc_dir: Path, tag: str) -> dict | None:
        """A compile job (no GPU) for a tidy: its result when the candidate and the incumbent both build to the same
        normalized device and host assembly (isa_sha), else None (time it as usual)."""
        out = adir / "eval" / f"compile-{tag}-isa"
        job_id = f"{self.dir.name}-{tag}-compile-isa-{datetime.now().strftime('%H%M%S')}"
        res = self.submit(job_id, "compile", adir, inc_dir, out, list(self.op.target_cases), 1)
        b = res.get("build", {})
        cand, inc = (b.get("cand") or {}).get("isa_sha"), (b.get("inc") or {}).get("isa_sha")
        pinned = self.ledger.state().get("evaluator_sha")
        if pinned and res.get("evaluator_sha") and res["evaluator_sha"] != pinned:
            return None                                    # another evaluator built it: time it (sanity rejects it)
        if res.get("status") == "ok" and cand and cand == inc:
            self.log(f"{tag}: same ISA as the incumbent ({cand}); skipping GPU timing")
            return res
        return None

    def _target_noise(self) -> float:
        noise, board_ = self.ledger.state()["noise"], self.ledger.state()["incumbent"].get("board", [])
        values = [noise[b["case"]] for b in board_ if b.get("target") and b["case"] in noise]
        return median(values) if values else 0.0

    def _promote(self, row: dict, adir: Path, res: dict, tidy: bool) -> None:
        op, st = self.op, self.ledger.state()
        old = st["incumbent"]
        prow = next((r for r in self.ledger.rows() if r["id"] == row.get("parent")), {})
        tidy = tidy and self.path(old["dir"]).is_relative_to(self.dir)   # never rewrite an op's checkpoint
        before = ""
        if tidy:                                           # same checkpoint, readable code; keep the raw version
            cdir = self.path(old["dir"])
            for f in [*op.editable, "result.json"]:
                if (cdir / f).exists():
                    shutil.copyfile(cdir / f, cdir / f"{Path(f).stem}.raw{Path(f).suffix}")
            before = (cdir / "NOTES.md").read_text() + "\n" if (cdir / "NOTES.md").exists() else ""
        else:
            cdir = self.dir / "checkpoints" / f"{st['promotions'] + 1:02d}-{slug(row.get('idea', ''))}"
            cdir.mkdir(parents=True)
        for f in op.editable:
            if (adir / f).exists():
                shutil.copyfile(adir / f, cdir / f)
        shutil.copyfile(adir / "diff.patch", cdir / ("tidy.patch" if tidy else "diff.patch"))
        if not row.get("same_isa"):                        # a same-program tidy keeps the timed result it replaces
            (cdir / "result.json").write_text(json.dumps(res, indent=1))
        (cdir / "NOTES.md").write_text(before + self._notes(row, res, old, tidy))   # a tidy adds to the win's notes
        row["promoted"] = True
        row["checkpoint"] = cdir.name

        def save(s):
            s["incumbent"] = {"id": row["id"], "dir": str(cdir.relative_to(self.dir)) if cdir.is_relative_to(self.dir)
                              else str(cdir), "board": board(res, "cand_us") or old.get("board", []),
                              "score_us": score_us(res) or old.get("score_us"),
                              "perf_id": old.get("perf_id", old["id"]) if tidy else row["id"],
                              "isa": isa.table(res.get("build", {}).get("cand", {}).get("resources", {}))}
            if not tidy:
                s["promotions"] += 1
                s["pending_tidy"] = self.cfg.tidy
                if prow.get("verdict") == "near_miss":     # its change has landed: no more expansions of it
                    s["expanded"][prow["id"]] = MAX_EXPAND
                for sid in row.get("stack", []):         # so have the stacked near misses'
                    s["expanded"][sid] = MAX_EXPAND

        self.ledger.update_state(save)
        self.log(f"{row['id']}: promoted to {cdir.name}")

    def _notes(self, row: dict, res: dict, old: dict, tidy: bool) -> str:
        lines = [f"# {row['id']}: {row.get('idea', '')}", "",
                 f"Beam `{row['beam']}`, parent `{row['parent']}`, replaces `{old['id']}`"
                 + (" (readability pass)" if tidy else "") + ".", ""]
        if row.get("arithmetic"):
            lines += [f"Why: {row['arithmetic']}", "", f"Expected: {row.get('expected_gain_pct')} %.", ""]
        if row.get("same_isa"):
            return "\n".join(lines + [f"Compiles to the same device and host assembly as `{old['id']}`: the timings "
                                       "and checks of that version stand; nothing was re-timed.", ""])
        lines += ["| case | before us | after us | speedup |", "|---|---|---|---|"]
        for case, t in res.get("timings", {}).items():
            if t.get("runs"):
                b, a = median([r["inc_us"] for r in t["runs"]]), median([r["cand_us"] for r in t["runs"]])
                lines.append(f"| {case} | {b:.1f} | {a:.1f} | {b / a:.3f}x |")
        return "\n".join(lines) + "\n"

    def _finish(self, row: dict, v: Verdict, bury: bool = True) -> dict:
        row.update(verdict=v.verdict, objective=v.objective, reasons=v.reasons, per_case=v.per_case, finished=now())
        self.ledger.append(row)
        if bury and v.verdict in BURY and row.get("kind") not in ("tidy", "structural"):
            self.ledger.bury(row)
        elif bury and v.verdict == "check_fail" and row.get("kind") == "structural":
            self.ledger.bury(row)                          # a redesign's slower steps are stepping stones, not failures

        def count(s):
            s["since_promotion"] = 0 if row.get("promoted") else s["since_promotion"] + 1
            if v.verdict == "inconclusive" and row.get("infra") and row.get("inbox_item") in s["inbox_done"]:
                s["inbox_done"].remove(row["inbox_item"])      # the idea was never really tried: queue it again

        st = self.ledger.update_state(count)
        obj = f" {v.objective:+.2%}" if v.objective is not None else ""
        self.log(f"{row['id']}: {v.verdict}{obj} {'; '.join(v.reasons)[:200]}")
        if st["since_promotion"] == self.cfg.stall_after:
            self.log(f"stalled: {st['since_promotion']} attempts without a promotion; consider `kforge advise`")
        return row

    # -- the loop
    def stopped(self) -> bool:
        return (self.dir / "STOP").exists()

    def wait_while_paused(self, poll_s: float = POLL_S) -> None:
        said = False
        while (self.dir / "PAUSE").exists() and not self.stopped():
            if not said:
                self.log("paused (remove PAUSE or run `kforge resume`)")
                said = True
            time.sleep(poll_s)

    def wait_for_host(self, poll_s: float = POLL_S) -> None:
        """Spend no agent call while the GPU host cannot be reached (VPN down, laptop asleep, pod restarting)."""
        said = False
        while not self.stopped() and not self.reachable():
            if not said:
                self.log("GPU host unreachable or busy; waiting (no agent calls meanwhile)")
                said = True
            time.sleep(poll_s * 6)
        if said and not self.stopped():
            self.log("GPU host ready again")

    def wait_until_ready(self, poll_s: float = POLL_S) -> None:
        """Not paused and the host ready, both at once: PAUSE can be set while the loop waits for the host."""
        while not self.stopped():
            self.wait_while_paused(poll_s)
            self.wait_for_host(poll_s)
            if not (self.dir / "PAUSE").exists():
                return

    def backoff(self, row: dict, poll_s: float = POLL_S) -> None:
        """After infrastructure failures in a row (API outage, host or harness trouble), wait 1, 2, 4 ... up to 30
        minutes. A kernel that fails, or an agent out of budget, is not an outage."""
        if not (row.get("verdict") == "inconclusive" and row.get("infra")):
            self.failures = 0
            return
        self.failures += 1
        wait = min(poll_s * 6 * 2 ** (self.failures - 1), 1800)
        self.log(f"{self.failures} inconclusive attempt(s) in a row; next attempt in {wait:.0f} s")
        deadline = time.time() + wait
        while time.time() < deadline and not self.stopped():
            time.sleep(min(poll_s, max(0.0, deadline - time.time())))

    def run(self, attempts: int | None = None, poll_s: float = POLL_S) -> None:
        self.poll_s = poll_s
        pid = self.dir / "loop.pid"
        if pid.exists() and _alive(int(pid.read_text() or 0)):
            raise RuntimeError(f"a loop already runs for {self.dir.name} (pid {pid.read_text()})")
        pid.write_text(str(os.getpid()))
        try:
            self.ensure_calibrated()
            budget = [attempts if attempts is not None else max(0, self.cfg.max_attempts - len(self.ledger.rows()))]

            def take() -> bool:
                with self.sched:
                    budget[0] -= 1
                    return budget[0] >= 0

            def refund():
                with self.sched:
                    budget[0] += 1

            def worker():
                while not self.stopped() and take():
                    try:
                        self.wait_until_ready(poll_s)
                        if self.stopped():
                            return
                        self.ensure_calibrated()             # run.toml may name another host by now
                        self.backoff(self.run_task(self.next_task()), poll_s)
                    except Exception:  # noqa: BLE001 - a bad config edit or a bug: log, wait, try again
                        self.log("loop error (attempt not counted):\n" + traceback.format_exc())
                        refund()
                        self.backoff({"verdict": "inconclusive", "infra": True}, poll_s)

            threads = [threading.Thread(target=worker) for _ in range(max(1, self.cfg.parallel))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            pid.unlink(missing_ok=True)


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:      # exists, owned by someone else
        return True
    return True
