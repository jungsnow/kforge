"""The run loop: schedule, one agent attempt, evaluate, decide, promote, log. Code owns every step but the edit."""
from __future__ import annotations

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
from pathlib import Path

from . import agent, evaluate, inbox, knowledge
from .beams import near_misses, pick_beam, pick_parent
from .config import Beam, RunCfg, load_hosts, load_op, load_run, write_run
from .decide import Verdict, decide, geomean, median, speedups
from .ledger import Ledger
from .node import isa
from .prompt import PromptCtx, build_task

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


def board(result: dict) -> list:
    """Incumbent per visible case: median time, production time, speed of light."""
    out = []
    for case, t in result.get("timings", {}).items():
        if t.get("hidden") or not t.get("runs"):
            continue
        us = median([r["inc_us"] for r in t["runs"]])
        prod = [r["prod_us"] for r in t["runs"] if r.get("prod_us")]
        out.append({"case": case, "target": bool(t.get("target")), "us": us,
                    "prod_us": median(prod) if prod else None, "sol_us": t.get("sol_us")})
    return out


def score_us(result: dict, key: str = "cand_us") -> float | None:
    """Geomean of median target-case times: comparable across attempts, unlike speedups vs moving incumbents."""
    meds = [median([r[key] for r in t["runs"]]) for t in result.get("timings", {}).values()
            if t.get("target") and t.get("runs")]
    return geomean(meds) if meds else None


def hide(result: dict) -> dict:
    """Hidden case names out of anything an agent can later read (rows, graveyard)."""
    names = sorted(c for c, t in result.get("timings", {}).items() if t.get("hidden"))
    names += sorted({k["case"] for k in result.get("checks", []) if k.get("set") == "hidden"} - set(names))
    alias = {c: f"hidden-{i + 1}" for i, c in enumerate(names)}
    if not alias:
        return result
    out = dict(result, timings={alias.get(c, c): t for c, t in result.get("timings", {}).items()})
    out["checks"] = [dict(k, case=alias.get(k["case"], k["case"]), note="") if k["case"] in alias else k
                     for k in result.get("checks", [])]
    return out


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
        self.failures = 0                    # consecutive inconclusive attempts, for the backoff

    # -- config, re-read on every use so a person can edit run.toml mid-run
    @property
    def cfg(self):
        return load_run(self.dir)

    @property
    def op(self):
        return load_op(self.repo, self.cfg.op)

    def path(self, d: str) -> Path:
        return Path(d) if Path(d).is_absolute() else self.dir / d

    def log(self, msg: str) -> None:
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(self.dir / "loop.log", "a") as f:
            f.write(line + "\n")

    # -- the two outside actors
    def _remote_submit(self, job_id, mode, cand, inc, out_dir, cases, repeats) -> dict:
        host = load_hosts(self.repo)[self.cfg.host]
        return evaluate.submit(self.repo, self.op, host, job_id, mode, cand, inc, out_dir, cases, repeats)

    def _claude(self, adir: Path, cfg, ro_dirs: list) -> agent.AgentResult:
        cmd = agent.command(cfg.model, cfg.effort, cfg.budget_usd, ro_dirs)
        return agent.run(cmd, adir, cfg.agent_timeout_s, adir / "transcript.jsonl")

    def _host_ready(self) -> bool:
        """Reachable, and its GPU idle by the host's gate limits (someone else's job means: wait, spend nothing)."""
        host = load_hosts(self.repo)[self.cfg.host]
        if not evaluate.reachable(host):
            return False
        ok, st = evaluate.gpu_ready(self.repo, host)
        if not ok and st != getattr(self, "_last_busy", None):
            self.log(f"GPU {host.gpu} on {host.name} not idle: {st}")
            self._last_busy = st
        return ok

    def ro_dirs(self) -> list:
        return [self.repo / d for d in ("museum", "knowledge", "third_party") if (self.repo / d).exists()]

    def evaluate(self, mode: str, cand: Path, inc: Path | None, tag: str, repeats: int) -> dict:
        """One node job; if the GPU is busy with someone else's work, the same candidate waits and tries again."""
        for attempt in range(1, self.busy_tries + 1):
            out = (cand if mode != "noise" else self.dir) / "eval" / f"{mode}-{tag}-{attempt}"
            job_id = f"{self.dir.name}-{tag}-{mode}-{attempt}-{datetime.now().strftime('%H%M%S')}"
            with self.gpu:
                self.log(f"{tag}: {mode} on {self.cfg.host}" + (f" (try {attempt})" if attempt > 1 else ""))
                res = self.submit(job_id, mode, cand, inc, out, list(self.op.target_cases), repeats)
            res = self.check_drift(res)
            if res.get("status") not in BUSY or self.stopped() or attempt == self.busy_tries:
                return res
            self.log(f"{tag}: {res['status']} ({str(res.get('reason'))[:160]}); retrying in {self.busy_wait_s} s")
            time.sleep(self.busy_wait_s)
        return res

    def check_drift(self, res: dict) -> dict:
        """A co-tenant's burst inside a job slows every kernel in it, the incumbent included; the before/after checks
        cannot see it. The incumbent's median per target case against its calibrated time catches it."""
        board_us = {b["case"]: b["us"] for b in self.ledger.state()["incumbent"].get("board", [])}
        if res.get("status") != "ok" or not board_us:
            return res
        drift = [median([r["inc_us"] for r in t["runs"]]) / board_us[c] - 1
                 for c, t in res.get("timings", {}).items() if t.get("target") and t.get("runs") and c in board_us]
        if drift and median(drift) > DRIFT:
            return dict(res, status="contaminated",
                        reason=f"incumbent ran {median(drift):+.1%} against its calibration: GPU contention?")
        return res

    # -- calibration: A/A against itself gives the noise per case and the scoreboard
    def calibrate(self) -> dict:
        self.wait_for_host()
        op, inc = self.op, self.ledger.state()["incumbent"]
        res = self.evaluate("noise", self.path(inc["dir"]), self.path(inc["dir"]), "aa", op.gates.confirm_repeats)
        if res.get("status") != "ok":
            raise RuntimeError(f"calibration failed: {res.get('status')}: {str(res.get('reason'))[:500]}")
        noise = {c: max(abs(s - 1) for s in runs) for c, runs in speedups(res["timings"]).items() if runs}

        isa_text = isa.table(res.get("build", {}).get("inc", {}).get("resources", {}))

        def save(s):
            s["noise"] = noise
            s["incumbent"].update(board=board(res), score_us=score_us(res, "inc_us"), isa=isa_text)

        self.ledger.update_state(save)
        self.log(f"calibrated: noise {json.dumps({k: round(v, 4) for k, v in noise.items()})}")
        return noise

    # -- scheduling
    def next_task(self) -> Task:
        with self.sched:
            cfg, st = self.cfg, self.ledger.state()
            inc = st["incumbent"]
            if st.get("pending_tidy"):
                self.ledger.update_state(lambda s: s.pop("pending_tidy", None))
                return Task(Beam("tidy", "tidy"), inc)
            done = set(st["inbox_done"])
            for item in inbox.items(self.dir):
                if item.kind == "note" or item.id in done:
                    continue
                self.ledger.update_state(lambda s, i=item.id: s["inbox_done"].append(i))
                file = self.dir / "inbox" / item.file if item.file else None
                return Task(Beam("human", "human"), inc, idea=item.text, file=file)
            rows = self.ledger.rows()
            avail = {b.name for b in cfg.beams
                     if b.kind in ("exploit", "structural") or (b.kind == "near_miss" and near_misses(rows, st["expanded"]))}
            swrr = dict(st["swrr"])
            beam = pick_beam(cfg.beams, swrr, avail)
            parent = pick_parent(beam, rows, inc, st["expanded"])

            def save(s):
                s["swrr"] = swrr
                if beam.kind == "near_miss":
                    s["expanded"][parent["id"]] = s["expanded"].get(parent["id"], 0) + 1

            self.ledger.update_state(save)
            return Task(beam, parent)

    # -- one attempt
    def _prepare(self, adir: Path, parent_dir: Path) -> None:
        op = self.op
        adir.mkdir(parents=True)
        for f in op.editable:
            if (parent_dir / f).exists():
                shutil.copyfile(parent_dir / f, adir / f)
        main = Path(op.editable[0])
        shutil.copyfile(parent_dir / main, adir / f"{main.stem}.parent{main.suffix}")
        (adir / "attempt.json").write_text(json.dumps({"run": str(self.dir), "repo": str(self.repo),
                                                       "parent_dir": str(parent_dir)}))
        for name in ("compile", "check", "bench"):
            w = adir / name
            w.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m kforge.cli {name} "{adir}" "$@"\n')
            w.chmod(0o755)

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

    def _task_text(self, aid: str, task: Task) -> str:
        op, st, rows = self.op, self.ledger.state(), self.ledger.rows()
        prow = next((r for r in rows if r["id"] == task.parent["id"]), {})
        grave = self.dir / "graveyard.md"
        ctx = PromptCtx(
            attempt_id=aid, beam=task.beam, parent=task.parent, idea=task.idea,
            rules=(self.repo / "prompts" / "attempt.md").read_text(), contract=(op.root / "CONTRACT.md").read_text(),
            board=st["incumbent"].get("board", []), parent_isa=self._parent_isa(task.parent),
            parent_reasons=prow.get("reasons", []), rows=rows,
            graveyard=[ln for ln in grave.read_text().splitlines() if ln.startswith("- ")] if grave.exists() else [],
            notes=[i.text for i in inbox.items(self.dir) if i.kind == "note"],
            reading=knowledge.reading_list(self.repo, set(op.tags) | set(task.beam.tags)))
        return build_task(op, ctx, self.repo)

    def run_task(self, task: Task) -> dict:
        aid = self.ledger.next_id()
        row = {"id": aid, "beam": task.beam.name, "kind": task.beam.kind, "parent": task.parent["id"],
               "dir": f"attempts/{aid}", "started": now(), "idea": task.idea}
        try:
            return self._attempt(row, task)
        except Exception as e:  # noqa: BLE001 - logged as an inconclusive attempt; the run goes on
            self.log(f"{aid}: loop error\n{traceback.format_exc()}")
            return self._finish(row, Verdict("inconclusive", reasons=[f"loop error: {type(e).__name__}: {e}"]),
                                bury=False)

    def _attempt(self, row: dict, task: Task) -> dict:
        aid = row["id"]
        adir = self.dir / "attempts" / aid
        self._prepare(adir, self.path(task.parent["dir"]))
        if task.file is not None:
            shutil.copyfile(task.file, adir / self.op.editable[0])
            row["source"] = "human"
        else:
            (adir / "TASK.md").write_text(self._task_text(aid, task))
            self.log(f"{aid}: agent ({task.beam.name}, parent {task.parent['id']})")
            res = self.agent_fn(adir, self.cfg, self.ro_dirs())
            row.update(cost_usd=round(res.cost_usd, 3), agent_s=round(res.seconds), turns=res.turns,
                       denials=res.denials)
            if res.answer:
                a = res.answer
                row.update(idea=a.get("idea", "") or task.idea, expected_gain_pct=a.get("expected_gain_pct"),
                           arithmetic=a.get("arithmetic", ""), tags=a.get("tags", []), risk=a.get("risk", ""))
            if not res.ok:
                return self._finish(row, Verdict("inconclusive", reasons=[f"agent: {res.error}"]))
        return self._judge(row, adir, task)

    def _judge(self, row: dict, adir: Path, task: Task) -> dict:
        op, st = self.op, self.ledger.state()
        inc = st["incumbent"]
        inc_dir = self.path(inc["dir"])
        dlines, patch = diff(inc_dir, adir, op.editable)
        (adir / "diff.patch").write_text(patch)
        row.update(dlines=dlines, vs=inc["id"])
        if not patch:
            return self._finish(row, Verdict("neutral", reasons=["no change to the incumbent"]), bury=False)
        tidy = task.beam.kind == "tidy"
        res = self.evaluate("explore", adir, inc_dir, row["id"], op.gates.repeats)
        v = decide(res, op.gates, st["noise"], dlines)
        row.update(score_us=score_us(res), explore=v.verdict)
        if v.promote or (tidy and v.verdict == "neutral"):
            res = hide(self.evaluate("confirm", adir, inc_dir, row["id"], op.gates.confirm_repeats))
            v = decide(res, op.gates, st["noise"], dlines)
            if v.promote or (tidy and v.verdict == "neutral"):
                with self.sched:
                    if self.ledger.state()["incumbent"]["id"] != inc["id"]:
                        v = Verdict("near_miss", v.objective, v.per_case,
                                    ["the incumbent changed during evaluation; build on it against the new one"])
                    else:
                        self._promote(row, adir, res, tidy)
        return self._finish(row, v)

    def _promote(self, row: dict, adir: Path, res: dict, tidy: bool) -> None:
        op, st = self.op, self.ledger.state()
        old = st["incumbent"]
        tidy = tidy and self.path(old["dir"]).is_relative_to(self.dir)   # never rewrite an op's checkpoint
        if tidy:                                           # same checkpoint, readable code; keep the raw version
            cdir = self.path(old["dir"])
            for f in op.editable:
                if (cdir / f).exists():
                    shutil.copyfile(cdir / f, cdir / f"{Path(f).stem}.raw{Path(f).suffix}")
        else:
            cdir = self.dir / "checkpoints" / f"{st['promotions'] + 1:02d}-{slug(row.get('idea', ''))}"
            cdir.mkdir(parents=True)
        for f in op.editable:
            if (adir / f).exists():
                shutil.copyfile(adir / f, cdir / f)
        shutil.copyfile(adir / "diff.patch", cdir / ("tidy.patch" if tidy else "diff.patch"))
        (cdir / "result.json").write_text(json.dumps(res, indent=1))
        (cdir / "NOTES.md").write_text(self._notes(row, res, old, tidy))
        row["promoted"] = True
        row["checkpoint"] = cdir.name

        def save(s):
            s["incumbent"] = {"id": row["id"], "dir": str(cdir.relative_to(self.dir)) if cdir.is_relative_to(self.dir)
                              else str(cdir), "board": board(res) or old.get("board", []),
                              "score_us": score_us(res) or old.get("score_us"),
                              "isa": isa.table(res.get("build", {}).get("cand", {}).get("resources", {}))}
            if not tidy:
                s["promotions"] += 1
                s["pending_tidy"] = self.cfg.tidy

        self.ledger.update_state(save)
        self.log(f"{row['id']}: promoted to {cdir.name}")

    def _notes(self, row: dict, res: dict, old: dict, tidy: bool) -> str:
        lines = [f"# {row['id']}: {row.get('idea', '')}", "",
                 f"Beam `{row['beam']}`, parent `{row['parent']}`, replaces `{old['id']}`"
                 + (" (readability pass)" if tidy else "") + ".", ""]
        if row.get("arithmetic"):
            lines += [f"Why: {row['arithmetic']}", "", f"Expected: {row.get('expected_gain_pct')} %.", ""]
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

    def backoff(self, row: dict, poll_s: float = POLL_S) -> None:
        """After inconclusive attempts in a row (API outage, harness trouble), wait 1, 2, 4 ... up to 30 minutes."""
        if row.get("verdict") != "inconclusive":
            self.failures = 0
            return
        self.failures += 1
        wait = min(poll_s * 6 * 2 ** (self.failures - 1), 1800)
        self.log(f"{self.failures} inconclusive attempt(s) in a row; next attempt in {wait:.0f} s")
        deadline = time.time() + wait
        while time.time() < deadline and not self.stopped():
            time.sleep(min(poll_s, max(0.0, deadline - time.time())))

    def run(self, attempts: int | None = None, poll_s: float = POLL_S) -> None:
        pid = self.dir / "loop.pid"
        if pid.exists() and _alive(int(pid.read_text() or 0)):
            raise RuntimeError(f"a loop already runs for {self.dir.name} (pid {pid.read_text()})")
        pid.write_text(str(os.getpid()))
        try:
            if not self.ledger.state()["incumbent"].get("board"):
                self.calibrate()
            budget = [attempts if attempts is not None else max(0, self.cfg.max_attempts - len(self.ledger.rows()))]

            def take() -> bool:
                with self.sched:
                    budget[0] -= 1
                    return budget[0] >= 0

            def worker():
                while not self.stopped() and take():
                    self.wait_while_paused(poll_s)
                    self.wait_for_host(poll_s)
                    if self.stopped():
                        return
                    try:
                        self.backoff(self.run_task(self.next_task()), poll_s)
                    except Exception:  # noqa: BLE001 - one broken attempt must not end a long run
                        self.log("loop error:\n" + traceback.format_exc())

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
