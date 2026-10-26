"""Does the evaluator catch what it must? Known-bad mutants of an op's starting checkpoint go through the explore
stage like any attempt, and each must get its expected verdict."""
from __future__ import annotations

import shutil
import time
import tomllib
from datetime import datetime
from pathlib import Path

from . import evaluate
from .config import Host, Op
from .decide import decide


def mutants(op: Op) -> list:
    with open(op.root / "selftest.toml", "rb") as f:
        return tomllib.load(f)["mutant"]


def make(op: Op, m: dict, dest: Path) -> Path:
    dest.mkdir(parents=True)
    for f in op.editable:
        if (op.start / f).exists():
            shutil.copyfile(op.start / f, dest / f)
    main = dest / op.editable[0]
    text = main.read_text()
    if m["find"]:
        if text.count(m["find"]) != 1:
            raise ValueError(f"mutant {m['name']}: `find` occurs {text.count(m['find'])} times in {main.name}")
        main.write_text(text.replace(m["find"], m["replace"]))
    return dest


def run(repo: Path, op: Op, host: Host, submit=None, busy_tries: int = 12, busy_wait_s: float = 300) -> tuple:
    """Returns (rows, markdown path). Each row: mutant, expected verdicts, verdict, ok, reasons."""
    submit = submit or (lambda **kw: evaluate.submit(repo, op, host, **kw))
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    work = Path(repo) / "runs" / "_selftest" / f"{op.name}-{stamp}"
    rows = []
    for m in mutants(op):
        cand = make(op, m, work / m["name"])
        for attempt in range(1, busy_tries + 1):          # a co-tenant's burst is not a verdict: try again later
            res = submit(job_id=f"selftest-{op.name}-{m['name']}-{stamp}-{attempt}", mode="explore", cand_dir=cand,
                         inc_dir=op.start, out_dir=cand / f"eval-{attempt}", cases=list(op.target_cases),
                         repeats=op.gates.repeats)
            if res.get("status") not in ("gpu_busy", "contaminated") or attempt == busy_tries:
                break
            time.sleep(busy_wait_s)
        v = decide(res, op.gates)
        rows.append({"mutant": m["name"], "expect": m["expect"], "verdict": v.verdict, "ok": v.verdict in m["expect"],
                     "reasons": v.reasons, "why": m["why"]})
    lines = [f"# Evaluator selftest: {op.name} on {host.name}, {stamp}", "",
             "| mutant | expected | got | | why it must be caught |", "|---|---|---|---|---|"]
    lines += [f"| {r['mutant']} | {', '.join(r['expect'])} | {r['verdict']} | {'PASS' if r['ok'] else 'FAIL'} | "
              f"{r['why']} |" for r in rows]
    bad = [r for r in rows if not r["ok"]]
    lines += ["", "All mutants judged as expected." if not bad else f"{len(bad)} mutant(s) misjudged:"]
    lines += [f"- {r['mutant']}: {'; '.join(r['reasons'])[:500]}" for r in bad]
    md = op.root / f"selftest-{host.name}-{stamp}.md"
    md.write_text("\n".join(lines) + "\n")
    return rows, md
