"""TASK.md: the only context a fresh attempt agent gets, curated and size-bounded by the harness."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import Beam, Op

# The agent's tools: wrapper scripts the loop writes into runs/RUN/bin; prompts/attempt.md describes each.
TOOLS = ("compile", "check", "bench", "counters", "power", "trace")
PROFILE_TOOLS = ("counters", "power", "trace")

JOBS = {
    "exploit": "Make one focused change to the incumbent that should make the target cases faster. Prefer a change "
               "that the ISA table or the arithmetic says matters.",
    "near_miss": "The parent is a near-miss: correct, with a real gain that could not be kept ({why}). Remove what "
                 "blocked it, or push the gain further.",
    "structural": "This beam explores a redesign. Move the parent one step toward it. A first step may be slower than "
                  "the incumbent; it must be correct and a real step toward the design.",
    "human": "The person running this asked for: {idea}\nImplement it as faithfully as you can. If it cannot work, "
             "say why in your answer.",
    "stack": "Combine the near misses below into the incumbent. Each was measured on its own: correct and faster, "
             "but under the bar to keep. Together they should clear it. `stack-<id>.diff.patch` in this directory "
             "holds each one's change against the incumbent of its day: re-apply each to `{main}` (by hand where the "
             "code has moved), keep their comments, and make no other change. If two are variants of the same "
             "change, keep the faster one and say so in your answer.\n\n{stack}",
    "tidy": "Rewrite the parent for readability without changing what it computes or how fast it runs: clear names, "
            "short comments that say why, no dead code, no unused parameters. Do not change the algorithm, tile "
            "sizes, instruction order or memory layout. The result must stay correct and within noise.",
}

LIMITS = {"beam": 8, "near_misses": 5, "wins": 5, "graveyard": 25, "notes": 10}


@dataclass
class PromptCtx:
    attempt_id: str
    beam: Beam
    parent: dict
    rules: str
    contract: str
    board: list = field(default_factory=list)          # incumbent per case: case, target, us, prod_us, sol_us
    parent_isa: str = ""
    parent_reasons: list = field(default_factory=list)
    idea: str = ""
    rows: list = field(default_factory=list)           # the ledger
    graveyard: list = field(default_factory=list)      # lines of graveyard.md
    notes: list = field(default_factory=list)          # human notes, oldest first
    reading: list = field(default_factory=list)        # museum.Doc
    tools: dict = field(default_factory=lambda: {n: f"./{n}" for n in TOOLS})
    rebased_on: str = ""                               # the parent predates this incumbent: its diff is to re-apply
    parent_landed: bool = False                        # the parent's change is already in the incumbent
    stack: list = field(default_factory=list)          # stack beam: the near-miss rows to combine
    plan: tuple = ()                                   # structural beam: the planned steps
    plan_step: int = 0                                 # the step this attempt takes (steps before it are done)


def render_board(board: list) -> str:
    if not board:
        return "(no measurements yet)"
    lines = ["| case | target | incumbent us | vs prod | % of speed of light |", "|---|---|---|---|---|"]
    for r in board:
        prod = f"{r['prod_us'] / r['us']:.2f}x" if r.get("prod_us") else "-"
        sol = f"{r['sol_us'] / r['us']:.0%}" if r.get("sol_us") else "-"
        lines.append(f"| {r['case']} | {'yes' if r.get('target') else ''} | {r['us']:.1f} | {prod} | {sol} |")
    return "\n".join(lines)


def _row_line(r: dict) -> str:
    obj = f" {r['objective']:+.1%} vs incumbent" if r.get("objective") is not None else ""
    score = f", {r['score_us']:.1f} us" if r.get("score_us") else ""
    why = f" ({r['reasons'][0]})" if r.get("reasons") else ""
    return f"- [{r['id']}] {r['verdict']}{obj}{score}: {r.get('idea', '')}{why}"


def graveyard_lines(lines: list) -> list:
    """Seeded dead ends (ids that are not attempt numbers) always, then the most recent burials."""
    seeded = [ln for ln in lines if not re.match(r"- \[\d+\]", ln)]
    return seeded + [ln for ln in lines if ln not in seeded][-LIMITS["graveyard"]:]


def _section(title: str, body: str) -> str:
    return f"## {title}\n\n{body.strip() or '(none)'}\n"


FLAGS = (" If you need a compiler flag, put it in `flags.txt` (allowlisted: `-O0..3`, `-funroll-loops`, "
         "`-fno-unroll-loops`, `-ffp-contract=…`, and `-mllvm -amdgpu-…`).")


def rules_for(op: Op, rules: str, tools: dict | None = None) -> str:
    """The attempt rules with the op's own file names and the run's tool commands."""
    main = Path(op.editable[0])
    tools = tools or {n: f"./{n}" for n in TOOLS}
    return rules.format(main=main.name, parent=f"{main.stem}.parent{main.suffix}",
                        flags=FLAGS if "flags.txt" in op.editable else "", **tools)


def build_task(op: Op, ctx: PromptCtx, repo: Path) -> str:
    b = ctx.beam
    stack = "\n".join(f"- `stack-{r['id']}.diff.patch` ({r['id']}, {(r.get('objective') or 0) * 100:+.2f} % alone): "
                      f"{r.get('idea', '')}" for r in ctx.stack)
    job = JOBS[b.kind].format(why="; ".join(ctx.parent_reasons) or "see its row below", idea=ctx.idea,
                              main=Path(op.editable[0]).name, stack=stack)
    if ctx.rebased_on:
        main = Path(op.editable[0]).name
        job = (f"The parent was made against an older incumbent, and promotions have landed since. `{main}` here is "
               f"the current incumbent `{ctx.rebased_on}`; `parent.diff.patch` is the parent's change against the "
               f"incumbent of its day. First re-apply that change to `{main}` (by hand where the code has moved), "
               f"then:\n\n" + job)
    elif ctx.parent_landed:
        main = Path(op.editable[0]).name
        job = (f"The parent's change has since been promoted: it is already in `{main}`, the current incumbent. "
               f"Continue from there:\n\n" + job)
    if b.brief:
        job += f"\n\nBeam direction: {b.brief}"
    if ctx.plan:
        steps = [f"{i + 1}. {s}" + (" (done)" if i < ctx.plan_step else " <- this attempt" if i == ctx.plan_step
                                     else "") for i, s in enumerate(ctx.plan)]
        job += ("\n\nThe plan for this beam, one step per attempt; a step counts as done once its attempt is "
                "correct, even if slower:\n" + "\n".join(steps))
        if ctx.plan_step >= len(ctx.plan):
            job += "\n\nEvery step is done: make the design faster than the incumbent, or simpler at equal speed."
    beam_rows = [r for r in ctx.rows if r.get("beam") == b.name][-LIMITS["beam"]:]
    near = [r for r in ctx.rows if r.get("verdict") == "near_miss"][-LIMITS["near_misses"]:]
    wins = [r for r in ctx.rows if r.get("verdict") in ("win", "simpler") and r.get("promoted")][-LIMITS["wins"]:]
    reading = "\n".join(f"- `{d.path.relative_to(repo) if d.path.is_relative_to(repo) else d.path}` — {d.title}: "
                        f"{d.summary}" for d in ctx.reading)
    parts = [
        f"# Attempt {ctx.attempt_id}: {op.title}\n\nBeam **{b.name}** ({b.kind}), parent `{ctx.parent['id']}`.\n",
        _section("Your job", job),
        _section("How attempts work", rules_for(op, ctx.rules, ctx.tools)),
        _section("The kernel contract", ctx.contract),
        _section("Where the incumbent stands", render_board(ctx.board) + "\n\nSpeed of light = the time at measured "
                 "peak HBM bandwidth or MFMA rate for the case's useful bytes or FLOPs, whichever is longer."),
        _section("Parent's ISA", ctx.parent_isa or "(run ./compile to see it)"),
        _section("This beam so far", "\n".join(_row_line(r) for r in beam_rows)),
        _section("Near-misses", "\n".join(_row_line(r) for r in near)),
        _section("Recent promotions", "\n".join(_row_line(r) for r in wins)),
        _section("Graveyard (do not repeat without new evidence)", "\n".join(graveyard_lines(ctx.graveyard))),
        _section("Notes from the person running this run", "\n".join(f"- {n}" for n in ctx.notes[-LIMITS["notes"]:])),
        _section("Reading list", reading),
    ]
    return "\n".join(parts)
