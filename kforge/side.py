"""Side agents. Each one reads a run or an op and writes proposals for a person: `advise` (new beams when a run
stalls), `distill` (lesson cards), `scout` (vendor kernels for the bake-off). No shell; output only in its own
directory, which the CLI copies to where a person reviews it."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from . import agent, inbox, report
from .config import load_op, load_run
from .ledger import Ledger

OUT_SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}
TOOLS = {"advise": ("Read,Write,Glob,Grep", ()), "distill": ("Read,Write,Glob,Grep", ()),
         "scout": ("Read,Write,Glob,Grep,WebFetch,WebSearch", ("WebFetch", "WebSearch"))}


def run_inputs(repo: Path, run_dir: Path) -> dict:
    cfg = load_run(run_dir)
    op = load_op(repo, cfg.op)
    report.write(run_dir)
    notes = [i.text for i in inbox.items(run_dir) if i.kind == "note"]
    if notes:                       # the person's measurements and steering, which every attempt prompt also shows
        (run_dir / "notes.md").write_text("# Notes from the person running this\n\n" + "\n\n".join(f"- {n}" for n in notes))
    files = {n: run_dir / n for n in ("report.md", "results.tsv", "attempts.jsonl", "graveyard.md", "run.toml",
                                      "notes.md")}
    files["CONTRACT.md"] = op.root / "CONTRACT.md"
    inc = Ledger(run_dir).state()["incumbent"]
    inc_dir = Path(inc["dir"]) if Path(inc["dir"]).is_absolute() else run_dir / inc["dir"]
    files[op.editable[0]] = inc_dir / op.editable[0]
    for p in sorted((run_dir / "checkpoints").glob("*/diff.patch")):
        files[f"diffs/{p.parent.name}.patch"] = p
    return {k: v for k, v in files.items() if v.exists()}


def op_inputs(repo: Path, op_name: str) -> dict:
    op = load_op(repo, op_name)
    files = {"CONTRACT.md": op.root / "CONTRACT.md", "vendors.toml": op.root / "vendors.toml"}
    for p in sorted((op.root / "adapters").glob("*.py")):
        files[f"adapters/{p.name}"] = p
    return {k: v for k, v in files.items() if v.exists()}


def run(repo: Path, kind: str, inputs: dict, work: Path, model: str = "opus", effort: str = "high",
        budget_usd: float = 10.0, timeout_s: float = 3600) -> agent.AgentResult:
    work.mkdir(parents=True)
    for name, src in inputs.items():
        (work / "inputs" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, work / "inputs" / name)
    ro = [repo / d for d in ("museum", "knowledge", "third_party") if (repo / d).exists()]
    listing = "\n".join(f"- `inputs/{n}`" for n in sorted(inputs))
    (work / "TASK.md").write_text((repo / "prompts" / f"{kind}.md").read_text() + f"\n\nInputs present:\n{listing}\n\n"
                                  "Read-only knowledge:\n" + "\n".join(f"- `{d}`" for d in ro) + "\n")
    tools, allow = TOOLS[kind]
    cmd = agent.command(model, effort, budget_usd, ro, schema=OUT_SCHEMA, wrappers=(), tools=tools, allow=allow)
    return agent.run(cmd, work, timeout_s, work / "transcript.jsonl")


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")
