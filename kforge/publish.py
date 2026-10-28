"""From a run to the op's checkpoint series, and back to numbers: publish a promoted kernel, reproduce a checkpoint."""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from . import evaluate
from .config import Host, Op, load_op, load_run
from .decide import median
from .loop import diff, slug

REPRO = """#!/bin/sh
# Re-measure this checkpoint on a GPU host from hosts.toml: the confirm stage (target + hidden cases, checks, the
# op's confirm runs) against the previous checkpoint, with production alongside. Writes repro-<host>-<date>.md here.
set -e
cd "$(dirname "$0")/../../../.."
exec uv run kforge repro "{ckpt}" --host "${{1:?usage: ./repro.sh <host>}}"{against}
"""


def phase_of(tags) -> str:
    return "decode" if "decode" in tags else "prefill"


def standalone(op: Op, rel: Path) -> str:
    """The README line that reproduces a checkpoint without kforge, or "" when the op has no standalone runner."""
    if not (op.root / "run_optest.py").exists():
        return ""
    return (f"- Without kforge, in the pod: `python ops/{op.name}/run_optest.py --ckpt {rel} --optests <optests dir> "
            f"-- --mode time --phase {phase_of(op.tags)} --window trace --candidates ckpt,vllm_ragged_kernel`.\n")


def publish(repo: Path, run_dir: Path, ckpt: str, name: str | None = None) -> Path:
    """runs/<run>/checkpoints/<ckpt> -> ops/<op>/checkpoints/<NN>-<slug> with README, diff and repro.sh. The slug is
    the run checkpoint's unless `name` gives one."""
    cfg = load_run(run_dir)
    op = load_op(repo, cfg.op)
    src = Path(run_dir) / "checkpoints" / ckpt
    if not src.is_dir():
        raise FileNotFoundError(src)
    existing = sorted(p for p in (op.root / "checkpoints").iterdir() if re.match(r"\d\d-", p.name))
    prev = existing[-1]
    name = f"{int(prev.name[:2]) + 1:02d}-{slug(name or (ckpt[3:] if re.match(r'\d\d-', ckpt) else ckpt))}"
    dest = op.root / "checkpoints" / name
    dest.mkdir()
    for f in op.editable:
        if (src / f).exists():
            shutil.copyfile(src / f, dest / f)
    _, patch = diff(prev, dest, op.editable)
    (dest / "diff.patch").write_text(patch)
    notes = (src / "NOTES.md").read_text() if (src / "NOTES.md").exists() else ""
    notes = re.sub(r"^# ", "## ", notes, flags=re.M)
    rel = dest.relative_to(repo)
    (dest / "README.md").write_text(
        f"# {name}\n\nPublished {datetime.now():%Y-%m-%d} from run `{cfg.name}` checkpoint `{ckpt}`; previous "
        f"checkpoint `{prev.name}` (`diff.patch`).\n\n{notes}\n## Reproduce\n\n- With kforge: `./repro.sh <host>`.\n"
        + standalone(op, rel))
    repro = dest / "repro.sh"
    repro.write_text(REPRO.format(ckpt=rel, against=f' --against "{prev.relative_to(repo)}"'))
    repro.chmod(0o755)
    return dest


def repro_table(res: dict) -> str:
    lines = ["| case | set | this us | baseline us | speedup | prod us | x prod | % of speed of light |",
             "|---|---|---|---|---|---|---|---|"]
    for case, t in res.get("timings", {}).items():
        runs = t.get("runs", [])
        if not runs:
            continue
        a, b = median([r["cand_us"] for r in runs]), median([r["inc_us"] for r in runs])
        prod = [r["prod_us"] for r in runs if r.get("prod_us")]
        p = median(prod) if prod else None
        sol = f"{t['sol_us'] / a:.0%}" if t.get("sol_us") else "-"
        kind = "hidden" if t.get("hidden") else ("target" if t.get("target") else "visible")
        lines.append(f"| {case} | {kind} | {a:.1f} | {b:.1f} | {b / a:.3f}x | {f'{p:.1f}' if p else '-'} | "
                     f"{f'{p / a:.2f}x' if p else '-'} | {sol} |")
    bad = [k for k in res.get("checks", []) if not k.get("passed")]
    lines += ["", f"Checks: {len(res.get('checks', [])) - len(bad)} passed, {len(bad)} failed."]
    lines += [f"- FAIL {k['case']} ({k.get('set')}): {k.get('note', '')}" for k in bad]
    return "\n".join(lines) + "\n"


def repro(repo: Path, op: Op, host: Host, ckpt: Path, against: Path | None = None, repeats: int | None = None) -> Path:
    ckpt = Path(ckpt).resolve()
    repeats = repeats or op.gates.confirm_repeats
    base = Path(against).resolve() if against else op.start
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    out = ckpt / f"repro-{host.name}-{stamp}"
    res = evaluate.submit(repo, op, host, f"repro-{op.name}-{ckpt.name}-{stamp}", "confirm", ckpt, base, out,
                          list(op.target_cases), repeats)
    md = ckpt / f"repro-{host.name}-{stamp}.md"
    head = f"# Repro of {ckpt.name} on {host.name}, {stamp}\n\nBaseline: `{base.name}`. Status: {res.get('status')}"
    if res.get("status") != "ok":
        md.write_text(f"{head}: {str(res.get('reason'))[:2000]}\n")
    else:
        md.write_text(f"{head}.\n\n{repro_table(res)}")
    (out / "summary.json").write_text(json.dumps({"status": res.get("status"), "evaluator": res.get("evaluator_sha")}))
    return md
