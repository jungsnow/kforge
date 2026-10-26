"""A run's state as markdown: scoreboard, promotions, verdicts per beam, the agents' predictions against the
measurements, and the latest attempts."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .config import load_run
from .ledger import Ledger
from .prompt import render_board


def _pct(x) -> str:
    return f"{x:+.1%}" if x is not None else "-"


def render(run_dir: Path) -> str:
    led, cfg = Ledger(run_dir), load_run(run_dir)
    st, rows = led.state(), led.rows()
    inc = st["incumbent"]
    cost = sum(r.get("cost_usd") or 0 for r in rows)
    out = [f"# Run {cfg.name}: {cfg.op} on {cfg.host}", "",
           f"{len(rows)} attempts, {st['promotions']} promotions ({st['since_promotion']} attempts since the last "
           f"one), ${cost:.2f} of agent cost. Incumbent: `{inc['id']}`.", "",
           "## Scoreboard", "", render_board(inc.get("board", [])), ""]

    promoted = [r for r in rows if r.get("promoted")]
    out += ["## Promotions", "", "| attempt | beam | verdict | objective | checkpoint | idea |", "|---|---|---|---|---|---|"]
    out += [f"| {r['id']} | {r['beam']} | {r['verdict']} | {_pct(r.get('objective'))} | {r.get('checkpoint', '')} | "
            f"{r.get('idea', '')} |" for r in promoted] or ["| - | | | | | |"]

    verdicts = sorted({r["verdict"] for r in rows})
    per_beam = {}
    for r in rows:
        per_beam.setdefault(r["beam"], Counter())[r["verdict"]] += 1
    out += ["", "## Verdicts per beam", "", "| beam | " + " | ".join(verdicts) + " |",
            "|---|" + "---|" * len(verdicts)]
    out += [f"| {b} | " + " | ".join(str(c.get(v, 0)) for v in verdicts) + " |" for b, c in per_beam.items()]

    judged = [r for r in rows if r.get("expected_gain_pct") is not None and r.get("objective") is not None]
    if judged:
        agree = sum((r["expected_gain_pct"] > 0) == (r["objective"] > 0) for r in judged) / len(judged)
        err = sum(abs(r["expected_gain_pct"] / 100 - r["objective"]) for r in judged) / len(judged)
        out += ["", "## Predictions against measurements", "",
                f"Over {len(judged)} measured attempts the agents got the direction right {agree:.0%} of the time; "
                f"the mean absolute error of the predicted gain was {err:.1%}.", "",
                "| attempt | expected | measured | idea |", "|---|---|---|---|"]
        out += [f"| {r['id']} | {r['expected_gain_pct']:+.1f}% | {_pct(r['objective'])} | {r.get('idea', '')} |"
                for r in judged[-15:]]

    out += ["", "## Latest attempts", "", "| attempt | beam | verdict | objective | dlines | idea | why |",
            "|---|---|---|---|---|---|---|"]
    out += [f"| {r['id']} | {r['beam']} | {r['verdict']} | {_pct(r.get('objective'))} | {r.get('dlines', '')} | "
            f"{r.get('idea', '')} | {'; '.join(r.get('reasons') or [])[:160]} |" for r in rows[-20:]]
    return "\n".join(out) + "\n"


def write(run_dir: Path) -> Path:
    path = Path(run_dir) / "report.md"
    path.write_text(render(run_dir))
    return path
