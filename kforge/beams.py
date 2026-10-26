"""Which beam goes next and which code it starts from. Beams are directions a person chose; code only schedules."""
from __future__ import annotations

from .config import Beam

CORRECT = ("win", "simpler", "near_miss", "neutral", "regress")   # passed every check, timed
MAX_EXPAND = 2                                                   # near-miss parent reuse


def pick_beam(beams: list[Beam], swrr: dict, available: set) -> Beam:
    """Smooth weighted round-robin over the available beams; mutates swrr (kept in state.json)."""
    cand = [b for b in beams if b.name in available and b.weight > 0]
    if not cand:
        raise LookupError("no beam is available")
    total = sum(b.weight for b in cand)
    for b in cand:
        swrr[b.name] = swrr.get(b.name, 0) + b.weight
    best = max(cand, key=lambda b: (swrr[b.name], -beams.index(b)))
    swrr[best.name] -= total
    return best


def _best(rows: list[dict]) -> dict | None:
    """Lowest score_us (geomean of target-case times); the most recent wins ties."""
    rows = [r for r in rows if r.get("score_us")]
    return min(reversed(rows), key=lambda r: r["score_us"]) if rows else None


def near_misses(rows: list[dict], expanded: dict) -> list[dict]:
    return [r for r in rows if r.get("verdict") == "near_miss" and expanded.get(r["id"], 0) < MAX_EXPAND]


def pick_parent(beam: Beam, rows: list[dict], incumbent: dict, expanded: dict) -> dict:
    """exploit/human/tidy: the incumbent. near_miss: the best unexpanded near-miss. structural: the best correct
    attempt of its own lineage (a slower first step of a redesign is still its best stepping stone)."""
    if beam.kind == "near_miss":
        row = _best(near_misses(rows, expanded))
    elif beam.kind == "structural":
        row = _best([r for r in rows if r.get("beam") == beam.name and r.get("verdict") in CORRECT])
    else:
        row = None
    return {"id": row["id"], "dir": row["dir"]} if row else incumbent
