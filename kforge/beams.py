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


STACK_MAX = 4                                                    # near misses one stack attempt combines


def stack_candidates(rows: list[dict], expanded: dict, stacked, landed, bar: float) -> list[dict]:
    """Near misses worth combining into one attempt: correct, a positive gain with no case below -1 %, not stacked
    before and not already in the incumbent. Rows that share an unlanded ancestor carry its change in their diffs, so
    of each such chain (walked over every row, near miss or not) only the best counts. The best ones, at least two and
    at most STACK_MAX, once their gains add up to the bar with a 30 % margin; else none."""
    pool = [r for r in rows if r.get("verdict") == "near_miss" and (r.get("objective") or 0) > 0
            and r["id"] not in stacked and r["id"] not in landed and expanded.get(r["id"], 0) < MAX_EXPAND
            and min((r.get("per_case") or {}).values(), default=1.0) >= 0.99]
    parent = {r["id"]: r.get("parent") for r in rows}

    def root(rid: str) -> str:                       # the oldest ancestor that has not landed in the incumbent
        seen = {rid}
        while parent.get(rid) in parent and parent[rid] not in landed and parent[rid] not in seen:
            rid = parent[rid]
            seen.add(rid)
        return rid

    best = {}
    for r in pool:
        k = root(r["id"])
        if k not in best or r["objective"] > best[k]["objective"]:
            best[k] = r
    picked, total = [], 0.0
    for r in sorted(best.values(), key=lambda r: -r["objective"]):
        picked.append(r)
        total += r["objective"]
        if len(picked) == STACK_MAX or (len(picked) >= 2 and total >= 1.3 * bar):
            break
    return picked if len(picked) >= 2 and total >= 1.3 * bar else []


def pick_parent(beam: Beam, rows: list[dict], incumbent: dict, expanded: dict, plan: dict | None = None) -> dict:
    """exploit/human/tidy: the incumbent. near_miss: the best unexpanded near-miss. structural: the best correct
    attempt of its own lineage (a slower first step of a redesign is still its best stepping stone)."""
    if beam.kind == "near_miss":
        row = _best(near_misses(rows, expanded))
    elif beam.kind == "structural" and plan and plan.get("head") and plan.get("step", 0) < len(beam.steps):
        row = next((r for r in rows if r["id"] == plan["head"]), None)   # the next step builds on the last one done
    elif beam.kind == "structural":
        row = _best([r for r in rows if r.get("beam") == beam.name and r.get("verdict") in CORRECT])
    else:
        row = None
    return {"id": row["id"], "dir": row["dir"]} if row else incumbent
