"""The empirical timeline of one launch: each traced instruction with its row, stage, loop pass, role and workgroup,
and the arcs of its wave; the top-down split and the time per stage.

The trace does not name a wave's workgroup: it is inferred (waves dispatched together on different SIMDs of one
shader engine) and checked against barriers (the waves of a group leave each barrier together). A group that fails the
check is flagged; its barriers are not replayed and its LDS links are not drawn."""
from __future__ import annotations

import os
from dataclasses import dataclass

from .arcs import Arc, register_arcs, wait_arcs
from .insn import mem_kind, row_of
from .marks import Mark, find
from .trace import Launch, Wave

TOPDOWN = ("issue", "stalled_at_issue", "waiting_for_data", "barrier", "other_stall", "idle")
STALL_BUCKET = {"memory": "stalled_at_issue", "wait": "waiting_for_data", "barrier": "barrier"}


@dataclass
class Labelled:
    wave: Wave
    rows: list[str]
    stages: list[str | None]
    passes: list[int]
    role: str
    group: int
    regs: list[Arc]
    waits: list[Arc]


@dataclass
class Timeline:
    waves: list[Labelled]
    groups: list[list[int]]
    bad_groups: list[int]
    batches: list[list[int]]
    unknown: list[str]
    missing_waits: int
    mem: dict[str, str]
    lds_links: list[tuple[str, str]]


def workgroups(waves: list[Wave], tol: int = 8) -> list[list[int]]:
    """Waves of one workgroup are dispatched together on different SIMDs of one shader engine: in begin order, a wave
    joins the open group of its engine whose latest wave began at most `tol` cycles earlier and that has no wave on its
    SIMD yet; otherwise it opens a group. Indices into `waves`."""
    groups: list[list[int]] = []
    for i in sorted(range(len(waves)), key=lambda i: (waves[i].begin, i)):
        w = waves[i]
        for g in groups:
            last = waves[g[-1]]
            if (last.id.se == w.id.se and w.begin - last.begin <= tol
                    and all(waves[j].id.simd != w.id.simd for j in g)):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def batches(waves: list[Wave]) -> list[list[int]]:
    """Maximal sets of waves of one shader engine (one traced compute unit) whose lifetimes overlap."""
    out = []
    for se in sorted({w.id.se for w in waves}):
        cur, end = [], None
        for i in sorted((i for i, w in enumerate(waves) if w.id.se == se), key=lambda i: (waves[i].begin, i)):
            if cur and waves[i].begin < end:
                cur.append(i)
                end = max(end, waves[i].end)
            else:
                if cur:
                    out.append(cur)
                cur, end = [i], waves[i].end
        if cur:
            out.append(cur)
    return sorted(out, key=lambda b: (waves[b[0]].begin, b[0]))


def key(lab: Labelled, i: int) -> str:
    """The stage name of event i, or `native <row>` when no stage mark covers it."""
    return lab.stages[i] or f"native {lab.rows[i]}"


def _barrier_ends(lab: Labelled) -> list[int]:
    """When the wave left each barrier it executed. The decoder may record one s_barrier as two events, its issue and
    then its wait (decoder 0.2, MI355X 2026-11-25): the waves of a workgroup reach a barrier at different times and
    leave it together, so only the end of the last event of a run on one instruction counts."""
    out, prev = [], None
    for k, (e, r) in enumerate(zip(lab.wave.events, lab.rows)):
        if r != "barrier":
            continue
        if prev is not None and prev[0] == k - 1 and prev[1] == e.code:
            out[-1] = e.end
        else:
            out.append(e.end)
        prev = (k, e.code)
    return out


def _bad(labs: list[Labelled], tol: int) -> bool:
    ends = [_barrier_ends(lab) for lab in labs]
    if len({len(x) for x in ends}) > 1:
        return True
    return any(max(col) - min(col) > tol for col in zip(*ends))


def _letters(n: int) -> str:
    s = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _lds_links(labs: list[Labelled], code: list) -> set[tuple[str, str]]:
    """Stage X links to stage Y when X writes LDS before barrier k and Y reads LDS after it, before barrier k + 1."""
    writes: dict[int, set[str]] = {}
    reads: dict[int, set[str]] = {}
    for lab in labs:
        k = 0
        for i, e in enumerate(lab.wave.events):
            if lab.rows[i] == "barrier":
                k += 1
            elif lab.rows[i] == "lds":
                kind = mem_kind(code[e.code].text)
                (writes if kind == "store" else reads).setdefault(k, set()).add(key(lab, i))
    return {(w, r) for k, ws in writes.items() for w in ws for r in reads.get(k + 1, ())}


def label(launch: Launch, marks: list[Mark], frames: dict[int, list[tuple[str, int]]] | None = None,
          tol: int = 8) -> Timeline:
    code = launch.code
    per_code: dict[int, tuple] = {}

    def info(c: int):
        if c not in per_code:
            co = code[c]
            fr = (frames or {}).get(co.vaddr) or list(co.frames) or [(co.file, co.line)]
            st, lp, ro = find(fr, marks, "stage"), find(fr, marks, "loop"), find(fr, marks, "role")
            depth = sum(1 for f, n in fr if lp and os.path.basename(f) == os.path.basename(lp.file)
                        and lp.first <= n <= lp.last) - 1 if lp else 0
            per_code[c] = (row_of(co.text), st.name if st else None, lp, ro.name if ro else None, max(depth, 0))
        return per_code[c]

    labs, unknown, missing = [], set(), 0
    for w in launch.waves:
        rows, stages, passes, role = [], [], [], None
        count, last = {}, {}
        for e in w.events:
            row, st, lp, ro, depth = info(e.code)
            rows.append(row)
            stages.append(st)
            role = role or ro
            if lp is None:
                passes.append(0)
                continue
            if lp in last and e.code < last[lp]:
                count[lp] = count.get(lp, 0) + 1
            last[lp] = e.code
            passes.append(count.get(lp, 0) + depth)   # a recursive chain: one more inline frame in the range
        regs, unk = register_arcs(w, code)
        waits, miss = wait_arcs(w)
        unknown.update(unk)
        missing += miss
        labs.append(Labelled(w, rows, stages, passes, role or "", -1, regs, waits))
    seqs: dict[tuple, str] = {}
    for lab in labs:
        if not lab.role:
            seq = tuple(dict.fromkeys(key(lab, i) for i in range(len(lab.rows))))
            lab.role = seqs.setdefault(seq, _letters(len(seqs)))
    groups = workgroups(launch.waves, tol)
    for g, members in enumerate(groups):
        for i in members:
            labs[i].group = g
    bad = [g for g, members in enumerate(groups) if _bad([labs[i] for i in members], tol)]
    links = set()
    for g, members in enumerate(groups):
        if g not in bad:
            links |= _lds_links([labs[i] for i in members], code)
    mem = {mk.name: mk.mem for mk in marks if mk.kind == "stage" and mk.mem}
    return Timeline(labs, groups, bad, batches(launch.waves), sorted(unknown), missing, mem, sorted(links))


def topdown(lab: Labelled) -> dict[str, int]:
    """Cycles of the wave's lifetime: issue, stalled at issue (memory), waiting for data (s_waitcnt), barrier, other
    stalls, and idle (no instruction in flight). The buckets sum to the lifetime exactly."""
    out = dict.fromkeys(TOPDOWN, 0)
    busy = 0
    for e, row in zip(lab.wave.events, lab.rows):
        out["issue"] += e.dur - e.stall
        out[STALL_BUCKET.get(row, "other_stall")] += e.stall
        busy += e.dur
    out["idle"] = lab.wave.end - lab.wave.begin - busy
    return out


def charge(lab: Labelled) -> list[str]:
    """The stage each event's duration is charged to: its own; for a wait, the stage of the latest-issued event it
    waited for; for a barrier, `sync`."""
    srcs: dict[int, list[int]] = {}
    for a in lab.waits:
        srcs.setdefault(a.dst, []).append(a.src)
    ev = lab.wave.events
    out = []
    for i, row in enumerate(lab.rows):
        if row == "barrier":
            out.append("sync")
        elif row == "wait" and srcs.get(i):
            out.append(key(lab, max(srcs[i], key=lambda s: (ev[s].start, s))))
        else:
            out.append(key(lab, i))
    return out


def stage_time(lab: Labelled) -> dict[str, int]:
    out: dict[str, int] = {}
    for e, k in zip(lab.wave.events, charge(lab)):
        out[k] = out.get(k, 0) + e.dur
    return out


def stage_spans(lab: Labelled) -> list[tuple[str, int, int, int]]:
    """(stage, pass, first start, last end) per stage and loop pass, in order of first start."""
    spans: dict[tuple[str, int], list[int]] = {}
    for e, k, p in zip(lab.wave.events, charge(lab), lab.passes):
        s = spans.setdefault((k, p), [e.start, e.end])
        s[0], s[1] = min(s[0], e.start), max(s[1], e.end)
    return sorted(((k, p, a, b) for (k, p), (a, b) in spans.items()), key=lambda t: (t[2], t[3], t[0]))
