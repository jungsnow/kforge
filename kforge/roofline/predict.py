"""Replay one launch's recorded instruction streams on the machine model of one compute unit, and the single-resource
bounds of the same streams.

The replay keeps every dependency the trace shows (waits, barriers, the load window, in-order returns) and issues each
wave's instructions in their recorded order; it does not use the trace's times except each wave's begin. It follows
the recorded control flow: a loop that polled N times in the trace polls N times here. The memory stream belongs to one
compute unit, so each batch (overlapping waves of one shader engine) is replayed on its own, from time zero at its
earliest begin; inside it, waves that followed each other in one slot follow each other. LDS operations of one wave complete one latency apart; the latency grows with the number of waves of
the workgroup that use LDS (1, up to 4, more)."""
from __future__ import annotations

import heapq
import math
from collections import Counter, deque
from dataclasses import dataclass

from .insn import bytes_moved, mem_kind
from .model import Model
from .timeline import Labelled, Timeline, key
from .trace import Launch

RESOURCES = ("memory", "lds", "mfma", "issue")
SPLIT = ("stalled_at_issue", "waiting_for_data", "barrier")
DEFAULT_CYCLES_PER_US = 2400.0       # MI355X peak clock; used only when the trace has no realtime map


@dataclass
class Prediction:
    start: list[list[int]]
    end: list[list[int]]
    done: list[list[int]]
    wait_split: list[dict[str, int]]


def clock(launch: Launch) -> float:
    return launch.cycles_per_us or DEFAULT_CYCLES_PER_US


class Costs:
    """Per-code-index facts and the model's costs in cycles at the launch's clock."""

    def __init__(self, launch: Launch, model: Model, share):
        """`share` of the unit's byte rate: one number, or [(bytes the unit has streamed until then, share), ...]
        with the last limit infinite (see stream_shares)."""
        cpu = clock(launch)
        rows = ("alu", "control", "memory", "lds", "wait", "barrier")
        self.issue = {r: model.cycles(f"issue_{r}", cpu) for r in rows}
        self.issue["mfma"] = self.issue["alu"]
        self.mfma = model.cycles("mfma", cpu)
        self.lds = {"load": _table(model.cycles("lds_read", cpu)), "store": _table(model.cycles("lds_write", cpu))}
        v = model.value("simd_share")
        self.share = tuple(v) if isinstance(v, (tuple, list)) else (v,)
        self.window = int(model.value("load_window"))
        self.first = model.cycles("first_load_ns", cpu)
        self.latency = model.cycles("load_latency_ns", cpu)
        self.gap = model.cycles("load_gap_ns", cpu)
        self.hot = model.cycles("hot_load_ns", cpu)
        self.unit_rate = model.bytes_per_cycle("unit_bytes_per_us", cpu)
        self.schedule = [(math.inf, float(share))] if isinstance(share, (int, float)) else \
            [(float(b), float(s)) for b, s in share]
        if not self.schedule or self.schedule[-1][0] != math.inf:
            raise ValueError("a share schedule ends with an unlimited phase")
        self.rate = self.unit_rate * self.schedule[0][1]              # bytes per cycle of the first phase
        self.rate_max = self.unit_rate * max(s for _, s in self.schedule)
        self.dirty = model.value("dirty_line_factor")
        self.cold = float(getattr(launch, "cold_scale", 1.0) or 1.0)      # see Launch.cold_scale
        self.code = launch.code
        self._facts: dict[int, tuple] = {}

    def f(self, n: int) -> float:
        return self.share[min(max(n, 1), len(self.share)) - 1]

    def stream(self, at: float, nbytes: float) -> float:
        """Cycles the unit's stream needs for nbytes once it has streamed `at` bytes."""
        t = 0.0
        for limit, share in self.schedule:
            if nbytes <= 0:
                break
            if at >= limit:
                continue
            take = min(nbytes, limit - at)
            t += take / (self.unit_rate * share)
            at += take
            nbytes -= take
        return t

    def facts(self, c: int) -> tuple[str | None, int, bool]:
        """(memory kind, bytes, scalar) of code index c."""
        if c not in self._facts:
            text = self.code[c].text
            self._facts[c] = (mem_kind(text), bytes_moved(text), text.startswith(("s_load", "s_buffer_load")))
        return self._facts[c]


def _table(v) -> tuple:
    """An LDS latency by waves of the workgroup that use LDS (1, 2-4, more): a scalar is the same at every count."""
    v = tuple(v) if isinstance(v, (tuple, list)) else (v,)
    return (v + (v[-1],) * 3)[:3]


def _lds_index(tl: Timeline, batch: list[int]) -> dict[int, int]:
    """Per wave of the batch: 0, 1 or 2 by the waves of its workgroup in the batch that execute an LDS instruction
    (1, 2 to 4, more). A wave with no workgroup uses 0."""
    users: Counter = Counter()
    for i in batch:
        lab = tl.waves[i]
        if lab.group >= 0 and "lds" in lab.rows:
            users[lab.group] += 1
    out = {}
    for i in batch:
        n = users[tl.waves[i].group] if tl.waves[i].group >= 0 else 1
        out[i] = 0 if n <= 1 else 1 if n <= 4 else 2
    return out


def _simd_counts(tl: Timeline, batch: list[int]) -> Counter:
    """Per (se, simd): the distinct slots of the batch on it. Waves that follow each other in one slot never share the
    SIMD with each other."""
    return Counter((se, simd) for se, simd, _ in {(tl.waves[i].wave.id.se, tl.waves[i].wave.id.simd,
                                                       tl.waves[i].wave.id.slot) for i in batch})


def _first_at(w) -> int:
    """When the wave ran its first instruction, as recorded. The time from its dispatch to then is launch context
    (what the previous dispatch left in the caches, the profiler's own start and stop), not the kernel's instructions:
    13 to 20 ns after a dispatch that left the caches warm, 360 to 890 ns after a traced dispatch and at the first
    call (MI355X, 2026-11-30). The replay starts the wave there; the report shows that time as a measured start-up."""
    return w.events[0].start if w.events else w.begin


def argument_reads(lab: Labelled, cs: "Costs") -> dict[int, int]:
    """{event: recorded latency} of the wave's kernel-argument reads: the scalar loads it issues before any other
    memory or LDS instruction, when the wait that covers one stalled (its latency is then exact). Their latency is
    launch context like the start of the wave: 20 to 105 ns warm, 0.6 to 1.1 us after a traced dispatch."""
    ev = lab.wave.events
    cover: dict[int, list[int]] = {}
    for a in lab.waits:
        cover.setdefault(a.src, []).append(a.dst)
    out = {}
    for e, row in enumerate(lab.rows):
        if row == "lds" or (row == "memory" and not cs.facts(ev[e].code)[2]):
            break
        if row == "memory":
            w = min(cover.get(e, []), default=None)
            if w is not None and ev[w].dur > 2 * cs.issue["wait"]:
                out[e] = ev[w].end - ev[e].start
    return out


def _generations(tl: Timeline, batch: list[int]) -> tuple[list[int], dict[int, int]]:
    """(the first wave of each slot, {wave: the next wave of its slot}), slots ordered by recorded begin."""
    slots: dict[tuple, list[int]] = {}
    for i in batch:
        w = tl.waves[i].wave
        slots.setdefault((w.id.se, w.id.simd, w.id.slot), []).append(i)
    firsts, nxt = [], {}
    for members in slots.values():
        members.sort(key=lambda i: (tl.waves[i].wave.begin, i))
        firsts.append(members[0])
        nxt.update(zip(members, members[1:]))
    return firsts, nxt


def predict(tl: Timeline, launch: Launch, model: Model, share: float = 1.0,
            free: frozenset[str] = frozenset()) -> Prediction:
    cs = Costs(launch, model, share)
    n = len(tl.waves)
    start = [[0.0] * len(lab.rows) for lab in tl.waves]
    end = [[0.0] * len(lab.rows) for lab in tl.waves]
    done = [[0.0] * len(lab.rows) for lab in tl.waves]
    split = [dict.fromkeys(SPLIT, 0.0) for _ in range(n)]
    bad = set(tl.bad_groups)
    for batch in tl.batches:
        _replay(tl, cs, batch, free, bad, start, end, done, split)
    r = lambda rows: [[round(x) for x in row] for row in rows]
    return Prediction(r(start), r(end), r(done), [{k: round(v) for k, v in s.items()} for s in split])


def _replay(tl, cs: Costs, batch, free, bad, start, end, done, split):
    t0 = min(tl.waves[i].wave.begin for i in batch)
    counts = _simd_counts(tl, batch)
    fac = {i: cs.f(counts[(tl.waves[i].wave.id.se, tl.waves[i].wave.id.simd)]) for i in batch}
    waits = {}
    for i in batch:
        by: dict[int, list[int]] = {}
        for a in tl.waves[i].waits:
            by.setdefault(a.dst, []).append(a.src)
        waits[i] = by
    pos = dict.fromkeys(batch, 0)
    inflight = {i: deque() for i in batch}
    prev_done = dict.fromkeys(batch, None)
    prev_lds = dict.fromkeys(batch, None)
    drain = dict.fromkeys(batch, 0.0)          # the latest done of a wave's stores: its last event ends no earlier
    lds_at = _lds_index(tl, batch)
    first_load = dict.fromkeys(batch, True)    # the wave's first vector load pays the start-up latency
    nbar = dict.fromkeys(batch, 0)
    arrived: dict[tuple[int, int], list[tuple[int, float]]] = {}
    unit = {"stream": 0.0, "bytes": 0.0}       # when the unit's stream is free, and what it has streamed so far
    mfma_free: dict[tuple[int, int], float] = {}        # per SIMD: when its MFMA unit can start the next MFMA
    needs = {}                                 # per wave: {event: the MFMA events whose result it reads}
    for i in batch:
        by = {}
        for a in tl.waves[i].regs:
            if tl.waves[i].rows[a.src] == "mfma":
                by.setdefault(a.dst, []).append(a.src)
        needs[i] = by
    firsts, nxt = _generations(tl, batch)
    args = {i: argument_reads(tl.waves[i], cs) for i in batch}
    heap = [(float(_first_at(tl.waves[i].wave) - t0), i) for i in firsts]
    heapq.heapify(heap)
    blocked: set[int] = set()

    def go_on(i: int, at: float):
        """Wave i may issue again at `at`; when it has run its last event, the next wave of its slot enters after
        the dispatch gap the trace shows between the two."""
        if pos[i] < len(tl.waves[i].rows):
            heapq.heappush(heap, (at, i))
        elif i in nxt:
            j = nxt[i]
            gap = max(0, _first_at(tl.waves[j].wave) - tl.waves[i].wave.end)
            heapq.heappush(heap, (at + gap, j))

    def last(i: int, e: int, fin: float) -> float:
        """A wave's last event ends when its stores have drained."""
        if e == len(tl.waves[i].rows) - 1 and drain[i] > fin:
            split[i]["waiting_for_data"] += drain[i] - fin
            return drain[i]
        return fin

    def release(g: int, k: int):
        arr = arrived.pop((g, k))
        top = max(t for _, t in arr)
        for i, t in arr:
            e = pos[i]
            fin = top + cs.issue["barrier"] * fac[i]
            fin = last(i, e, fin)
            start[i][e], end[i][e], done[i][e] = t, fin, fin
            split[i]["barrier"] += fin - (t + cs.issue["barrier"] * fac[i])
            pos[i] += 1
            blocked.discard(i)
            go_on(i, fin)

    while heap or blocked:
        if not heap:                      # a group whose waves never all arrive: release what arrived
            g, k = next(iter(arrived))
            release(g, k)
            continue
        t, i = heapq.heappop(heap)
        lab: Labelled = tl.waves[i]
        e = pos[i]
        if e >= len(lab.rows):              # a wave with no events: finished as it starts
            go_on(i, t)
            continue
        row, f = lab.rows[e], fac[i]
        c = lab.wave.events[e].code
        # A wait is never free itself: it ends when the loads it waits for are done, at once when theirs is the free
        # stage (it carries the consumer's line, so its own stage must not decide). A barrier is free only with sync.
        if (row == "barrier" and "sync" in free) or (row not in ("wait", "barrier") and key(lab, e) in free):
            start[i][e], end[i][e] = t, last(i, e, t)
            done[i][e] = end[i][e]
            pos[i] += 1
            go_on(i, end[i][e])
            continue
        if needs[i].get(e):                 # an operand is the result of an MFMA that has not finished yet
            ready = max(done[i][src] for src in needs[i][e])
            if ready > t:
                heapq.heappush(heap, (ready, i))
                continue
        if row == "barrier" and lab.group not in bad and lab.group >= 0:
            k = nbar[i]
            nbar[i] += 1
            arrived.setdefault((lab.group, k), []).append((i, t))
            blocked.add(i)
            if len(arrived[(lab.group, k)]) == len(tl.groups[lab.group]):
                release(lab.group, k)
            continue
        s, fin, d = t, t, t
        if row == "memory":
            kind, nbytes, scalar = cs.facts(c)
            fin = s + cs.issue["memory"] * f
            if kind == "store":                  # the stream serves its dirty lines; the wave drains it before it ends
                unit["stream"] = max(unit["stream"], s) + cs.stream(unit["bytes"], nbytes * cs.dirty)
                unit["bytes"] += nbytes * cs.dirty
                d = max(fin, unit["stream"])
                drain[i] = max(drain[i], d)
            elif scalar:
                d = s + args[i][e] if e in args[i] else fin + cs.hot
            else:
                q = inflight[i]
                while q and q[0] <= t:
                    q.popleft()
                if len(q) >= cs.window:          # stalled at issue: come back when the oldest load returns, so the
                    split[i]["stalled_at_issue"] += q[0] - t     # stream serves other waves' earlier requests first
                    heapq.heappush(heap, (q[0], i))
                    continue
                hot = tl.mem.get(lab.stages[e] or "") == "hot"
                lat = cs.first if first_load[i] else cs.hot if hot else cs.latency
                first_load[i] = False
                if hot:
                    d = fin + lat
                else:       # the data comes one latency after the request at the earliest, and the unit's share of
                    #         the stream spaces the arrivals of its cold loads in the order asked: arrivals begin one
                    #         latency in and then flow at the stream rate (MI355X traces, 2026-11-30); a stream that
                    #         ran from the issue served every early load during the latency and returned them in a burst
                    unit["stream"] = d = max(fin + lat, unit["stream"] + cs.stream(unit["bytes"], nbytes * cs.cold))
                    unit["bytes"] += nbytes * cs.cold
                if prev_done[i] is not None:
                    d = max(d, prev_done[i] + cs.gap)
                prev_done[i] = d
                q.append(d)
        elif row == "lds":                   # the wave goes on; each LDS result comes back one latency after its issue
            lat = cs.lds["store" if cs.facts(c)[0] == "store" else "load"][lds_at[i]]
            fin = s + cs.issue["lds"] * f
            d = fin + lat                    # several can be in flight: MI355X traces, reads 48 to 72 cycles each
            if prev_lds[i] is not None:      # ... and they return in issue order
                d = max(d, prev_lds[i])
            prev_lds[i] = d
        elif row == "mfma":                  # one issue slot of the wave; the SIMD's MFMA unit runs one at a time
            sk = (lab.wave.id.se, lab.wave.id.simd)
            if mfma_free.get(sk, 0.0) > t:
                heapq.heappush(heap, (mfma_free[sk], i))
                continue
            fin = s + cs.issue["mfma"] * f
            d = mfma_free[sk] = s + max(cs.mfma, cs.issue["mfma"] * f)        # the result, and the unit, after this
        elif row == "wait":
            own = t + cs.issue["wait"] * f
            fin = d = max([own] + [done[i][src] for src in waits[i].get(e, ())])
            split[i]["waiting_for_data"] += fin - own
        elif row == "barrier":               # a bad group: issue only
            fin = d = t + cs.issue["barrier"] * f
        else:
            fin = d = s + cs.issue.get(row, cs.issue["alu"]) * f
        split[i]["stalled_at_issue"] += s - t
        fin = last(i, e, fin)
        d = max(d, fin)
        start[i][e], end[i][e], done[i][e] = s, fin, d
        pos[i] += 1
        go_on(i, fin)


def bounds(tl: Timeline, launch: Launch, model: Model, batch: list[int], share: float = 1.0) -> dict[str, float]:
    """Each resource's busy time for the waves of one batch, with no dependency: cold bytes (stores counted
    dirty_line_factor times) over the unit's rate; issue per wave (count times cost times the SIMD-share factor f,
    as the replay charges it), the busiest wave; LDS per wave, its operations issued one after another and the last
    one back one latency later; MFMA per SIMD, one MFMA time between two starts on its unit. Never above the
    replay."""
    return demand(tl, Costs(launch, model, share), batch)


def demand(tl: Timeline, cs: Costs, batch: list[int], pick=None) -> dict[str, float]:
    """`bounds` over the events for which pick(wave index, event index) is true (all when pick is None)."""
    counts = _simd_counts(tl, batch)
    mem = 0.0
    lds: Counter = Counter()
    mfma: Counter = Counter()
    tail: dict = {}
    lds_tail: dict = {}
    issue: Counter = Counter()
    for i in batch:
        lab = tl.waves[i]
        f = cs.f(counts[(lab.wave.id.se, lab.wave.id.simd)])
        for e, row in enumerate(lab.rows):
            if pick is not None and not pick(i, e):
                continue
            kind, nbytes, scalar = cs.facts(lab.wave.events[e].code)
            if row == "memory" and not scalar:
                if kind == "store":
                    mem += nbytes * cs.dirty
                elif tl.mem.get(lab.stages[e] or "") != "hot":
                    mem += nbytes * cs.cold
            elif row == "lds":
                lds[i] += cs.issue["lds"] * f
                lds_tail[i] = max(lds_tail.get(i, 0.0), cs.lds["store" if kind == "store" else "load"][0])
            if row == "mfma":
                sk = (lab.wave.id.se, lab.wave.id.simd)
                mfma[sk] += 1
                tail[sk] = max(tail.get(sk, 0.0), cs.issue["mfma"] * f)
            issue[i] += cs.issue.get(row, cs.issue["alu"]) * f
    return {"memory": cs.stream(0.0, mem) if pick is None else mem / cs.rate_max,
            "lds": max((v + lds_tail[i] for i, v in lds.items()), default=0.0),
            "mfma": max(((n - 1) * max(cs.mfma, tail[sk]) + tail[sk] for sk, n in mfma.items()), default=0.0),
            "issue": max(issue.values(), default=0.0)}


def group_bytes(tl: Timeline, launch: Launch, model: Model) -> float:
    """Mean bytes one traced workgroup asks of the memory stream: its cold loads, and its stores at the dirty-line
    factor (what the replay charges)."""
    cs = Costs(launch, model, 1.0)
    total = 0.0
    for members in tl.groups:
        for i in members:
            lab = tl.waves[i]
            for e, row in enumerate(lab.rows):
                kind, nbytes, scalar = cs.facts(lab.wave.events[e].code)
                if row != "memory" or scalar:
                    continue
                if kind == "store":
                    total += nbytes * cs.dirty
                elif tl.mem.get(lab.stages[e] or "") != "hot":
                    total += nbytes * cs.cold
    return total / len(tl.groups) if tl.groups else 0.0


def stream_shares(model: Model, grid: int, units: int, per_group: float):
    """The traced unit's share of its own byte rate while a launch of `grid` workgroups streams.

    The chip's stream is split evenly over the units that are streaming, and no unit gets more than its own rate.
    Workgroups land on the units in turn: with more workgroups than units, every unit holds grid // units of them and
    grid % units units hold one more. The units with fewer finish first, after (grid // units) x per_group bytes
    each; the others then split the stream among themselves. Returns one share, or
    [(bytes the unit has streamed until then, share), (inf, share)] when the launch has those two phases.
    Measured on MI325X pure reads (g28, 2026-11-25): a fixed share of chip / units misses by 24-32 % on units that
    hold one workgroup more than their neighbours."""
    chip, unit = model.value("chip_bytes_per_us"), model.value("unit_bytes_per_us")

    def share(n: int) -> float:
        return min(1.0, chip / max(n, 1) / unit)
    q, r = divmod(max(int(grid), 1), max(int(units), 1))
    if q == 0 or r == 0 or per_group <= 0:
        return share(min(max(int(grid), 1), int(units)))
    return [(q * per_group, share(units)), (math.inf, share(r))]


def first_share(share) -> float:
    return float(share) if isinstance(share, (int, float)) else float(share[0][1])


def unit_share(model: Model, cycles_per_us: float, active_units: int) -> float:
    """This unit's share of its own byte rate when `active_units` units stream at once: the chip stream split
    evenly, capped at 1.0 (the unit alone)."""
    return min(1.0, model.value("chip_bytes_per_us") / max(active_units, 1) / model.value("unit_bytes_per_us"))
