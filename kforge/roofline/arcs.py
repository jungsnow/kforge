"""Dependencies between the instructions of one traced wave.

- wait arcs (exact, from the decoder): an executed `s_waitcnt` to the memory instructions it waited for;
- register arcs (exact, computed): the last writer of a register to every later reader, in one pass over the executed
  sequence (it is linear, so no control-flow graph is needed).

From them: when a load's data arrived as the wave saw it, when an instruction's inputs were ready, its slack, and the
chain of producers behind it."""
from __future__ import annotations

from dataclasses import dataclass

from .insn import defs_uses, mem_kind, row_of
from .trace import Code, Wave


@dataclass(frozen=True)
class Arc:
    src: int            # event indices in one wave
    dst: int
    kind: str           # "reg" | "wait"
    reg: str = ""


_INDEX: dict[int, tuple[list, int, dict]] = {}


def _by_dst(arcs: list[Arc]) -> dict[int, list[int]]:
    """dst -> sources, cached per arc list (the list is kept alive by the cache, so its id stays unique)."""
    hit = _INDEX.get(id(arcs))
    if hit and hit[0] is arcs and hit[1] == len(arcs):
        return hit[2]
    idx: dict[int, list[int]] = {}
    for a in arcs:
        idx.setdefault(a.dst, []).append(a.src)
    if len(_INDEX) > 64:
        _INDEX.clear()
    _INDEX[id(arcs)] = (arcs, len(arcs), idx)
    return idx


def register_arcs(wave: Wave, code: list[Code]) -> tuple[list[Arc], list[str]]:
    """Arcs from the last writer of each register an instruction reads; and the unknown mnemonics, sorted."""
    last: dict[str, int] = {}
    arcs, unknown, rules = [], set(), {}
    for e in wave.events:
        text = code[e.code].text
        if text not in rules:
            rules[text] = defs_uses(text)
        d, u, known = rules[text]
        if not known:
            unknown.add(text.split()[0])
        for r in sorted(u):
            if r in last:
                arcs.append(Arc(last[r], e.idx, "reg", r))
        for r in d:
            last[r] = e.idx
    return arcs, sorted(unknown)


def wait_arcs(wave: Wave) -> tuple[list[Arc], int]:
    """Arcs from the latest earlier execution of each listed instruction to the wait; and the count of listed
    instructions that had not executed before the wait."""
    last: dict[int, int] = {}
    arcs, missing = [], 0
    for e in wave.events:
        srcs = wave.waits.get(e.idx)
        if srcs is not None:
            found = set()
            for s in srcs:
                if s in last:
                    found.add(last[s])
                else:
                    missing += 1
            arcs.extend(Arc(j, e.idx, "wait") for j in sorted(found))
        last[e.code] = e.idx
    return arcs, missing


def _arrivals(wave: Wave, waits: list[Arc]) -> dict[int, int]:
    """src -> the end of the first wait that covers it, cached per arc list like `_by_dst`."""
    key = id(waits) ^ 0x5A5A5A5A
    hit = _INDEX.get(key)
    if hit and hit[0] is waits and hit[1] == len(waits):
        return hit[2]
    out: dict[int, int] = {}
    for a in waits:
        end = wave.events[a.dst].end
        out[a.src] = min(out.get(a.src, end), end)
    if len(_INDEX) > 64:
        _INDEX.clear()
    _INDEX[key] = (waits, len(waits), out)
    return out


def arrival(wave: Wave, waits: list[Arc], idx: int) -> int | None:
    """The end of the first wait that covers event idx: when its data had arrived, as the wave saw it."""
    return _arrivals(wave, waits).get(idx)


def ready(wave: Wave, regs: list[Arc], idx: int, waits: list[Arc] | None = None) -> int:
    """When the inputs of event idx were there: the end of its last register producer, or, with `waits`, the arrival
    of a producer that a wait covers (a load's data comes when the wait sees it, not when the load issues); the
    wave's begin if it has no producer."""
    srcs = _by_dst(regs).get(idx, [])
    arr = _arrivals(wave, waits) if waits is not None else {}
    return max((arr.get(s, wave.events[s].end) for s in srcs), default=wave.begin)


def slack(wave: Wave, regs: list[Arc], idx: int, waits: list[Arc] | None = None) -> int:
    return max(0, wave.events[idx].start - ready(wave, regs, idx, waits))


def chain(wave: Wave, code: list[Code], regs: list[Arc], idx: int) -> list[int]:
    """idx, then repeatedly the register producer that ended last, until an instruction with no producer."""
    by = _by_dst(regs)
    out = [idx]
    while by.get(out[-1]):
        out.append(max(by[out[-1]], key=lambda s: (wave.events[s].end, s)))
    return out


def is_load(text: str) -> bool:
    """A data-carrying load: a vector memory load with a vector destination, or an LDS read."""
    row = row_of(text)
    if mem_kind(text) != "load":
        return False
    return row == "lds" or (row == "memory" and any(r.startswith("v") for r in defs_uses(text)[0]))


def is_chained(wave: Wave, code: list[Code], regs: list[Arc], idx: int) -> bool:
    """True when the chain behind idx holds another data-carrying load (not a scalar kernel-argument load)."""
    return any(is_load(code[wave.events[j].code].text) for j in chain(wave, code, regs, idx)[1:])
