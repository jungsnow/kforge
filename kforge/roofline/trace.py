"""Read one traced kernel launch, a `ui_output_agent_<pid>_dispatch_<n>/` directory written by the rocprofv3 thread
trace decoder: one JSON file per wave (`se<SE>_sm<SIMD>_sl<slot>_wv<n>.json`), `code.json` and `realtime.json`.

Wave instructions are `[time, class, stall, duration, code index]` in shader cycles, in execution order. A code row is
`[text, _, row, "file:line", code object, vaddr, hit, latency, stall, idle]`; its third column is the listing row,
the source line is the suffix of the fourth. `wave.waitcnt` holds one entry per executed `s_waitcnt` that waited for
something, in order; an entry is `[code index of the wait, [[code index waited for, flag], ...]]`."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

WAVE_FILE = re.compile(r"se(\d+)_sm(\d+)_sl(\d+)_wv(\d+)\.json")
TICK_US = 0.01          # one realtime tick is 10 ns


@dataclass(frozen=True)
class WaveId:
    se: int
    simd: int
    slot: int
    n: int

    def __str__(self) -> str:
        return f"SE{self.se} SIMD{self.simd} slot{self.slot} wave{self.n}"


@dataclass(frozen=True)
class Event:
    idx: int
    start: int
    dur: int
    stall: int
    cls: int
    code: int

    @property
    def end(self) -> int:
        return self.start + self.dur


@dataclass(frozen=True)
class Code:
    text: str
    line: int               # of the innermost frame
    file: str
    vaddr: int
    frames: tuple = ()      # the decoder's inline chain ((file, line), ...), outermost first; () when it gives one line


@dataclass
class Wave:
    id: WaveId
    begin: int
    end: int
    events: list[Event]
    waits: dict[int, tuple[int, ...]]       # event index of an executed s_waitcnt -> code indices it waited for


@dataclass
class Launch:
    kernel: str
    code: list[Code]
    waves: list[Wave]
    skipped: list[tuple[WaveId, str]]
    cycles_per_us: float | None
    cold_scale: float = 1.0     # share of the bytes of its cold loads that reached memory, from the L2 counters of the
    #                             same kernel (roofline/cold.py); 1.0 = not measured, every such byte is counted


def _int(v) -> int:
    return int(v) if v not in ("", None) else 0


def _source(s) -> tuple[str, int]:
    s = str(s or "")
    head, sep, tail = s.rpartition(":")
    return (head, int(tail)) if sep and tail.isdigit() else (s, 0)


def _chain(s) -> list[tuple[str, int]]:
    """The source column as frames, innermost first. The decoder writes one "file:line", or for inlined code the
    whole chain "file:line -> file:line -> ..." from the instruction's own line out to the kernel body (decoder 0.2,
    seen on MI355X 2026-11-25)."""
    return [_source(part.strip()) for part in str(s or "").split(" -> ")]


def _code(rows: list) -> list[Code]:
    out = []
    for r in rows:
        chain = _chain(r[3] if len(r) > 3 else "")
        file, line = chain[0]
        frames = tuple(reversed(chain)) if len(chain) > 1 else ()
        out.append(Code(str(r[0]), line, file, _int(r[5] if len(r) > 5 else 0), frames))
    return out


def _clock(path: Path) -> float | None:
    if not path.exists():
        return None
    rates = []
    for se, pts in json.loads(path.read_text()).items():
        if not se.startswith("SE") or not isinstance(pts, list) or len(pts) < 2:
            continue                                # "metadata" and the like
        (c0, t0), (c1, t1) = pts[0], pts[-1]
        if t1 != t0:
            rates.append((c1 - c0) / ((t1 - t0) * TICK_US))
    return sum(rates) / len(rates) if rates else None


def _waits(events: list[Event], entries: list) -> dict[int, tuple[int, ...]]:
    """Align the decoder's wait entries, in order, with the executions of the same code index."""
    out, i = {}, 0
    for code, srcs in entries:
        j = i
        while j < len(events) and events[j].code != code:
            j += 1
        if j == len(events):
            break
        out[j] = tuple(s[0] if isinstance(s, (list, tuple)) else s for s in srcs)
        i = j + 1
    return out


def load_launch(path: Path, kernel: str = "") -> Launch:
    path = Path(path)
    code = _code(json.loads((path / "code.json").read_text())["code"])
    waves, skipped = [], []
    for f in sorted(path.iterdir()):
        m = WAVE_FILE.fullmatch(f.name)
        if not m:
            continue
        wid = WaveId(*map(int, m.groups()))
        body = json.loads(f.read_text())
        w = body["wave"]
        if body.get("num_stitched", 0) < body.get("num_insts", 0):
            skipped.append((wid, "not fully stitched"))
            continue
        events = [Event(k, int(t), int(d), int(s), int(c), int(i))
                  for k, (t, c, s, d, i) in enumerate(w["instructions"])]
        waves.append(Wave(wid, int(w["begin"]), int(w["end"]), events, _waits(events, w.get("waitcnt", []))))
    waves.sort(key=lambda w: (w.begin, w.id.se, w.id.simd, w.id.slot, w.id.n))
    skipped.sort(key=lambda s: (s[0].se, s[0].simd, s[0].slot, s[0].n))
    return Launch(kernel, code, waves, skipped, _clock(path / "realtime.json"))
