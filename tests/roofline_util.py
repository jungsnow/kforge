"""Tiny launch directories in the thread-trace decoder's format (rocprofv3 --att, decoder 3.0.0), for the roofline
tests. `code.json` rows are `[text, 0, row, "file:line", code object, vaddr, hit, latency, stall, idle]`."""
from __future__ import annotations

import collections
import json
from pathlib import Path


def write_launch(dir: Path, waves: list[dict], code: list[tuple[str, int, str, int]],
                 realtime: dict | None = None) -> Path:
    """Write one launch directory. A wave dict is {"se", "simd", "slot", "n", "begin", "end", "events": [(start, cls,
    stall, dur, code)], "waits": {code: [codes]} or [(code, [codes]), ...] in execution order, "stitched": bool};
    code is [(text, line, file, vaddr)]. Missing wave keys default to 0, no events, no waits, stitched."""
    dir = Path(dir)
    dir.mkdir(parents=True, exist_ok=True)
    hit, lat, stall = collections.Counter(), collections.Counter(), collections.Counter()
    for w in waves:
        se, simd, slot, n = (w.get(k, 0) for k in ("se", "simd", "slot", "n"))
        events = [list(e) for e in w.get("events", [])]
        for t, c, s, d, i in events:
            hit[i] += 1
            lat[i] += d
            stall[i] += s
        waits = w.get("waits", {})
        waits = list(waits.items()) if isinstance(waits, dict) else list(waits)
        if isinstance(w.get("waits", {}), dict):     # one execution per wait: order the entries by execution
            first = {}
            for k, e in enumerate(events):
                first.setdefault(e[4], k)
            waits.sort(key=lambda kv: first.get(kv[0], len(events)))
        n_insts = len(events)
        body = {"name": f"SE{se}", "duration": w.get("end", 0) - w.get("begin", 0), "num_insts": n_insts,
                "num_stitched": n_insts if w.get("stitched", True) else n_insts - 1,
                "wave": {"begin": w.get("begin", 0), "end": w.get("end", 0), "cu": 0, "id": 0, "simd": simd,
                         "slot": slot, "instructions": events, "timeline": [[1, w.get("end", 0) - w.get("begin", 0)]],
                         "waitcnt": [[k, [[s, 0] for s in v]] for k, v in waits]}}
        (dir / f"se{se}_sm{simd}_sl{slot}_wv{n}.json").write_text(json.dumps(body))
    rows = [[text, 0, i, f"{file}:{line}" if file else "", 0, vaddr, hit[i], lat[i], stall[i], 0]
            for i, (text, line, file, vaddr) in enumerate(code)]
    (dir / "code.json").write_text(json.dumps({"code": rows, "header": "ISA, _, LineNumber, Source, Codeobj, Vaddr, "
                                                                      "Hit, Latency, Stall, Idle", "version": "3.0.0"}))
    rt = realtime if realtime is not None else {"SE0": [[0, 0], [2000, 100]]}
    (dir / "realtime.json").write_text(json.dumps(rt))
    return dir


def model(**values):
    """The predictor tests' model: 1000 cycles per microsecond, so 1 ns = 1 cycle."""
    from kforge.roofline.model import Model, Param
    base = {"issue_alu": 4, "issue_control": 4, "issue_memory": 4, "issue_lds": 4, "issue_wait": 4, "issue_barrier": 4,
            "mfma": 20, "lds_read": 60, "lds_write": 40, "simd_share": (1.0, 1.5), "load_window": 2,
            "first_load_ns": 1000, "load_latency_ns": 200, "load_gap_ns": 50, "hot_load_ns": 100,
            "unit_bytes_per_us": 1024000, "chip_bytes_per_us": 6600000, "dirty_line_factor": 5, "launch_ns": 1570}
    base.update(values)
    unit = {"simd_share": "factor", "load_window": "loads", "dirty_line_factor": "factor",
            "unit_bytes_per_us": "bytes per us", "chip_bytes_per_us": "bytes per us"}
    kind = lambda n: "time" if n.endswith(("_ns", "_per_us")) else "cycles"
    params = {n: Param(n, v, unit.get(n, "ns" if kind(n) == "time" else "cycles"), kind(n), "test", "test", "today",
                       n == "dirty_line_factor") for n, v in base.items()}
    return Model("test", params)


def prog(texts, waves=((0, 0),), waits=None, stage=None, stages=None, mem=None, begins=None, marks=None):
    """A one-launch timeline from instruction texts at 1000 cycles per microsecond. `texts` is one program for every
    wave in `waves` ((simd, slot) pairs), or one program per wave. Recorded times are 4 cycles per instruction; the
    workgroup is taken as good (bad_groups empty) unless a test sets it. Returns (timeline, launch)."""
    from kforge.roofline.timeline import label
    from kforge.roofline.trace import Code, Event, Launch, Wave, WaveId
    progs = [list(p) for p in texts] if texts and isinstance(texts[0], (list, tuple)) else [list(texts)] * len(waves)
    code, base = [], []
    for p in progs:
        base.append(len(code))
        code += [Code(t, 0, "k.cu", 4 * (len(code) + i)) for i, t in enumerate(p)]
    ws = []
    for w, ((simd, slot), p, b) in enumerate(zip(waves, progs, base)):
        begin = (begins or [0] * len(waves))[w]
        events = [Event(i, begin + 4 * i, 4, 0, 0, b + i) for i in range(len(p))]
        ws.append(Wave(WaveId(0, simd, slot, 0), begin, begin + 4 * len(p), events,
                       {k: tuple(b + s for s in v) for k, v in (waits or {}).items()}))
    lau = Launch("k", code, ws, [], 1000.0)
    tl = label(lau, marks or [])
    tl.bad_groups = []
    for lab in tl.waves:
        if stage is not None or stages is not None:
            lab.stages = list(stages) if stages is not None else [stage] * len(lab.rows)
    tl.mem = dict(mem or {})
    return tl, lau
