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
