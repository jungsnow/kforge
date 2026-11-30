"""How much of a kernel's cold-load bytes reached memory, from the L2 counters of the same kernel.

A vector load moves 16 B per lane, 1 KiB for a full wave. Not all of it comes from memory: a rolling window reads
rows again at the end of a run, lanes can be masked off, lanes can share a line. The L2 counters of the same kernel
and case (`kforge dev counters`) say how many 128-byte lines it asked memory for. Their ratio to the bytes of the
loads the stage marks call cold is the launch's `cold_scale` (trace.Launch): the replay and the memory bound then
stream that share. MI355X, checkpoint 04 at 64 tokens: kx1 0.88, kx2 0.81; without it both beat their memory bound.

    python -m kforge.roofline.cold OP CAND OUT_DIR COUNTERS_RESULT_JSON [CASE]

writes OUT_DIR/cold.json, {kernel: {"scale", "memory_bytes", "load_bytes", "source"}}, for the capture in OUT_DIR
(a fetched roofline job); `python -m kforge.roofline.run OP CAND OUT_DIR` then draws the pages with it."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .insn import bytes_moved, mem_kind
from .marks import parse_marks
from .timeline import Timeline, label
from .trace import Launch, load_launch

LINE = 128      # bytes of an L2 (TCC) line: one read request to memory


def memory_bytes(counters: dict) -> float | None:
    """Bytes a kernel read from memory in one call: its read requests to memory (else its L2 misses) times the line."""
    v = counters.get("TCC_EA0_RDREQ_sum") or counters.get("TCC_MISS_sum")
    return float(v) * LINE if v else None


def cold_load_bytes(tl: Timeline, launch: Launch) -> float:
    """Bytes of the traced unit's vector loads outside the stages marked hot, at 16 B a lane."""
    total = 0.0
    for lab in tl.waves:
        for e, row in enumerate(lab.rows):
            text = launch.code[lab.wave.events[e].code].text
            if row == "memory" and mem_kind(text) == "load" and not text.startswith(("s_load", "s_buffer_load")) \
                    and tl.mem.get(lab.stages[e] or "") != "hot":
                total += bytes_moved(text)
    return total


def vector_loads(tl: Timeline, launch: Launch) -> int:
    """Vector load instructions the traced unit executed (what the counter SQ_INSTS_VMEM_RD counts for the launch)."""
    n = 0
    for lab in tl.waves:
        for e, row in enumerate(lab.rows):
            text = launch.code[lab.wave.events[e].code].text
            n += row == "memory" and mem_kind(text) == "load" and not text.startswith(("s_load", "s_buffer_load"))
    return n


def asked_bytes(tl: Timeline, launch: Launch, counters: dict) -> float | None:
    """Bytes the launch's cold loads ask for: its count of load instructions (the counter SQ_INSTS_VMEM_RD) at the
    traced unit's mix of cold bytes per load. None without that counter: the traced unit alone cannot stand for the
    launch (its workgroups times the launch's grid gave 0.73 to 0.97 for one kernel on MI355X, and a unit with one
    workgroup says nothing about the others)."""
    unit, loads = cold_load_bytes(tl, launch), vector_loads(tl, launch)
    n = counters.get("SQ_INSTS_VMEM_RD")
    if not unit or not loads or not n:
        return None
    return float(n) * unit / loads


def scales(manifest: dict, launches: dict[str, tuple[Timeline, Launch]], counters: dict, source: str) -> dict:
    """{kernel: {...}} for the traced kernels the counters name. `counters` is {kernel: {counter: value}}. A kernel
    without the launch's load-instruction count gets no entry: its cold loads stay counted in full."""
    out = {}
    for la in manifest.get("launches") or []:
        k = la["kernel"]
        if k not in launches or k not in counters or k in out:
            continue
        mem = memory_bytes(counters[k])
        tl, lau = launches[k]
        asked = asked_bytes(tl, lau, counters[k]) if mem else None
        if not asked:
            continue
        out[k] = {"scale": round(min(1.0, mem / asked), 4), "memory_bytes": mem, "load_bytes": asked, "source": source}
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m kforge.roofline.cold", description="Write cold.json for a capture "
                                 "from the L2 counters of the same kernels.")
    ap.add_argument("op")
    ap.add_argument("cand", help="the kernel directory that was traced (its kernel.cu holds the stage marks)")
    ap.add_argument("out", help="the capture's local job directory (result.json and the fetched tar)")
    ap.add_argument("counters", help="result.json of a `kforge dev counters` job of the same kernel")
    ap.add_argument("case", nargs="?", help="the case in the counters result (default: the capture's case)")
    a = ap.parse_args(argv)
    from .run import _unpack
    out = Path(a.out)
    res = json.loads((out / "result.json").read_text())
    names = (res.get("profile") or {}).get("artifacts") or res.get("artifacts") or []
    src = Path(a.cand) / "kernel.cu"
    marks = parse_marks("kernel.cu", src.read_text()) if src.exists() else []
    launches = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            _unpack(out / name, Path(tmp))
        manifest = json.loads((Path(tmp) / "manifest.json").read_text())
        for la in manifest.get("launches") or []:
            lau = load_launch(Path(tmp) / la["dir"], kernel=la["kernel"])
            if lau.waves and la["kernel"] not in launches:
                launches[la["kernel"]] = (label(lau, marks), lau)
    case = a.case or manifest.get("case")
    prof = (json.loads(Path(a.counters).read_text()).get("profile") or {}).get("cand") or {}
    if case not in prof:
        raise SystemExit(f"{a.counters} has no counters of case {case}: it has {', '.join(sorted(prof)) or 'none'}")
    got = scales(manifest, launches, prof[case].get("kernels") or {}, f"L2 counters, {Path(a.counters).parent.name}, {case}")
    (out / "cold.json").write_text(json.dumps(got, indent=1))
    for k, v in got.items():
        print(f"{k}: {v['scale']:.3f} ({v['memory_bytes'] / 1e6:.1f} MB from memory of {v['load_bytes'] / 1e6:.1f} MB "
              f"asked by cold loads)")
    return got


if __name__ == "__main__":
    main()
