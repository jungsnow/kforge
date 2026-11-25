from pathlib import Path

import pytest

from kforge.roofline.trace import Code, Event, WaveId, load_launch
from roofline_util import write_launch

REAL = Path.home() / "work/att/smla_v24_att_rcv/d1/ui_output_agent_59624_dispatch_275"
CODE = [("v_add_f32 v1, v2, v3", 5, "/w/kernel.cu", 0), ("s_endpgm", 6, "/w/kernel.cu", 4)]


def wave(n=0, stitched=True, se=0, simd=0, slot=0, begin=0):
    return {"se": se, "simd": simd, "slot": slot, "n": n, "begin": begin, "end": begin + 8,
            "events": [(begin, 6, 0, 4, 0), (begin + 4, 11, 0, 4, 1)], "stitched": stitched}


def test_reads_events_code_and_waits(tmp_path):
    code = [("s_load_dword s0, s[0:1], 0x0", 10, "/w/kernel.cu", 0),
            ("global_load_dwordx4 v[2:5], v[6:7], off", 12, "/w/kernel.cu", 4),
            ("s_waitcnt vmcnt(0)", 13, "/w/kernel.cu", 8)]
    d = write_launch(tmp_path, [{"se": 0, "simd": 1, "slot": 2, "n": 0, "begin": 100, "end": 160,
                                 "events": [(100, 1, 0, 4, 0), (104, 4, 8, 12, 1), (116, 9, 40, 44, 2)],
                                 "waits": {2: [1]}}], code)
    lau = load_launch(d, kernel="k1")
    w = lau.waves[0]
    assert (lau.kernel, len(lau.code), lau.cycles_per_us) == ("k1", 3, 2000.0)
    assert w.id == WaveId(0, 1, 2, 0) and (w.begin, w.end) == (100, 160)
    assert w.events[1] == Event(idx=1, start=104, dur=12, stall=8, cls=4, code=1) and w.events[1].end == 116
    assert w.waits == {2: (1,)}
    assert lau.code[1] == Code("global_load_dwordx4 v[2:5], v[6:7], off", 12, "/w/kernel.cu", 4)


def test_unstitched_wave_is_skipped_and_named(tmp_path):      # Review Focus 1
    d = write_launch(tmp_path, [wave(n=0), wave(n=1, stitched=False)], CODE)
    lau = load_launch(d)
    assert [w.id.n for w in lau.waves] == [0] and lau.skipped == [(WaveId(0, 0, 0, 1), "not fully stitched")]


def test_launch_without_waves(tmp_path):                      # Review Focus 5
    assert load_launch(write_launch(tmp_path, [], CODE)).waves == []


def test_missing_realtime_means_no_clock(tmp_path):
    d = write_launch(tmp_path, [wave()], CODE)
    (d / "realtime.json").unlink()
    assert load_launch(d).cycles_per_us is None


def test_waves_are_sorted_and_other_files_ignored(tmp_path):
    d = write_launch(tmp_path, [wave(simd=1, begin=50), wave(simd=0, begin=50), wave(simd=2, begin=10)], CODE)
    (d / "wstates1.json").write_text("{}")
    assert [(w.begin, w.id.simd) for w in load_launch(d).waves] == [(10, 2), (50, 0), (50, 1)]


def test_repeated_wait_lists_are_kept_per_execution(tmp_path):
    """The decoder lists one entry per executed s_waitcnt, in order; a wait in a loop may wait for different loads on
    each pass, so the lists are keyed by the event index of the execution, not by code index."""
    code = [("global_load_dword v1, v[2:3], off", 1, "k.cu", 0), ("global_load_dword v4, v[2:3], off", 2, "k.cu", 4),
            ("s_waitcnt vmcnt(1)", 3, "k.cu", 8), ("s_cbranch_scc1 0", 4, "k.cu", 12)]
    ev = [(0, 4, 0, 4, 0), (4, 4, 0, 4, 1), (8, 9, 0, 4, 2), (12, 7, 0, 4, 3),
          (16, 4, 0, 4, 0), (20, 4, 0, 4, 1), (24, 9, 0, 4, 2), (28, 9, 0, 4, 2)]
    d = write_launch(tmp_path, [{"begin": 0, "end": 32, "events": ev, "waits": [(2, [0]), (2, [1, 0])]}], code)
    assert load_launch(d).waves[0].waits == {2: (0,), 6: (1, 0)}


def test_source_column_gives_file_and_line(tmp_path):
    d = write_launch(tmp_path, [], [("s_endpgm", 0, "", 0), ("s_nop 0", 7, "/a:b/k.cu", 4)])
    lau = load_launch(d)
    assert lau.code[0] == Code("s_endpgm", 0, "", 0) and lau.code[1] == Code("s_nop 0", 7, "/a:b/k.cu", 4)


def test_source_column_with_an_inline_chain_gives_the_innermost_line_and_the_frames(tmp_path):
    """Decoder 0.2 on MI355X: "kernel.cu:98 -> kernel.cu:129 -> kernel.cu:977", the instruction's own line first.
    Taking the last number gave every instruction the kernel body's line, and no stage mark applied."""
    K = "/n/c/kernel.cu"
    d = write_launch(tmp_path, [], [("v_sub_u32_e32 v6, v6, v8", 977, f"{K}:98 -> {K}:129 -> {K}", 4)])
    co = load_launch(d).code[0]
    assert (co.file, co.line) == (K, 98) and co.frames == ((K, 977), (K, 129), (K, 98))


@pytest.mark.skipif(not REAL.exists(), reason="the October trace is not on this machine")
def test_real_trace_matches_code_table():
    lau = load_launch(REAL)
    assert len(lau.waves) == 72 and len(lau.code) == 8096 and 1900 < lau.cycles_per_us < 2000
    assert lau.code[1].line == 1680 and lau.code[1].file.endswith("csrc/smla.cuh") and lau.code[1].vaddr == 15104
    from kforge.roofline.model import load_model
    from kforge.roofline.predict import bounds, predict, unit_share
    from kforge.roofline.timeline import label
    from conftest import REPO
    tl, m = label(lau, []), load_model(REPO / "knowledge/machines/gfx950.toml")
    for share in (1.0, unit_share(m, lau.cycles_per_us, 256)):          # no single-resource bound above the replay
        p = predict(tl, lau, m, share)
        for b in tl.batches:
            span = max(p.end[i][-1] for i in b) - min(p.start[i][0] for i in b)
            assert max(bounds(tl, lau, m, b, share).values()) <= span + 1
