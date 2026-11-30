"""The share of a kernel's cold-load bytes that reached memory, from its L2 counters (roofline/cold.py)."""
import json

import pytest

from kforge.roofline import cold, run
from kforge.roofline.diff import report
from kforge.roofline.predict import bounds, predict
from roofline_util import model, prog

LOAD = "global_load_dwordx4 v[2:5], v[6:7], off"
MODEL = model()


def test_memory_bytes_are_read_requests_times_the_line():
    assert cold.memory_bytes({"TCC_EA0_RDREQ_sum": 7965572.0, "TCC_MISS_sum": 1.0}) == 7965572 * 128
    assert cold.memory_bytes({"TCC_MISS_sum": 10.0}) == 1280 and cold.memory_bytes({}) is None


def test_cold_load_bytes_skip_hot_stages_and_scalar_loads():
    tl, lau = prog([LOAD, LOAD, "s_load_dword s3, s[0:1], 0x60", LOAD], stages=["w", "w", "w", "x"], mem={"x": "hot"})
    assert cold.cold_load_bytes(tl, lau) == 2 * 1024 and cold.vector_loads(tl, lau) == 3


def test_asked_bytes_are_the_launch_load_instructions_at_the_units_mix():
    """kx1 at 64 tokens: 1,201,904 load instructions in the launch; on the traced unit 4,400 of 4,680 loads are cold."""
    tl, lau = prog([LOAD] * 3 + [LOAD], stages=["w"] * 3 + ["x"], mem={"x": "hot"})
    assert cold.asked_bytes(tl, lau, {"SQ_INSTS_VMEM_RD": 4000.0}) == pytest.approx(4000 * 3 * 1024 / 4)


def test_without_the_launch_instruction_count_there_is_no_estimate():
    """The traced unit times the launch's workgroups gave 0.73 to 0.97 for one kernel: not used."""
    tl, lau = prog([LOAD] * 2, waves=[(s % 4, s // 4) for s in range(8)])
    assert cold.asked_bytes(tl, lau, {}) is None
    assert cold.scales({"launches": [{"kernel": "k", "grid": 512}]}, {"k": (tl, lau)},
                       {"k": {"TCC_EA0_RDREQ_sum": 100.0}}, "test") == {}


def test_scales_are_memory_over_asked_and_never_above_one():
    tl, lau = prog([LOAD] * 4, waves=[(s, 0) for s in range(4)])
    man = {"launches": [{"kernel": "k", "grid": 100}, {"kernel": "other", "grid": 1}]}
    asked = 1600 * 1024                                   # 1600 load instructions in the launch, all cold on the unit
    c = {"SQ_INSTS_VMEM_RD": 1600.0}
    got = cold.scales(man, {"k": (tl, lau)}, {"k": {**c, "TCC_EA0_RDREQ_sum": asked * 0.8 / 128}}, "test")
    assert got["k"]["scale"] == pytest.approx(0.8) and got["k"]["load_bytes"] == asked and got["k"]["source"] == "test"
    got = cold.scales(man, {"k": (tl, lau)}, {"k": {**c, "TCC_EA0_RDREQ_sum": asked * 2 / 128}}, "test")
    assert got["k"]["scale"] == 1.0
    assert cold.scales(man, {"k": (tl, lau)}, {}, "test") == {}


def test_the_replay_and_the_bound_stream_the_share_that_reached_memory():
    m = MODEL.replace(load_window=64, load_gap_ns=0, first_load_ns=0, load_latency_ns=0)
    tl, lau = prog([LOAD] * 64)
    full = predict(tl, lau, m, 0.01)
    lau.cold_scale = 0.5
    half = predict(tl, lau, m, 0.01)
    assert half.done[0][-1] == pytest.approx(full.done[0][-1] / 2, rel=0.02)
    assert bounds(tl, lau, m, tl.batches[0], 0.01)["memory"] == pytest.approx(64 * 1024 * 0.5 / 10.24)
    assert report(lau, tl, m, 0.01)["cold_scale"] == 0.5


def test_the_page_builder_reads_cold_json(tmp_path):
    from test_roofline_capture import packed_job
    out, cand = packed_job(tmp_path, launches=["k1_i512_t1"], untraced=[])
    (out / "cold.json").write_text(json.dumps({"k1_i512_t1": {"scale": 0.75, "source": "test"}}))
    pages = run.build_pages(tmp_path / "repo", "glm53moe", cand, out,
                            {"status": "ok", "profile": {"artifacts": ["roofline_cand.tar"]}})
    rep = json.loads((out / "report.json").read_text())["k1_i512_t1"]
    assert rep["cold_scale"] == 0.75 and (pages[0].parent / "cold.json").exists()
