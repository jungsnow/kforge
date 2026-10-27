"""Profiling modes: thread-trace summaries, the case parser, and the readable output of each profiler."""
import csv
import importlib.util
from pathlib import Path

import pytest

from kforge import profile
from kforge.node import att

REPO = Path(__file__).resolve().parents[1]


def _stats_csv(path: Path) -> Path:
    """A tiny stats CSV: per-row code (hit 2) around a loop body (hit 64) of two tiles separated by barriers."""
    rows = [("s_load_dword s0, s[0:1], 0x0", 2, 400, 380)]
    body = ["s_barrier", "ds_read_b128 v[0:3], v4", "s_waitcnt lgkmcnt(0)"]
    body += ["v_mfma_f32_16x16x16_bf16 v[8:11], v[0:1], v[2:3], v[8:11]"] * 4
    body += ["v_exp_f32 v5, v5", "v_add_f32 v6, v6, v5", "global_load_dwordx4 v[12:15], v[16:17], off", "s_nop 0"]
    body = body * 2 + [f"v_mov_b32 v{20 + i}, 0" for i in range(40)]      # > 50 instructions: a real body
    for ins in body:
        lat, st = (64, 48) if ins.startswith("v_mfma") else (300, 280) if ins == "s_nop 0" else (8, 2)
        rows.append((ins, 64, 64 * lat, 64 * st))
    with open(path, "w", newline="") as f:          # instructions hold commas: the real CSV quotes them
        w = csv.writer(f)
        w.writerow(["Vaddr", "Instruction", "Hitcount", "Latency", "Stall"])
        w.writerows([4 * i, ins, h, lat, st] for i, (ins, h, lat, st) in enumerate(rows))
    return path


def test_summarize_finds_the_body_and_splits_a_tile(tmp_path):
    s = att.summarize(_stats_csv(tmp_path / "stats_x.csv"))
    assert s["body_hits"] == 64 and s["mfma_per_pass"] == 8
    assert s["classes"]["mfma"]["n"] == 8
    kinds = [seg["kind"] for seg in s["segments"]]
    assert "mfma run" in kinds and "gap" in kinds
    assert s["top_stalls"][0]["inst"].startswith("s_nop")         # the biggest stall comes first
    assert 0 < s["body_share_of_traced_cycles"] < 1
    assert "cycles per pass" in att.text(s)


def test_profile_case_names():
    spec = importlib.util.spec_from_file_location("ne", REPO / "ops" / "mv5243" / "node_eval.py")
    ne = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ne)
    assert ne.profile_case("P100k_s20") == (100000, "s20")
    assert ne.profile_case("P8K_s23") == (8192, "s23")
    with pytest.raises(ValueError):
        ne.profile_case("P8K")


def test_render_counters_and_power():
    res = {"status": "ok", "profile": {
        "cand": {"P100k_s20": {"TCC_REQ_sum": 2e8, "TCC_HIT_sum": 1e8, "TCC_MISS_sum": 1e8, "TCC_EA0_RDREQ_sum": 9e7,
                               "l2_hit_rate": 0.5}},
        "base": {"P100k_s20": {"TCC_REQ_sum": 2e8, "TCC_HIT_sum": 8e7, "TCC_MISS_sum": 1.2e8,
                               "TCC_EA0_RDREQ_sum": 1.1e8, "l2_hit_rate": 0.4}}}}
    text = profile.render("counters", res)
    assert "L2 hit rate 50.0%" in text and "misses -16.7 %" in text
    res = {"status": "ok", "profile": {"cand": {"case": "P8K_s20", "watts": 750.0, "mhz": 1600.0, "us_per_call": 9000.0},
                                       "base": {"case": "P8K_s20", "watts": 750.0, "mhz": 1500.0,
                                                "us_per_call": 9900.0}}}
    text = profile.render("power", res)
    assert "speedup 1.100x" in text and "clock +6.7 %" in text


def test_render_reports_job_failures_and_missing_support():
    assert "contaminated" in profile.render("trace", {"status": "contaminated", "reason": "busy"})
    assert "no profiling support" in profile.render("power", {"status": "ok"})


def test_attempt_tools_include_the_profilers():
    from kforge.prompt import PROFILE_TOOLS, TOOLS
    assert set(PROFILE_TOOLS) <= set(TOOLS) and {"compile", "check", "bench"} <= set(TOOLS)
    text = (REPO / "prompts" / "attempt.md").read_text()
    for name in TOOLS:
        assert "{" + name + "}" in text
