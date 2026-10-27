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


def _node_eval():
    spec = importlib.util.spec_from_file_location("ne_test", REPO / "ops" / "mv5243" / "node_eval.py")
    ne = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ne)
    return ne


def test_code_sha_ignores_the_hip_cuid_and_survives_the_trim(tmp_path):
    from kforge.node.isa import code_sha
    def write(d, cuid):
        d.mkdir()
        (d / "kernel-hip-amdgcn-amd-amdhsa-gfx942.s").write_text(f"__hip_cuid_{cuid}:\n\ts_endpgm\n")
        (d / "kernel-host-x86_64-unknown-linux-gnu.s").write_text(f"__hip_cuid_{cuid}:\n\tret\n")
        return d
    a, b = write(tmp_path / "a", "1f2e3d4c"), write(tmp_path / "b", "99aa88bb")
    assert code_sha(a, "gfx942") == code_sha(b, "gfx942") != ""
    first = code_sha(a, "gfx942")
    (a / "kernel-host-x86_64-unknown-linux-gnu.s").unlink()          # what trim() does after the first build
    assert code_sha(a, "gfx942") == first                           # read back from isa.sha


def test_smi_index_matches_amd_smi_by_pci_address(tmp_path, monkeypatch):
    import json
    import subprocess
    from kforge.node import gpu
    dev = tmp_path / "0000:a5:00.0"
    dev.mkdir()
    monkeypatch.setattr(gpu, "_hip_order", lambda: [tmp_path / "x", dev])
    listing = [{"gpu": 0, "bdf": "0000:05:00.0"}, {"gpu": 6, "bdf": "0000:a5:00.0"}]
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, json.dumps(listing), ""))
    assert gpu.smi_index(1) == 6


class _Job:
    def __init__(self, tmp_path, extra):
        self.cfg, self.work, self.gpu, self.extra = {"optests": str(tmp_path)}, tmp_path, 0, extra


def test_power_kills_a_runner_that_hangs(tmp_path, monkeypatch):
    import sys
    ne = _node_eval()
    hang = "import time; print('start', flush=True); time.sleep(600)"
    monkeypatch.setattr(ne, "_runner", lambda b, case, how, amount: [sys.executable, "-c", hang])
    monkeypatch.setattr(ne, "_smi", lambda g: (750.0, 1500.0))
    monkeypatch.setattr(ne.gpu, "smi_index", lambda i: 0)
    monkeypatch.setattr(ne, "FINISH_GRACE_S", 1)
    real_sleep = ne.time.sleep                                     # the module is the global time module
    monkeypatch.setattr(ne.time, "sleep", lambda s: None if s >= 3 else real_sleep(min(s, 0.05)))
    out = ne.power(_Job(tmp_path, {"cases": ["P100k_s20"], "seconds": 1}), [("cand", object())])
    assert "did not finish" in out["cand"]["error"]


def test_run_group_kills_the_child_process_too(tmp_path):
    import os
    import sys
    import time
    ne = _node_eval()
    pidfile = tmp_path / "child.pid"
    script = ("import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']);"
              f" open({str(pidfile)!r}, 'w').write(str(c.pid)); time.sleep(600)")
    err = ne._run_group([sys.executable, "-c", script], _Job(tmp_path, {}), tmp_path / "run.log", 2)
    assert err.startswith("timed out")
    child = int(pidfile.read_text())
    for _ in range(50):                                            # the orphan is reaped by init shortly after
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("the profiler's child process outlived the timeout")
