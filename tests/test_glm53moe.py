import importlib.util
import sys

import pytest

from conftest import REPO
from kforge.config import load_op

OP = REPO / "ops" / "glm53moe"
CFG = {"spec_hbm_tbps": 8.0, "measured_hbm_tbps": 7.01, "measured_bf16_tflops": 1489.0}


@pytest.fixture(scope="module")
def ne():
    spec = importlib.util.spec_from_file_location("glm53moe_node_eval", OP / "node_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def moe():
    sys.path.insert(0, str(OP))
    import node_moe
    return node_moe


def trow(case, cand, us, status="ok", experts=9, kernels=(("k1h_i512_t1(Args) [clone .kd]", 1, 8.5),)):
    return {"kind": "time", "case": case, "candidate": cand, "status": status, "us": us, "experts": experts,
            "kernels": [list(k) for k in kernels], "notes": "boom"}


def test_op_and_checkpoints_load(ne):
    op = load_op(REPO, "glm53moe")
    assert op.arch == "gfx950" and op.target_cases == ("T1", "T2", "T4", "T8", "T16", "T32", "T64")
    ck = OP / "checkpoints"
    assert op.start == ck / "04-expert-major" and ne.variant(op.start) == 19      # 3 + the expert-major bit (16)
    assert "kx1_i512" in (op.start / "kernel.cu").read_text()
    assert ne.variant(ck / "00-two-launch") == 3 and ne.variant(ck / "01-one-launch") == 7
    assert (ck / "00-two-launch" / "kernel.cu").read_text() == (ck / "01-one-launch" / "kernel.cu").read_text()


def test_case_names(moe):
    assert moe.parse_case("T16") == (16, "random")
    assert moe.parse_case("T4s") == (4, "skew2") and moe.parse_case("T64x") == (64, "same")
    for bad in ("T0", "T65", "16", "T16z", "D8K_B16"):
        with pytest.raises(ValueError):
            moe.parse_case(bad)


def test_kernel_names_from_symbols_and_from_the_profiler(ne):
    assert ne.kernel_base("_Z11k1h_i512_t14Args") == "k1h_i512_t1"
    assert ne.kernel_base("_Z10k2_i512_n84Args.kd") == "k2_i512_n8"
    assert ne.kernel_base("_ZN12_GLOBAL__N_13fooE4Args") == "foo"
    assert ne.kernel_base("kf_floor_read") == "kf_floor_read"
    assert ne.launched_base("k1h_i512_t1(Args) [clone .kd]") == "k1h_i512_t1"
    assert ne.launched_base("void ns::k<2, 8>(Args) [clone .kd]") == "k"
    assert ne.launched_base("_Z10k2_i512_n84Args.kd") == "k2_i512_n8"


def test_variant_file_must_be_one_integer(ne, tmp_path):
    assert ne.variant(tmp_path) == 3
    (tmp_path / "variant.txt").write_text("7\n")
    assert ne.variant(tmp_path) == 7
    for bad in ("", "3 4", "-1", "x", "3; rm -rf /"):
        (tmp_path / "variant.txt").write_text(bad)
        with pytest.raises(ValueError):
            ne.variant(tmp_path)


def test_floors_are_the_distinct_experts_bytes(ne):
    floor, sol = ne.floors(9, 1, CFG)                       # 9 experts x 6 MiB = 56.6 MB
    assert floor == pytest.approx(9 * 6 * 2**20 / 8.0e12 * 1e6) and floor == pytest.approx(7.08, abs=0.01)
    assert sol == pytest.approx(8.08, abs=0.01) and sol > floor
    assert ne.floors(239, 64, CFG)[1] == pytest.approx(214.5, abs=0.2)


def test_merge_pairs_candidate_and_incumbent_and_keeps_the_read_floors(ne):
    timings, checks = {}, []
    rows = [trow("T1", ne.CAND, 14.0), trow("T1", ne.INC, 21.0),
            {"kind": "time", "case": "T1", "candidate": "floor_k1", "status": "ok", "us": 6.9},
            {"kind": "time", "case": "T1", "candidate": "floor_k2", "status": "ok", "us": 4.5},
            {"kind": "time", "case": "T1", "candidate": "floor_all", "status": "ok", "us": 9.4},
            trow("T3", ne.CAND, 27.0, experts=23), trow("T3", ne.INC, 28.0, experts=23)]
    assert ne.merge(rows, ["T1"], ["T3"], CFG, timings, checks) == ""
    assert ne.merge([trow("T1", ne.CAND, 15.0), trow("T1", ne.INC, 20.0)], ["T1"], ["T3"], CFG, timings, checks) == ""
    t = timings["T1"]
    assert t["runs"] == [{"cand_us": 14.0, "inc_us": 21.0}, {"cand_us": 15.0, "inc_us": 20.0}]
    assert t["target"] and not t["hidden"] and t["experts"] == 9
    assert t["read2_us"] == pytest.approx(11.4) and t["read1_us"] == 9.4
    assert timings["T3"]["hidden"] and not timings["T3"]["target"] and "read1_us" not in timings["T3"]
    assert checks == []


def test_merge_failures(ne):
    timings, checks = {}, []
    assert "incumbent error" in ne.merge([trow("T1", ne.CAND, 14.0), trow("T1", ne.INC, 0, status="error")],
                                         ["T1"], [], CFG, timings, checks)
    assert ne.merge([trow("T2", ne.CAND, 0, status="error"), trow("T2", ne.INC, 21.0)], ["T2"], [], CFG, timings,
                    checks) == ""
    assert "T2" not in timings and checks[0]["case"] == "T2" and not checks[0]["passed"] and "boom" in checks[0]["note"]


def test_checks_of_reports_failures_missing_cases_and_a_failing_incumbent(ne):
    def crow(case, cand, status, xs=1.0):
        return {"kind": "check", "case": case, "x_scale": xs, "candidate": cand, "status": status, "l2": 0.0026,
                "notes": "L2 0.5"}
    rows = [crow("T1", ne.CAND, "ok"), crow("T1", ne.CAND, "fail", 13.0), crow("T1", ne.INC, "ok"),
            crow("T3", ne.INC, "fail"), crow("T3", ne.CAND, "ok")]
    got = ne.checks_of(rows, {"T1": "visible", "T3": "edge", "T9": "edge"}, ["T1", "T3", "T9"], "rc -11: fault")
    by = {c["case"]: c for c in got}
    assert by["T1@x1"]["passed"] and by["T1@x1"]["set"] == "visible"
    assert not by["T1@x13"]["passed"] and "L2 0.5" in by["T1@x13"]["note"]
    assert not by["base T3@x1"]["passed"] and by["base T3@x1"]["set"] == "base"
    assert not by["T9"]["passed"] and "rc -11" in by["T9"]["note"]
    assert by["T3@x1"]["passed"] and len(got) == 5


def test_identity_accepts_only_the_candidates_own_kernels(ne):
    own = ["k1h_i512_t1", "k2_i512_n1"]
    ok = [trow("T1", ne.CAND, 14.0, kernels=(("k1h_i512_t1(Args) [clone .kd]", 1, 8.5),
                                              ("k2_i512_n1(Args) [clone .kd]", 1, 5.4),
                                              ("__amd_rocclr_fillBufferAligned.kd", 1, 1.0)))]
    assert ne.identity(ok, own)["ok"]
    foreign = [trow("T1", ne.CAND, 14.0, kernels=(("void ck::kernel_moe_gemm<int>(Arg) [clone .kd]", 1, 9.0),))]
    res = ne.identity(foreign, own)
    assert not res["ok"] and "kernel_moe_gemm" in res["detail"]
    assert ne.identity([trow("T1", ne.INC, 14.0, kernels=(("other(Args)", 1, 1.0),))], own)["ok"]   # not the candidate
    assert not ne.identity(ok, [])["ok"]


def test_whole_kernel_trace_summary(ne):
    rows = [{"Instruction": "global_load_dwordx4 v[0:3], v4, s[2:3]", "Hitcount": "64", "Latency": "640",
             "Stall": "0", "Vaddr": "100"},
            {"Instruction": "s_waitcnt vmcnt(7)", "Hitcount": "64", "Latency": "9000", "Stall": "8800",
             "Vaddr": "104"},
            {"Instruction": "v_mfma_f32_16x16x32_bf16 a[0:3], v[0:7], v[8:15], a[0:3]", "Hitcount": "64",
             "Latency": "1280", "Stall": "100", "Vaddr": "108"},
            {"Instruction": "v_add_f32 v0, v1, v2", "Hitcount": "64", "Latency": "80", "Stall": "0", "Vaddr": "112"}]
    s = ne.whole(rows, top=2)
    assert s["insts"] == 4 and s["cycles"] == 11000 and s["stall"] == 8900 and s["hits_max"] == 64
    assert list(s["classes"])[0] == "waitcnt" and s["classes"]["waitcnt"] == {"n": 1, "cycles": 9000, "stall": 8800}
    assert s["classes"]["mfma"]["cycles"] == 1280 and s["classes"]["other valu"]["n"] == 1
    assert [t["addr"] for t in s["top"]] == [104, 108]


def test_profile_case_specs(ne):
    assert ne.profile_specs(["T1", "T16:0+2", "T64:1:cand+floor", "T4s::base"]) == [
        ("T1", None, None), ("T16", [0, 2], None), ("T64", [1], ["cand", "floor"]), ("T4s", None, ["base"])]
    for bad in (["T99"], ["T1:x"], ["T1:0:cand:more"]):
        with pytest.raises(ValueError):
            ne.profile_specs(bad)


# -- roofline capture (the node side of `kforge dev roofline`) --------------------------------------------------------
def test_traced_build_with_another_instruction_stream_is_an_error(ne):
    assert ne.roofline_check("abc", "abd") == \
        "the traced build's instruction stream differs from the timed build's (abc != abd)"
    assert ne.roofline_check("abc", "abc") is None
    assert "cannot compare" in ne.roofline_check("", "")      # no device assembly: equality is not proven


def test_runner_accepts_the_new_regimes(ne):
    assert ne.regime_args("replay", {"roofline_replays": 6, "roofline_iteration": "[330-330]"}) == \
        ("replay", 6, "[330-330]")
    assert ne.regime_args("first", {}) == ("once", 1, None)
    assert ne.regime_args("warm", {"roofline_warm_calls": 40}) == ("warm", 40, "[40-40]")
    with pytest.raises(ValueError):
        ne.regime_args("fast", {})


def test_roofline_settings_in_op_toml(ne):
    node = load_op(REPO, "glm53moe").node
    assert node["roofline_debug_flags"] == ["-gline-tables-only"]
    assert ne.regime_args("replay", node) == ("replay", 6, "[330-330]") and ne.regime_args("warm", node)[1] == 40


def test_kernel_trace_gives_the_launched_kernels_and_their_workgroups(ne, tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "run_kernel_trace.csv").write_text(
        '"Kind","Dispatch_Id","Kernel_Name","Workgroup_Size_X","Workgroup_Size_Y","Workgroup_Size_Z",'
        '"Grid_Size_X","Grid_Size_Y","Grid_Size_Z"\n'
        '"KERNEL_DISPATCH",1,"k1_i512_t1(Args) [clone .kd]",256,1,1,32768,1,1\n'
        '"KERNEL_DISPATCH",2,"kx0_s9(Args) [clone .kd]",256,1,1,256,1,1\n'
        '"KERNEL_DISPATCH",3,"k1_i512_t1(Args) [clone .kd]",256,1,1,32768,1,1\n')
    assert ne.kernel_trace(tmp_path) == {"k1_i512_t1": 128, "kx0_s9": 1}
    assert ne.kernel_trace(tmp_path / "none") == {}


def test_launch_listing_names_kernels_and_the_untraced(ne, tmp_path):
    sys.path.insert(0, str(REPO / "tests"))
    from roofline_util import write_launch
    for n, (sym, waves) in enumerate([("_Z10k1_i512_t14Args", 2), ("_Z10k2_i512_n14Args", 0)]):
        name = f"ui_output_agent_9_dispatch_{n + 1}"
        write_launch(tmp_path / "x" / name, [{"simd": s, "begin": 0, "end": 8, "events": [(0, 6, 0, 4, 0)]}
                                             for s in range(waves)], [("s_endpgm", 1, "k.cu", 0)])
        (tmp_path / "x" / f"stats_{name}.csv").write_text(
            '"CodeObj","Vaddr","Instruction","Hitcount","Latency","Stall","Idle","Source"\n'
            f'1,0,"; {sym}",0,0,0,0,""\n1,0,"s_endpgm",1,4,0,0,""\n')
    launches, untraced = ne.roofline_launches(tmp_path, ["k1_i512_t1", "k2_i512_n1", "kx0_s9"], {"k1_i512_t1": 128})
    assert launches == [{"kernel": "k1_i512_t1", "dispatch": 1, "dir": "x/ui_output_agent_9_dispatch_1", "waves": 2,
                         "grid": 128}]
    assert untraced == ["k2_i512_n1", "kx0_s9"]


def test_roofline_capture_packs_what_the_mac_reads(ne, tmp_path, monkeypatch):
    """The node's capture (build, rocprofv3 and the symbolizer faked) gives a tar that build_pages turns into pages."""
    import json
    import types
    from pathlib import Path
    sys.path.insert(0, str(REPO / "tests"))
    from roofline_util import write_launch
    from kforge.node import hipext
    from kforge.roofline import run

    def fake_build(job, src_dir, source="kernel.cu", extra=()):
        bdir = tmp_path / ("traced" if extra else "timed")
        bdir.mkdir(exist_ok=True)
        (bdir / "kernel-hip-amdgcn-amd-amdhsa-gfx950.s").write_text(
            ("\t.loc\t0 3 1\n.Ltmp0:\n" if extra else "") + "\tglobal_load_dwordx4 v[2:5], v[6:7], off\n\ts_endpgm\n")
        (bdir / "kernel-hip-amdgcn-amd-amdhsa-gfx950.out").write_bytes(b"ELF")
        (bdir / "kernel-hip-amdgcn-amd-amdhsa-gfx950.o").write_bytes(b"ELF relocatable")
        return hipext.Built(True, ("b" if extra else "a") * 24, name="kf", so=str(bdir / "kf.so"),
                            resources={"_Z10k1_i512_t14Args": {"vgpr": 64, "lds": 0, "waves_per_simd": 8}},
                            globals=["k1_i512_t1", "kx0_s9"], isa_sha="x" if extra else "y")

    ran = []

    def fake_run(cmd, job, log, timeout):
        ran.append(cmd)
        d = Path(cmd[cmd.index("-d") + 1])
        name = "ui_output_agent_5_dispatch_330"
        code = [("global_load_dwordx4 v[2:5], v[6:7], off", 3, "/n/kernel.cu", 0x40),
                ("s_endpgm", 4, "/n/kernel.cu", 0x48)]
        if "--att" in cmd and cmd[cmd.index("--kernel-include-regex") + 1] == "k1_i512_t1":   # kx0 leaves no wave
            write_launch(d / "host" / name, [{"simd": s, "events": [(0, 4, 0, 4, 0), (4, 11, 0, 4, 1)], "end": 8}
                                             for s in range(4)], code)
            (d / "host" / f"stats_{name}.csv").write_text(
                '"CodeObj","Vaddr","Instruction","Hitcount","Latency","Stall","Idle","Source"\n'
                '1,64,"; _Z10k1_i512_t14Args",0,0,0,0,""\n')
        (d / "host").mkdir(parents=True, exist_ok=True)
        (d / "host" / "5_kernel_trace.csv").write_text(
            '"Kernel_Name","Workgroup_Size_X","Grid_Size_X"\n"k1_i512_t1(Args) [clone .kd]",256,8192\n'
            '"kx0_s9(Args) [clone .kd]",256,256\n')
        return "ok"

    monkeypatch.setattr(ne, "build", fake_build)
    monkeypatch.setattr(ne, "_run_group", fake_run)
    def fake_chains(elf, addrs, sym):          # the .o resolves too, at shifted code (its .text starts at 0)
        if elf.suffix == ".o":
            return {0x40: [("/n/kernel.cu", 120)], 0x48: [("/n/kernel.cu", 121)]}
        return {0x40: [("/n/kernel.cu", 3)], 0x48: [("/n/kernel.cu", 4)]}

    monkeypatch.setattr(ne.inline, "chains", fake_chains)
    jd = tmp_path / "job"
    (jd / "cand").mkdir(parents=True)
    (jd / "cand" / "kernel.cu").write_text("// @stage weights cold\nx;\nw = ntload(p);\n// @end\n")
    job = types.SimpleNamespace(cfg={"att_decoder": "/opt/att", "optests": "/o"}, extra={"cases": ["T1"]},
                                arch="gfx950", dir=jd, cand=jd / "cand", work=jd / "work", mode="roofline")
    job.work.mkdir()
    timed = fake_build(job, job.cand)
    prof = ne.roofline(job, [("cand", timed, 19)], None)
    c = prof["cand"]
    assert prof["artifacts"] == ["roofline_cand.tar"] and c["isa_same"] and c["error"] is None, c
    assert c["inline_object"] == "kernel-hip-amdgcn-amd-amdhsa-gfx950.out"
    assert c["inline_match"] == {"kernel-hip-amdgcn-amd-amdhsa-gfx950.out": 1.0}
    assert c["launches"] == [{"kernel": "k1_i512_t1", "dispatch": 330, "dir": "pass0/host/ui_output_agent_5_dispatch_330",
                              "waves": 4, "grid": 32}] and c["untraced"] == ["kx0_s9"]
    # one listing run without the thread trace, then one traced run per kernel, in launch order
    assert ["--att" in cmd for cmd in ran] == [False, True, True] and c["passes"] == ["k1_i512_t1", "kx0_s9"]
    pages = run.build_pages(tmp_path / "repo", "glm53moe", job.cand, jd, {"status": "ok", "profile": prof})
    assert sorted(p.name for p in pages) == ["index.html", "k1_i512_t1.html"]
    rep = json.loads((jd / "report.json").read_text())["k1_i512_t1"]
    assert rep["waves"] == 4 and {s["name"] for s in rep["roles"][0]["stages"]} >= {"weights"}
    assert rep["occupancy"]["waves_per_simd"] == 8


def test_roofline_capture_stops_when_the_instruction_stream_differs(ne, tmp_path, monkeypatch):
    import types
    from kforge.node import hipext

    def fake_build(job, src_dir, source="kernel.cu", extra=()):
        bdir = tmp_path / ("traced" if extra else "timed")
        bdir.mkdir(exist_ok=True)
        (bdir / "k-hip-amdgcn-amd-amdhsa-gfx950.s").write_text("\ts_nop 0\n" if extra else "\ts_endpgm\n")
        return hipext.Built(True, "c" * 24, so=str(bdir / "kf.so"), globals=["k1"])

    monkeypatch.setattr(ne, "build", fake_build)
    monkeypatch.setattr(ne, "_run_group", lambda *a: pytest.fail("traced although the streams differ"))
    job = types.SimpleNamespace(cfg={"att_decoder": "/opt/att"}, extra={"cases": ["T1"]}, arch="gfx950",
                                dir=tmp_path, cand=tmp_path, work=tmp_path, mode="roofline")
    prof = ne.roofline(job, [("cand", fake_build(job, tmp_path), 19)], None)
    assert prof["artifacts"] == [] and "differs from the timed build" in prof["cand"]["error"]


def test_checkpoint_marks_parse_and_cover_every_kernel():
    from kforge.roofline.marks import parse_marks
    src = (REPO / "ops/glm53moe/checkpoints/04-expert-major/kernel.cu").read_text()
    marks = parse_marks("kernel.cu", src)
    names = {m.name for m in marks if m.kind == "stage"}
    assert {"args", "routing", "x-to-lds", "h-to-lds", "weights", "mfma", "act", "h-store", "result-store", "worklist",
            "sum"} <= names
    assert sum(m.kind == "loop" for m in marks) >= 4
    mem = {}
    for m in marks:
        if m.kind == "stage":
            assert mem.setdefault(m.name, m.mem) == m.mem, f"{m.name} is marked both {mem[m.name]} and {m.mem}"
    assert mem["weights"] == "cold" and mem["routing"] == mem["x-to-lds"] == mem["h-to-lds"] == "hot"


def test_roofline_capture_refuses_inline_chains_that_disagree_with_the_trace(ne, tmp_path, monkeypatch):
    import types
    from pathlib import Path
    sys.path.insert(0, str(REPO / "tests"))
    from roofline_util import write_launch
    from kforge.node import hipext

    def fake_build(job, src_dir, source="kernel.cu", extra=()):
        bdir = tmp_path / ("traced" if extra else "timed")
        bdir.mkdir(exist_ok=True)
        (bdir / "k-hip-amdgcn-amd-amdhsa-gfx950.s").write_text("\ts_endpgm\n")
        (bdir / "k-hip-amdgcn-amd-amdhsa-gfx950.o").write_bytes(b"ELF relocatable")
        return hipext.Built(True, "c" * 24, so=str(bdir / "kf.so"), globals=["k1"])

    def fake_run(cmd, job, log, timeout):
        d = Path(cmd[cmd.index("-d") + 1]) / "ui_output_agent_1_dispatch_2"
        write_launch(d, [{"events": [(0, 11, 0, 4, 0)], "end": 4}], [("s_endpgm", 7, "/n/kernel.cu", 0x40)])
        (d.parent / f"stats_{d.name}.csv").write_text('"Instruction"\n"; _Z2k1v"\n')
        return "ok"

    monkeypatch.setattr(ne, "build", fake_build)
    monkeypatch.setattr(ne, "_run_group", fake_run)
    monkeypatch.setattr(ne.inline, "chains", lambda elf, addrs, sym: {0x40: [("/n/kernel.cu", 1)]})
    job = types.SimpleNamespace(cfg={"att_decoder": "/opt/att", "optests": "/o"}, extra={"cases": ["T1"]},
                                arch="gfx950", dir=tmp_path, cand=tmp_path, work=tmp_path, mode="roofline")
    prof = ne.roofline(job, [("cand", fake_build(job, tmp_path), 19)], None)
    assert prof["cand"]["launches"] and "inline_object" not in prof["cand"]
    assert "inline" in prof["cand"]["error"]
    assert prof["cand"]["inline_match"] == {"k-hip-amdgcn-amd-amdhsa-gfx950.o": 0.0}


def test_roofline_traces_the_pure_read_when_the_case_names_the_floor(ne, tmp_path, monkeypatch):
    """`--cases T1::floor@512`: the op's pure-read kernel with 512 workgroups, built with line tables (Task 12's
    calibration runs)."""
    import types
    from pathlib import Path
    sys.path.insert(0, str(REPO / "tests"))
    from roofline_util import write_launch
    from kforge.node import hipext
    built, ran = [], []

    def fake_build(job, src_dir, source="kernel.cu", extra=()):
        built.append((source, tuple(extra)))
        bdir = tmp_path / f"{source}-{'traced' if extra else 'timed'}"
        bdir.mkdir(exist_ok=True)
        (bdir / "k-hip-amdgcn-amd-amdhsa-gfx950.s").write_text("\tglobal_load_dwordx4 v[0:3], v4, off\n")
        return hipext.Built(True, ("f" if source == "binding.cu" else "c") * 24, so=str(bdir / "kf.so"),
                            globals=["kf_floor_read"] if source == "binding.cu" else ["k1_i512_t1"])

    def fake_run(cmd, job, log, timeout):
        ran.append(cmd)
        d = Path(cmd[cmd.index("-d") + 1]) / "ui_output_agent_1_dispatch_2"
        write_launch(d, [{"events": [(0, 4, 0, 4, 0)], "end": 4}], [("global_load_dwordx4 v[0:3], v4, off", 0, "", 0)])
        (d.parent / f"stats_{d.name}.csv").write_text('"Instruction"\n"; _Z13kf_floor_readPKhxiPj"\n')
        return "ok"

    monkeypatch.setattr(ne, "build", fake_build)
    monkeypatch.setattr(ne, "_run_group", fake_run)
    monkeypatch.setattr(ne.inline, "chains", lambda *a: {})
    job = types.SimpleNamespace(cfg={"att_decoder": "/opt/att", "optests": "/o"}, extra={"cases": ["T1::floor@512"]},
                                arch="gfx950", dir=tmp_path, cand=tmp_path, work=tmp_path, mode="roofline")
    floor = fake_build(job, ne.HERE, "binding.cu")
    prof = ne.roofline(job, [("cand", fake_build(job, tmp_path), 19)], floor)
    c = prof["cand"]
    assert c["target"] == "floor@512" and c["build"] == "f" * 16 and c["case"] == "T1" and c["isa_same"]
    assert ("binding.cu", ("-gline-tables-only",)) in built
    cmd = ran[0]
    assert cmd[cmd.index("--kernel-include-regex") + 1] == "kf_floor_read" and cmd[-4:-2] == ["floor@512", "T1"]
    assert c["launches"][0]["kernel"] == "kf_floor_read"


def _foreign_job(tmp_path, **kw):
    import types
    d = dict(cfg={"att_decoder": "/opt/att", "optests": "/o"}, extra={"cases": ["T1::floor@256"]}, arch="gfx942",
             op_arch="gfx950", machine="mi325x", dir=tmp_path, cand=tmp_path, inc=tmp_path, work=tmp_path,
             mode="roofline")
    d.update(kw)
    return types.SimpleNamespace(**d)


def _fake_node(ne, tmp_path, monkeypatch):
    """Builds and traced runs that touch no compiler and no GPU; returns the list of (source, extra flags) built."""
    from pathlib import Path
    sys.path.insert(0, str(REPO / "tests"))
    from roofline_util import write_launch
    from kforge.node import hipext
    built = []

    def fake_build(job, src_dir, source="kernel.cu", extra=()):
        built.append((source, tuple(extra)))
        bdir = tmp_path / f"{source}-{'traced' if extra else 'timed'}"
        bdir.mkdir(exist_ok=True)
        (bdir / f"k-hip-amdgcn-amd-amdhsa-{job.arch}.s").write_text("\tglobal_load_dwordx4 v[0:3], v4, off\n")
        return hipext.Built(True, ("f" if source == "binding.cu" else "c") * 24, so=str(bdir / "kf.so"),
                            globals=["kf_floor_read"] if source == "binding.cu" else ["k1_i512_t1"])

    def fake_run(cmd, job, log, timeout):
        d = Path(cmd[cmd.index("-d") + 1]) / "ui_output_agent_1_dispatch_2"
        write_launch(d, [{"events": [(0, 4, 0, 4, 0)], "end": 4}], [("global_load_dwordx4 v[0:3], v4, off", 0, "", 0)])
        (d.parent / f"stats_{d.name}.csv").write_text('"Instruction"\n"; _Z13kf_floor_readPKhxiPj"\n')
        return "ok"

    monkeypatch.setattr(ne, "build", fake_build)
    monkeypatch.setattr(ne, "_run_group", fake_run)
    monkeypatch.setattr(ne.inline, "chains", lambda *a: {})
    return built


def test_on_another_arch_the_pure_read_runs_without_the_ops_kernels(ne, tmp_path, monkeypatch):
    """g28 (gfx942): the MoE kernels need gfx950, the fixed pure-read kernel does not."""
    built = _fake_node(ne, tmp_path, monkeypatch)
    out = ne._evaluate(_foreign_job(tmp_path))
    assert out["status"] == "ok" and {s for s, _ in built} == {"binding.cu"}        # kernel.cu is never compiled
    c = out["profile"]["cand"]
    assert c["target"] == "floor@256" and c["arch"] == "gfx942" and c["machine"] == "mi325x" and c["isa_same"]
    assert c["launches"][0]["kernel"] == "kf_floor_read" and out["build"]["floor"]["ok"]
    assert "cand" not in out["build"]


@pytest.mark.parametrize("mode, cases", [("roofline", ["T1"]), ("roofline", ["T1::cand"]), ("bench", ["T1::floor@256"]),
                                         ("compile", None)])
def test_on_another_arch_a_job_that_needs_the_ops_kernels_is_refused(ne, tmp_path, monkeypatch, mode, cases):
    built = _fake_node(ne, tmp_path, monkeypatch)
    out = ne._evaluate(_foreign_job(tmp_path, mode=mode, extra={"cases": cases} if cases else {}))
    assert out["status"] == "error" and built == []
    assert "need gfx950" in out["reason"] and "on gfx942" in out["reason"] and "T1::floor@256" in out["reason"]


def test_prebuild_on_another_arch_builds_only_the_pure_read(ne, tmp_path, monkeypatch):
    built = _fake_node(ne, tmp_path, monkeypatch)
    (tmp_path / "kernel.cu").write_text("// the op's kernel\n")
    ne.prebuild(_foreign_job(tmp_path))
    assert sorted(built) == [("binding.cu", ()), ("binding.cu", ("-gline-tables-only",))]
    built.clear()
    ne.prebuild(_foreign_job(tmp_path, mode="bench"))
    assert built == []


def test_on_the_ops_own_arch_nothing_changes(ne, tmp_path, monkeypatch):
    built = _fake_node(ne, tmp_path, monkeypatch)
    (tmp_path / "kernel.cu").write_text("// the op's kernel\n")
    job = _foreign_job(tmp_path, arch="gfx950", machine="")
    assert ne.foreign(job) == "" and ne.foreign(_foreign_job(tmp_path)) == "gfx950"
    ne.prebuild(job)
    assert ("kernel.cu", ()) in built and ("kernel.cu", ("-gline-tables-only",)) in built


def test_trace_only_traces_the_named_kernels_and_refuses_a_regex_that_names_none(ne, tmp_path, monkeypatch):
    """A traced dispatch slows the start of the dispatch after it (MI355X, 2026-11-30): `--trace-only k2_i512_n1`
    traces k2 alone, so the dispatch before it runs untraced."""
    import types
    from pathlib import Path
    from kforge.node import hipext
    ran = []

    def fake_build(job, src_dir, source="kernel.cu", extra=()):
        bdir = tmp_path / f"{source}-{'traced' if extra else 'timed'}"
        bdir.mkdir(exist_ok=True)
        (bdir / "k-hip-amdgcn-amd-amdhsa-gfx950.s").write_text("\tglobal_load_dwordx4 v[0:3], v4, off\n")
        return hipext.Built(True, "c" * 24, so=str(bdir / "kf.so"), globals=["k1h_i512_t1", "k2_i512_n1"])

    def fake_run(cmd, job, log, timeout):
        ran.append(cmd)
        return "no output"

    monkeypatch.setattr(ne, "build", fake_build)
    monkeypatch.setattr(ne, "_run_group", fake_run)
    monkeypatch.setattr(ne.inline, "chains", lambda *a: {})
    job = types.SimpleNamespace(cfg={"att_decoder": "/opt/att", "optests": "/o"}, arch="gfx950", dir=tmp_path,
                                cand=tmp_path, work=tmp_path, mode="roofline",
                                extra={"cases": ["T1"], "trace_only": "k2_i512_n1"})
    c = ne.roofline(job, [("cand", fake_build(job, tmp_path), 19)], None)["cand"]
    cmd = ran[0]
    assert cmd[cmd.index("--kernel-include-regex") + 1] == "k2_i512_n1" and c["trace_only"] == "k2_i512_n1"
    assert c["untraced"] == ["k2_i512_n1"]                  # k1h is left out on purpose, not "untraced"
    job.extra["trace_only"] = "kx9"
    assert "matches none" in ne.roofline(job, [("cand", fake_build(job, tmp_path), 19)], None)["cand"]["error"]
