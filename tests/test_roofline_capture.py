import io
import shutil
import json
import tarfile

import pytest

from conftest import REPO
from kforge import cli, dev, evaluate, profile
from kforge.config import Host, load_op
from kforge.node import gpu, inline, job
from kforge.node.job import evaluator_sha
from kforge.roofline import run
from roofline_util import write_launch

MARKED = """\
__global__ void k1() {
  // @stage weights cold
  w = ntload(p);
  // @end
}
"""


def test_inline_parse_orders_frames_outermost_first():
    out = json.dumps([{"Address": "0x5d40", "Symbol": [
        {"FunctionName": "ntload", "FileName": "/w/kernel.cu", "Line": 74, "Column": 1},
        {"FunctionName": "k2_body", "FileName": "/w/kernel.cu", "Line": 301, "Column": 9}]},
        {"Address": "0x5d44", "Symbol": [{"FunctionName": "??", "FileName": "??", "Line": 0, "Column": 0}]}])
    assert inline.parse(out, [0x5d40, 0x5d44]) == {0x5d40: [("/w/kernel.cu", 301), ("/w/kernel.cu", 74)]}


def test_inline_parse_reads_one_json_object_per_line():
    """What llvm-symbolizer prints when the addresses come on standard input."""
    out = "\n".join(json.dumps({"Address": a, "ModuleName": "k.out", "Symbol": s}) for a, s in (
        ("0x10", [{"FunctionName": "k", "FileName": "/w/kernel.cu", "Line": 5}]),
        ("0x14", [{"FunctionName": "", "FileName": "", "Line": 0}])))
    assert inline.parse(out, [0x10, 0x14]) == {0x10: [("/w/kernel.cu", 5)]}


def test_chains_without_a_symbolizer_is_empty(tmp_path):
    assert inline.chains(tmp_path / "k.out", [16], str(tmp_path / "no-such-llvm-symbolizer")) == {}


ASM = """\
\t.text
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl\t_Z2k1v ; -- Begin function
_Z2k1v:
{debug}\ts_load_dwordx2 s[0:1], s[4:5], 0x0 ; comment
.LBB0_1:
\ts_cbranch_scc1 .LBB0_1
\tv_add_u32 v1, kf_0123456789abcdef@rel32@lo, v2
\ts_endpgm
.Lfunc_end0:
{sections}\t.amdgpu_metadata
amdhsa.version: [1, 2]
\t.end_amdgpu_metadata
"""
DEBUG = "\t.file\t0 \"/w\" \"kernel.cu\" md5 0x12\n\t.loc\t0 12 3 prologue_end\n.Ltmp0:\n"
SECTIONS = "\t.section\t.debug_line,\"\",@progbits\n.Lline_table_start0:\n\t.byte\t1\n\t.text\n"


def _asm(tmp_path, name, **kw):
    d = tmp_path / name
    d.mkdir()
    text = ASM.format(debug=kw.get("debug", ""), sections=kw.get("sections", ""))
    if kw.get("module"):
        text = text.replace("kf_0123456789abcdef", kw["module"])
    if kw.get("insn"):
        text = text.replace("s_endpgm", kw["insn"])
    (d / "kernel-hip-amdgcn-amd-amdhsa-gfx950.s").write_text(text)
    (d / "kernel-hip-x86_64-unknown-linux-gnu.s").write_text("host " + name)
    return d


def test_instruction_stream_hash_ignores_debug_info_and_build_names(tmp_path):
    plain = inline.insn_sha(_asm(tmp_path, "a"), "gfx950")
    assert plain and plain == inline.insn_sha(_asm(tmp_path, "b", debug=DEBUG, sections=SECTIONS,
                                                    module="kf_fedcba9876543210"), "gfx950")
    assert plain != inline.insn_sha(_asm(tmp_path, "c", insn="s_nop 0\n\ts_endpgm"), "gfx950")
    assert inline.insn_sha(tmp_path / "missing", "gfx950") == ""


class FakeTransport:
    def __init__(self, result, files):
        self.result, self.files, self.fetched = result, files, []

    def check(self, cmd, timeout=600, data=None):
        if ".complete" in cmd and cmd.startswith("test -f"):
            return "yes\n"
        if "result.json && echo done" in cmd:
            return "done\n"
        return "4242\n" if "nohup" in cmd else ""

    def run(self, cmd, timeout=600, data=None):
        return 0, "", ""

    def push(self, files, remote_dir):
        pass

    def fetch(self, path):
        self.fetched.append(path)
        name = path.rsplit("/", 1)[-1]
        return json.dumps(self.result).encode() if name == "result.json" else self.files[name]


def _submit(repo, tmp_path, artifacts, files):
    op = load_op(repo, "demo")
    cand = op.start
    t = FakeTransport({"status": "ok", "evaluator_sha": evaluator_sha(repo, "demo"), "artifacts": artifacts}, files)
    host = Host("h", "local", str(tmp_path / "node"))
    out = tmp_path / "out"
    return evaluate.submit(repo, op, host, "j1", "roofline", cand, cand, out, ["T1"], 1, poll_s=0, transport=t), out, t


def test_submit_fetches_listed_artifacts(repo, tmp_path):
    res, out, t = _submit(repo, tmp_path, ["roofline_cand.tar"], {"roofline_cand.tar": b"TAR"})
    assert res["status"] == "ok" and (out / "roofline_cand.tar").read_bytes() == b"TAR"
    assert t.fetched[-1].endswith("/jobs/j1/roofline_cand.tar")


@pytest.mark.parametrize("name", ["../x", ".hidden", "a/b", ""])
def test_an_artifact_name_with_a_path_is_refused(repo, tmp_path, name):
    res, out, t = _submit(repo, tmp_path, [name], {})
    assert res["status"] == "error" and "artifact" in res["reason"] and len(t.fetched) == 1


def test_the_roofline_mode_is_wired():
    assert "roofline" in job.GPU_MODES and evaluate.DEADLINE_S["roofline"] == 1800
    assert job.LOCK_WAIT_S["roofline"] == 900
    assert dev.MODES["roofline"] == "roofline" and "roofline" in profile.MODES


def test_node_job_copies_the_profile_artifacts(tmp_path, monkeypatch):
    import shutil
    root = tmp_path / "pkg"
    shutil.copytree(REPO / "kforge" / "node", root / "kforge" / "node")
    (root / "ops" / "t").mkdir(parents=True)
    (root / "ops" / "t" / "node_eval.py").write_text(
        "def evaluate(job):\n    return {'profile': {'cand': {'case': 'T1'}, 'artifacts': ['roofline_cand.tar']}}\n")
    d = tmp_path / "jobs" / "j"
    (d / "cand").mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"id": "j", "mode": "roofline", "op": "t", "gpu": 3, "gate": False}))
    monkeypatch.setattr(gpu, "lock", lambda i, **kw: __import__("contextlib").nullcontext())
    res = job.run(d, root)
    assert res["status"] == "ok" and res["artifacts"] == ["roofline_cand.tar"]


def packed_job(tmp_path, launches, untraced, cand_marks=True, unstitched=()):
    """A job directory as `submit` leaves it: the fetched tar of manifest, inline chains and launch directories."""
    stage = tmp_path / "stage"
    code = [("global_load_dwordx4 v[2:5], v[6:7], off", 3, "/node/w/kernel.cu", 0x100),
            ("s_waitcnt vmcnt(0)", 3, "/node/w/kernel.cu", 0x108), ("s_endpgm", 5, "/node/w/kernel.cu", 0x10c)]
    entries = []
    for n, k in enumerate(launches):
        name = f"ui_output_agent_1_dispatch_{n + 7}"
        write_launch(stage / name, [{"simd": s, "begin": 0, "end": 1100, "waits": {1: [0]},
                                     "events": [(0, 4, 0, 4, 0), (4, 9, 900, 1000, 1), (1004, 11, 0, 4, 2)],
                                     "stitched": k not in unstitched} for s in range(2)], code)
        entries.append({"kernel": k, "dispatch": n + 7, "dir": name, "waves": 2, "grid": 128})
    manifest = {"case": "T1", "regime": "replay", "isa_same": True, "debug_flag": "-gline-tables-only",
                "launches": entries, "untraced": untraced, "error": None, "build": "0123456789abcdef0000",
                "arch": "gfx950", "resources": {"_Z10k1_i512_t1v": {"vgpr": 96, "lds": 0, "waves_per_simd": 5}}}
    (stage / "manifest.json").write_text(json.dumps(manifest))
    (stage / "inline.json").write_text(json.dumps({str(0x100): [["/node/w/kernel.cu", 3]]}))
    out = tmp_path / "out"
    out.mkdir()
    with tarfile.open(out / "roofline_cand.tar", "w:gz") as tar:
        for p in sorted(stage.iterdir()):
            tar.add(p, arcname=p.name)
    cand = tmp_path / "cand"
    cand.mkdir()
    (cand / "kernel.cu").write_text(MARKED if cand_marks else "// none\n")
    return out, cand


def test_build_pages_writes_one_page_per_traced_launch(tmp_path):
    out, cand = packed_job(tmp_path, launches=["k1_i512_t1", "k2_i512_n1"], untraced=["kx0_s9"])
    repo = tmp_path / "repo"
    res = {"status": "ok", "profile": {"artifacts": ["roofline_cand.tar"]}}
    pages = run.build_pages(repo, "glm53moe", cand, out, res)
    assert sorted(p.name for p in pages) == ["index.html", "k1_i512_t1.html", "k2_i512_n1.html"]
    assert "kx0_s9" in (out / "index.html").read_text() and (out / "report.json").exists()
    reps = json.loads((out / "report.json").read_text())
    stages = {s["name"] for s in reps["k1_i512_t1"]["roles"][0]["stages"]}
    assert "weights" in stages and reps["k1_i512_t1"]["occupancy"]["vgpr"] == 96
    copy = repo / "dev" / "glm53moe" / "roofline" / "0123456789abcdef-T1-replay"
    assert (copy / "index.html").exists() and (copy / "k2_i512_n1.html").exists() and pages[0].parent == copy


def test_build_pages_refuses_a_member_that_leaves_the_directory(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with tarfile.open(out / "roofline_cand.tar", "w") as tar:
        info = tarfile.TarInfo("../evil.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="leaves"):
        run.build_pages(tmp_path, "glm53moe", tmp_path, out, {"status": "ok", "profile": {"artifacts":
                                                                                           ["roofline_cand.tar"]}})
    assert not (tmp_path / "evil.txt").exists()


def test_build_pages_without_artifacts_writes_nothing(tmp_path):
    assert run.build_pages(tmp_path, "glm53moe", tmp_path, tmp_path, {"status": "error", "reason": "x"}) == []


def test_cli_has_the_mode_and_the_regime_flag():
    a = cli.parser().parse_args(["dev", "roofline", "c", "c", "--op", "glm53moe", "--host", "h", "--cases", "T1",
                                 "--regime", "first"])
    assert a.mode == "roofline" and a.regime == "first"
    assert cli._profile_extra(a) == {"cases": ["T1"], "regime": "first"}
    a = cli.parser().parse_args(["dev", "trace", "c", "c", "--op", "o", "--host", "h"])
    assert cli._profile_extra(a) == {}
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["dev", "roofline", "c", "c", "--op", "o", "--host", "h", "--regime", "fast"])


def test_profile_summary_of_a_roofline_job():
    res = {"status": "ok", "profile": {"cand": {"case": "T1", "regime": "replay", "isa_same": True,
                                                "debug_flag": "-gline-tables-only", "error": None, "untraced": ["kx0"],
                                                "launches": [{"kernel": "k1_i512_t1", "dispatch": 7, "waves": 12}]},
                                       "artifacts": ["roofline_cand.tar"]}}
    text = profile.render("roofline", res)
    assert "k1_i512_t1" in text and "12 waves" in text and "kx0" in text and "not traced" in text
    assert "error" in profile.render("roofline", {"status": "ok", "profile": {"cand": {"error": "boom"}}})


def test_inline_chains_are_checked_against_the_trace_own_lines():
    """A relocatable .o has its code at 0, the trace's addresses are those of the linked code object: chains from the
    wrong object still resolve, but their innermost frame does not match the line the decoder gave the address."""
    rows = [["s_nop 0", 0, 0, "/n/kernel.cu:74", 0, 0x3b00], ["s_nop 0", 0, 1, "/n/kernel.cu:301", 0, 0x3b04],
            ["s_nop 0", 0, 2, "", 0, 0x3b08], ["; k", 0, 3, "k(Args)", 0, 0x3b00]]
    src = inline.sources(rows)
    assert src == {0x3b00: ("kernel.cu", 74), 0x3b04: ("kernel.cu", 301)}
    good = {0x3b00: [("/w/kernel.cu", 300), ("/w/kernel.cu", 74)], 0x3b04: [("/w/kernel.cu", 301)]}
    bad = {0x3b00: [("/w/kernel.cu", 12)], 0x3b04: [("/w/kernel.cu", 301)]}
    assert inline.match_rate(good, src) == 1.0 and inline.match_rate(bad, src) == 0.5
    assert inline.match_rate(good, {}) is None and inline.match_rate({}, src) == 0.0


def test_the_trace_own_line_of_inlined_code_is_the_first_of_its_chain():
    rows = [["v_sub_u32_e32 v6, v6, v8", 0, 61, "/n/c/kernel.cu:98 -> /n/c/kernel.cu:129 -> /n/c/kernel.cu:977", 19,
             46136]]
    assert inline.sources(rows) == {46136: ("kernel.cu", 98)}
    chains = {46136: [("/w/kernel.cu", 977), ("/w/kernel.cu", 129), ("/w/kernel.cu", 98)]}
    assert inline.match_rate(chains, inline.sources(rows)) == 1.0


def test_a_floor_capture_uses_no_candidate_marks_and_its_own_directory(tmp_path):
    out, cand = packed_job(tmp_path, launches=["kf_floor_read"], untraced=[])
    man = json.loads(tarfile.open(out / "roofline_cand.tar").extractfile("manifest.json").read())
    man["target"] = "floor@512"
    stage = tmp_path / "restage"
    with tarfile.open(out / "roofline_cand.tar") as tar:
        tar.extractall(stage, filter="data")
    (stage / "manifest.json").write_text(json.dumps(man))
    with tarfile.open(out / "roofline_cand.tar", "w:gz") as tar:
        for p in sorted(stage.iterdir()):
            tar.add(p, arcname=p.name)
    repo = tmp_path / "repo"
    pages = run.build_pages(repo, "glm53moe", cand, out, {"status": "ok", "profile": {"artifacts": [
        "roofline_cand.tar"]}})
    rep = json.loads((out / "report.json").read_text())["kf_floor_read"]
    assert not {s["name"] for s in rep["roles"][0]["stages"]} & {"weights"}    # the candidate's marks do not apply
    assert pages[0].parent.name == "0123456789abcdef-T1-replay-floor@512"


def _dev_env(monkeypatch, tmp_path, submit):
    import types
    op = types.SimpleNamespace(name="glm53moe", target_cases=("T1",))
    monkeypatch.setattr(dev, "load_op", lambda repo, name: op)
    monkeypatch.setattr(dev, "load_hosts", lambda repo: {"h": Host("h", "local", str(tmp_path / "node"))})
    monkeypatch.setattr(dev.evaluate, "submit", submit)


def test_dev_roofline_checks_the_marks_before_any_gpu_job(tmp_path, monkeypatch):
    from kforge.roofline.marks import MarkError
    cand = tmp_path / "cand"
    cand.mkdir()
    (cand / "kernel.cu").write_text("// @stage weights\nx;\n")          # never closed
    _dev_env(monkeypatch, tmp_path, lambda *a, **k: pytest.fail("a GPU job was sent for a kernel with broken marks"))
    with pytest.raises(MarkError, match="kernel.cu:1"):
        dev.run(tmp_path, "glm53moe", "h", "roofline", cand, cand)


def test_dev_roofline_keeps_the_capture_when_the_pages_fail(tmp_path, monkeypatch):
    out, cand = packed_job(tmp_path, launches=["k1_i512_t1"], untraced=[])

    def submit(repo, op, host, tag, mode, cand_dir, base, out_dir, cases, repeats, **kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / "roofline_cand.tar", out_dir / "roofline_cand.tar")
        return {"status": "ok", "profile": {"cand": {"case": "T1"}, "artifacts": ["roofline_cand.tar"]}}

    def boom(*a, **k):
        raise KeyError("a field the decoder did not write")

    _dev_env(monkeypatch, tmp_path, submit)
    monkeypatch.setattr(run, "build_pages", boom)
    lines = []
    dev.run(tmp_path, "glm53moe", "h", "roofline", cand, cand, log=lines.append)
    text = "\n".join(lines)
    assert "page build failed" in text and "kforge.roofline.run" in text
    assert (tmp_path / "dev" / "glm53moe" / "ledger.jsonl").exists()


def test_pages_can_be_rebuilt_from_a_job_directory(tmp_path):
    out, cand = packed_job(tmp_path, launches=["k1_i512_t1"], untraced=[])
    (out / "result.json").write_text(json.dumps({"status": "ok", "profile": {"artifacts": ["roofline_cand.tar"]}}))
    pages = run.main(["glm53moe", str(cand), str(out), "--repo", str(tmp_path / "repo")])
    assert sorted(p.name for p in pages) == ["index.html", "k1_i512_t1.html"]


def test_a_launch_whose_waves_were_all_left_out_is_named_with_its_waves(tmp_path):
    out, cand = packed_job(tmp_path, launches=["k1_i512_t1", "k2_i512_n1"], untraced=["kx0_s9"],
                           unstitched=("k2_i512_n1",))
    pages = run.build_pages(tmp_path / "repo", "glm53moe", cand, out, {"status": "ok", "profile": {"artifacts": [
        "roofline_cand.tar"]}})
    index = (out / "index.html").read_text()
    assert sorted(p.name for p in pages) == ["index.html", "k1_i512_t1.html"]
    assert "k2_i512_n1" in index and "SE0 SIMD1 slot0 wave0: not fully stitched" in index
    assert index.index("kx0_s9") > index.index("Launches not traced")
    assert "k2_i512_n1" not in index[index.index("Launches not traced"):]


def test_dev_roofline_runs_one_job_per_case(tmp_path, monkeypatch):
    out, cand = packed_job(tmp_path, launches=["k1_i512_t1"], untraced=[])
    calls = []

    def submit(repo, op, host, tag, mode, cand_dir, base, out_dir, cases, repeats, **kw):
        calls.append(kw["extra"])
        return {"status": "error", "reason": "fake"}

    _dev_env(monkeypatch, tmp_path, submit)
    lines = []
    res = dev.run(tmp_path, "glm53moe", "h", "roofline", cand, cand, log=lines.append,
                  extra={"cases": ["T1", "T16", "T64"], "regime": "first"})
    assert [c["cases"] for c in calls] == [["T1"], ["T16"], ["T64"]] and len(res) == 3
    assert all(c["regime"] == "first" for c in calls)


@pytest.mark.parametrize("chains, says", [({str(0x100): [["/node/w/kernel.cu", 3]]}, "stages by inline chain"),
                                          ({}, "stages by innermost line")])
def test_the_page_says_how_stages_were_found(tmp_path, chains, says):
    out, cand = packed_job(tmp_path, launches=["k1_i512_t1"], untraced=[])
    stage = tmp_path / "restage"
    with tarfile.open(out / "roofline_cand.tar") as tar:
        tar.extractall(stage, filter="data")
    (stage / "inline.json").write_text(json.dumps(chains))
    with tarfile.open(out / "roofline_cand.tar", "w:gz") as tar:
        for p in sorted(stage.iterdir()):
            tar.add(p, arcname=p.name)
    run.build_pages(tmp_path / "repo", "glm53moe", cand, out, {"status": "ok", "profile": {"artifacts": [
        "roofline_cand.tar"]}})
    assert says in (out / "k1_i512_t1.html").read_text().lower()


def test_a_host_arch_replaces_the_op_arch_in_the_job(repo):
    op = load_op(repo, "demo")                                               # the demo op is gfx942
    spec = evaluate.job_spec(op, Host("g", "local", "/w", arch="gfx950", machine="mi355x"), "j", "roofline", [], 1)
    assert (spec["arch"], spec["op_arch"], spec["machine"]) == ("gfx950", "gfx942", "mi355x")
    spec = evaluate.job_spec(op, Host("g", "local", "/w"), "j", "roofline", [], 1)
    assert (spec["arch"], spec["op_arch"], spec["machine"]) == ("gfx942", "gfx942", "")


def test_the_node_job_reads_the_op_arch_and_the_machine(tmp_path, monkeypatch):
    root = tmp_path / "pkg"
    shutil.copytree(REPO / "kforge" / "node", root / "kforge" / "node")
    (root / "ops" / "t").mkdir(parents=True)
    (root / "ops" / "t" / "node_eval.py").write_text(
        "def evaluate(job):\n    return {'seen': [job.arch, job.op_arch, job.machine]}\n")
    d = tmp_path / "jobs" / "j"
    (d / "cand").mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"id": "j", "mode": "compile", "op": "t", "arch": "gfx942",
                                            "op_arch": "gfx950", "machine": "mi325x"}))
    assert job.run(d, root)["seen"] == ["gfx942", "gfx950", "mi325x"]


def _machines(root, **files):
    d = root / "knowledge" / "machines"
    d.mkdir(parents=True, exist_ok=True)
    src = (REPO / "knowledge/machines/gfx950.toml").read_text()
    for name, (arch, units) in files.items():
        (d / f"{name}.toml").write_text(src.replace('arch = "gfx950"', f'arch = "{arch}"')
                                        .replace("value = 256\n", f"value = {units}\n"))
    return root


def test_the_cost_file_is_the_machine_first_then_the_arch(tmp_path):
    repo = _machines(tmp_path, mi325x=("gfx942", 304), gfx942=("gfx942", 304))
    assert run._model_path(repo, "gfx942", "mi325x").name == "mi325x.toml"
    assert run._model_path(repo, "gfx942", "mi300x").name == "gfx942.toml"
    assert run._model_path(repo, "gfx942", "").name == "gfx942.toml"


def _restage(tmp_path, out, **changes):
    stage = tmp_path / "restage"
    with tarfile.open(out / "roofline_cand.tar") as tar:
        tar.extractall(stage, filter="data")
    man = json.loads((stage / "manifest.json").read_text())
    man.update(changes)
    (stage / "manifest.json").write_text(json.dumps(man))
    with tarfile.open(out / "roofline_cand.tar", "w:gz") as tar:
        for p in sorted(stage.iterdir()):
            tar.add(p, arcname=p.name)


def test_a_cost_file_for_another_arch_is_refused(tmp_path):
    out, cand = packed_job(tmp_path, launches=["kf_floor_read"], untraced=[])
    _restage(tmp_path, out, machine="mi325x")                         # the capture says gfx950
    repo = _machines(tmp_path / "repo", mi325x=("gfx942", 304))
    with pytest.raises(ValueError, match="gfx942.*gfx950|gfx950.*gfx942"):
        run.build_pages(repo, "glm53moe", cand, out, {"status": "ok", "profile": {"artifacts": ["roofline_cand.tar"]}})


@pytest.mark.parametrize("machine, units", [("", 256), ("mi325x", 304)])
def test_the_unit_count_comes_from_the_cost_file(tmp_path, machine, units):
    from kforge.roofline.model import load_model
    from kforge.roofline.predict import unit_share
    out, cand = packed_job(tmp_path, launches=["kf_floor_read"], untraced=[])
    _restage(tmp_path, out, machine=machine, arch="gfx942" if machine else "gfx950",
             launches=[{"kernel": "kf_floor_read", "dispatch": 7, "dir": "ui_output_agent_1_dispatch_7", "waves": 2,
                        "grid": 1000}])
    repo = _machines(tmp_path / "repo", mi325x=("gfx942", 304))
    run.build_pages(repo, "glm53moe", cand, out, {"status": "ok", "profile": {"artifacts": ["roofline_cand.tar"]}})
    rep = json.loads((out / "report.json").read_text())["kf_floor_read"]
    m = load_model(run._model_path(repo, rep_arch := ("gfx942" if machine else "gfx950"), machine))
    assert m.arch == rep_arch and rep["share"] == pytest.approx(unit_share(m, 2000.0, units))
