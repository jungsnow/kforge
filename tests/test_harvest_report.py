import importlib.util
import subprocess
from pathlib import Path

import pytest

from conftest import REPO
from kforge import harvest, publish, report
from kforge.config import Beam, RunCfg, load_op
from kforge.loop import Loop, init_run
from kforge.node.fetch import fetch
from test_loop import FakeAgent, fake_submit


def row(cand, case, us, status="ok", run=0):
    return {"candidate": cand, "case": case, "us": us, "status": status, "run": run, "notes": "boom"}


def test_leaderboard_and_render():
    rows = [row("prod", "P8K_s20", 400.0), row("prod", "P8K_s20", 410.0, run=1), row("prod", "P8K_s0", 300.0),
            row("A", "P8K_s20", 200.0), row("A", "P8K_s20", 205.0, run=1), row("A", "P8K_s0", 310.0),
            row("B", "P8K_s20", None, "error"), row("B", "P8K_s0", None, "unavailable")]
    lb = harvest.leaderboard(rows, "prod", ["P8K_s2*"])
    assert lb["target"] == ["P8K_s20"]
    assert lb["speedup"]["A"] == pytest.approx(405.0 / 202.5)
    assert "B" not in lb["speedup"] and lb["status"]["B"] == {"error": 1, "unavailable": 1}
    assert lb["best"] == {"P8K_s0": "prod", "P8K_s20": "A"}
    md = harvest.render(lb, [{"name": "A", "note": "ours"}], "t")
    assert "| A | 2.00x | ok 3 | ours |" in md and "| B | - | error 1, unavailable 1 | boom |" in md


def test_vendors_toml_loads():
    from kforge.config import load_op
    vendors = harvest.load_vendors(load_op(REPO, "mv5243"))
    kinds = {v["kind"] for v in vendors}
    assert kinds == {"builtin", "checkpoint", "source"}
    assert all(len(r) == 40 for v in vendors if v["kind"] == "source" for r in v["refs"])


def git(*a, cwd):
    subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)


def test_fetch_pins_a_commit_sparsely(tmp_path):
    src = tmp_path / "vendor"
    (src / "kernels").mkdir(parents=True)
    git("init", "-q", "-b", "main", cwd=src)
    for k in ("uploadpack.allowFilter", "uploadpack.allowAnySHA1InWant"):
        git("config", k, "true", cwd=src)
    (src / "kernels" / "k.py").write_text("v1\n")
    (src / "other.txt").write_text("x\n")
    git("add", "-A", cwd=src)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "1", cwd=src)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True).stdout.strip()
    (src / "kernels" / "k.py").write_text("v2\n")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "2", cwd=src)
    d = fetch(f"file://{src}", sha, ["kernels/k.py"], tmp_path / "cache")
    assert d.name == f"vendor@{sha[:12]}"
    assert (d / "kernels" / "k.py").read_text() == "v1\n" and not (d / "other.txt").exists()
    assert fetch(f"file://{src}", sha, ["kernels/k.py"], tmp_path / "cache") == d


def test_known_candidates_drops_unregistered_names():
    spec = importlib.util.spec_from_file_location("nh", REPO / "ops" / "mv5243" / "node_harness.py")
    nh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nh)
    argv = ["--mode", "time", "--candidates", "a,zz,b*", "--no-check"]
    assert nh.known_candidates(argv, {"a", "b1"}) == ["--mode", "time", "--candidates", "a,b*", "--no-check"]


def test_report_and_publish(kb):
    run = kb / "runs" / "r1"
    init_run(kb, run, RunCfg(name="r1", op="demo", host="local", tidy=False, beams=[Beam("exploit", "exploit")]))
    agent = FakeAgent("// cost: 90\n__global__ void k() {}\n", "// cost: 95\n__global__ void k() {}\n")
    real = agent.__call__

    def predicting(adir, cfg, ro):
        res = real(adir, cfg, ro)
        res.answer["expected_gain_pct"] = 8.0
        return res

    loop = Loop(kb, run, submit=fake_submit, agent_fn=predicting, reachable=lambda: True)
    loop.calibrate()
    loop.run(2, poll_s=0.01)
    md = report.write(run).read_text()
    assert "## Promotions" in md and "| 0001 | exploit | win | +11.1% | 01-idea-1 |" in md
    assert "got the direction right 50%" in md

    dest = publish.publish(kb, run, "01-idea-1")
    assert dest.name == "01-idea-1"
    assert "cost: 90" in (dest / "kernel.cu").read_text()
    assert "-// cost: 100" in (dest / "diff.patch").read_text()
    readme = (dest / "README.md").read_text()
    assert "run `r1` checkpoint `01-idea-1`" in readme and "## 0001: idea 1" in readme
    assert 'kforge repro "ops/demo/checkpoints/01-idea-1"' in (dest / "repro.sh").read_text()
    assert "run_optest.py" not in readme                  # the demo op has no standalone runner


def test_publish_takes_a_name(kb):
    """A run checkpoint is named after its idea's first words; a try's idea can start with boilerplate."""
    run = kb / "runs" / "r1"
    init_run(kb, run, RunCfg(name="r1", op="demo", host="local", beams=[Beam("exploit", "exploit")]))
    ck = run / "checkpoints" / "02-operator-re-submission-of"
    ck.mkdir(parents=True)
    (ck / "kernel.cu").write_text("// cost: 90\n__global__ void k() {}\n")
    dest = publish.publish(kb, run, ck.name, name="Row table, early exit")
    assert dest.name == "01-row-table-early-exit"
    assert (dest / "README.md").read_text().startswith("# 01-row-table-early-exit\n")


def test_standalone_line_follows_the_op():
    assert publish.phase_of(["sparse-mla", "decode"]) == "decode"
    assert publish.phase_of(["sparse-mla", "prefill"]) == "prefill"
    for name, phase in (("mv5243", "prefill"), ("mv5244", "decode")):
        op = load_op(REPO, name)
        line = publish.standalone(op, Path(f"ops/{name}/checkpoints/02-x"))
        assert f"python ops/{name}/run_optest.py --ckpt ops/{name}/checkpoints/02-x" in line
        assert f"--phase {phase} " in line


def test_leaderboard_ignores_the_warm_up_slot():
    rows = [row("prod", "P8K_s20", 400.0), row("kf_warm", "P8K_s20", 100.0), row("A", "P8K_s20", 200.0)]
    assert "kf_warm" not in harvest.leaderboard(rows, "prod", ["P8K_s2*"])["status"]
