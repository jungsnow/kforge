import shutil
import sys

import pytest

from conftest import REPO
from kforge import cli, selftest, side
from kforge.agent import AgentResult
from kforge.config import Host, load_op


def toy_repo(tmp_path):
    repo = tmp_path / "repo"
    for d in ("kforge", "prompts"):
        shutil.copytree(REPO / d, repo / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "ops" / "toy_softmax", repo / "ops" / "toy_softmax")
    (repo / "museum").mkdir()
    (repo / "hosts.toml").write_text(f'[hosts.local]\ntransport = "local"\nworkdir = "{tmp_path / "node"}"\n'
                                     f'python = "{sys.executable}"\ngate = false\n')
    return repo


def test_mutants_apply_exactly_once():
    for name in ("mv5243", "toy_softmax"):
        op = load_op(REPO, name)
        for m in selftest.mutants(op):
            if m["find"]:
                assert (op.start / op.editable[0]).read_text().count(m["find"]) == 1, (name, m["name"])


@pytest.mark.slow
def test_toy_selftest_judges_every_mutant(tmp_path):
    repo = toy_repo(tmp_path)
    op = load_op(repo, "toy_softmax")
    host = Host("local", "local", str(tmp_path / "node"), python=sys.executable, gate=False)
    rows, md = selftest.run(repo, op, host)
    assert {r["mutant"]: r["verdict"] for r in rows} == {"identical": "neutral", "unnormalized": "check_fail",
                                                         "forbidden_import": "build_fail", "slow": "regress"}
    assert "All mutants judged as expected." in md.read_text()


def test_advise_copies_the_proposal(kb, monkeypatch, capsys):
    from test_loop import FakeAgent, fake_submit
    from kforge.config import Beam, RunCfg
    from kforge.loop import Loop, init_run
    run = kb / "runs" / "r1"
    init_run(kb, run, RunCfg(name="r1", op="demo", host="local", tidy=False, beams=[Beam("exploit", "exploit")]))
    loop = Loop(kb, run, submit=fake_submit, agent_fn=FakeAgent("// cost: 90\n"), reachable=lambda: True)
    loop.calibrate()
    loop.run(1, poll_s=0.01)
    (kb / "prompts" / "advise.md").write_text("ADVISE")

    def fake_run(cmd, cwd, timeout_s, transcript):
        assert "--allowedTools" not in cmd and cmd[cmd.index("--tools") + 1] == "Read,Write,Glob,Grep"
        assert (cwd / "inputs" / "report.md").exists() and (cwd / "inputs" / "kernel.cu").exists()
        (cwd / "OUTPUT.md").write_text('[[beams]]\nname = "kv-once"\n')
        return AgentResult(True, answer={"summary": "one beam"})

    monkeypatch.setattr(side.agent, "run", fake_run)
    monkeypatch.setattr(cli, "REPO", kb)
    cli.main(["advise", "r1"])
    assert 'name = "kv-once"' in capsys.readouterr().out
    assert len(list((run / "proposals").glob("advise-*.md"))) == 1
