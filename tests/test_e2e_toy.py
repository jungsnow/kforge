"""The whole pipeline on the CPU toy op: loop -> local transport -> detached node job -> toy evaluator -> decision
-> promotion. Only the agent is fake."""
import shutil
import sys
import textwrap

import pytest

from conftest import REPO
from kforge import cli
from kforge.agent import AgentResult
from kforge.loop import Loop

FAST = textwrap.dedent("""\
    import math


    def softmax_rows(x):
        out = []
        for row in x:
            m = max(row)
            e = [math.exp(v - m) for v in row]
            s = sum(e)
            out.append([v / s for v in e])
        return out
""")


@pytest.mark.slow
def test_toy_run_promotes_a_faster_kernel(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    for d in ("kforge", "prompts"):
        shutil.copytree(REPO / d, repo / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "ops" / "toy_softmax", repo / "ops" / "toy_softmax")
    (repo / "museum").mkdir()
    (repo / "hosts.toml").write_text(f'[hosts.local]\ntransport = "local"\nworkdir = "{tmp_path / "node"}"\n'
                                     f'python = "{sys.executable}"\ngate = false\n')
    monkeypatch.setattr(cli, "REPO", repo)
    cli.main(["init-run", "t1", "--op", "toy_softmax", "--host", "local"])

    def agent(adir, cfg, ro_dirs):
        assert "Row softmax in pure Python" in (adir / "TASK.md").read_text()
        (adir / "kernel.py").write_text(FAST)
        return AgentResult(True, answer={"idea": "one exp pass, max() not sorted()", "expected_gain_pct": 50,
                                         "arithmetic": "exp count halves"})

    loop = Loop(repo, repo / "runs" / "t1", agent_fn=agent, reachable=lambda: True)
    loop.run(1, poll_s=0.01)
    row = loop.ledger.rows()[0]
    assert row["verdict"] in ("win", "near_miss"), row      # near_miss only if this machine's timing disagrees
    if row["verdict"] == "win":
        st = loop.ledger.state()
        assert "max(row)" in (loop.dir / st["incumbent"]["dir"] / "kernel.py").read_text()
    assert (loop.dir / "attempts" / "0001" / "eval").is_dir()
    cli.main(["status", "t1"])
    assert "rows64x256" in capsys.readouterr().out
