import json
import shutil
import sys

import pytest

from conftest import REPO
from kforge import evaluate
from kforge.config import Host, load_op
from kforge.transport import Transport, TransportError, make_transport


def test_kubectl_and_ssh_argv():
    t = make_transport(Host("h", "kubectl", "/w", target="pod-1"))
    assert t.argv("ls") == ["kubectl", "exec", "pod-1", "--", "bash", "-c", "ls"]
    t = make_transport(Host("h", "kubectl", "/w", target="pod-1", context="tunnel", namespace="ns"))
    assert t.argv("ls", stdin=True)[:7] == ["kubectl", "--context", "tunnel", "-n", "ns", "exec", "-i"]
    s = make_transport(Host("h", "ssh", "/w", target="mi300-9"))
    assert s.argv("echo 'a b'") == ["ssh", "-o", "BatchMode=yes", "mi300-9", "bash", "-c", "'echo '\"'\"'a b'\"'\"''"]


def test_ssh_into_a_container_runs_every_command_through_docker_exec():
    """A bare-metal docker host: the node side lives in a long-lived container, reached as ssh + docker exec."""
    t = make_transport(Host("h", "ssh", "/w", target="mi355-a", container="user08-moe-kforge"))
    assert t.argv("ls -l") == ["ssh", "-o", "BatchMode=yes", "mi355-a", "docker", "exec", "user08-moe-kforge",
                               "bash", "-c", "'ls -l'"]
    assert t.argv("tar -xf -", stdin=True) == ["ssh", "-o", "BatchMode=yes", "mi355-a", "docker", "exec", "-i",
                                               "user08-moe-kforge", "bash", "-c", "'tar -xf -'"]


def test_a_container_needs_the_ssh_transport():
    with pytest.raises(ValueError, match="container"):
        make_transport(Host("h", "kubectl", "/w", target="pod-1", container="c"))


def test_push_fetch_roundtrip_and_checksum(tmp_path):
    t = Transport([])
    src = tmp_path / "a.cu"
    src.write_text("int x;\n")
    t.push({"cand/a.cu": src, "job.json": b"{}"}, str(tmp_path / "remote"))
    assert t.fetch(str(tmp_path / "remote" / "cand" / "a.cu")) == b"int x;\n"


def test_fetch_detects_truncation(tmp_path, monkeypatch):
    t = Transport([])
    f = tmp_path / "r.json"
    f.write_text('{"status": "ok"}')
    real = t.check
    monkeypatch.setattr(t, "check", lambda cmd, *a, **k: "0" * 64 + "  x\n" if cmd.startswith("sha256sum") else real(cmd))
    with pytest.raises(TransportError):
        t.fetch(str(f))


@pytest.fixture
def mini_repo(tmp_path):
    """A repo copy with the real node package and a CPU-only op."""
    repo = tmp_path / "repo"
    shutil.copytree(REPO / "kforge", repo / "kforge", ignore=shutil.ignore_patterns("__pycache__"))
    op = repo / "ops" / "t"
    (op / "ck").mkdir(parents=True)
    (op / "ck" / "kernel.py").write_text("COST = 100\n")
    (op / "op.toml").write_text('name = "t"\ntitle = "t"\narch = "gfx942"\nlang = "py"\neditable = ["kernel.py"]\n'
                                'start = "ck"\ntarget_cases = ["a"]\n')
    (op / "node_eval.py").write_text(
        "def evaluate(job):\n"
        "    c = int((job.cand / 'kernel.py').read_text().split('=')[1])\n"
        "    i = int((job.inc / 'kernel.py').read_text().split('=')[1])\n"
        "    runs = [{'cand_us': c, 'inc_us': i}] * job.repeats\n"
        "    return {'build': {'cand': {'ok': True}}, 'identity': {'ok': True}, 'checks': [],\n"
        "            'timings': {'a': {'target': True, 'runs': runs}}}\n")
    return repo


def host(tmp_path):
    return Host("local", "local", str(tmp_path / "node"), python=sys.executable)


@pytest.mark.slow
def test_submit_local_end_to_end_and_drift(mini_repo, tmp_path):
    op = load_op(mini_repo, "t")
    cand = tmp_path / "cand"
    cand.mkdir()
    (cand / "kernel.py").write_text("COST = 90\n")
    h = host(tmp_path)
    res = evaluate.submit(mini_repo, op, h, "j1", "compile", cand, op.start, tmp_path / "out1", ["a"], 2, poll_s=0.1)
    assert res["status"] == "ok", res
    assert res["timings"]["a"]["runs"] == [{"cand_us": 90, "inc_us": 100}] * 2
    assert json.loads((tmp_path / "out1" / "result.json").read_text())["status"] == "ok"

    pkg = next((tmp_path / "node").glob("pkg-*"))
    (pkg / "ops" / "t" / "node_eval.py").write_text((pkg / "ops" / "t" / "node_eval.py").read_text() + "\n# edited\n")
    res = evaluate.submit(mini_repo, op, h, "j2", "compile", cand, op.start, tmp_path / "out2", ["a"], 1, poll_s=0.1)
    assert res["status"] == "invalid" and "drift" in res["reason"]


def test_package_skips_run_outputs(tmp_path):
    for rel in ("kforge/a.py", "ops/x/node_eval.py", "ops/x/checkpoints/00/kernel.cu",
                "ops/x/checkpoints/00/repro-h-1/result.json", "ops/x/selftest-h-1.md", "ops/x/bakeoff/l.md",
                "ops/x/scout/s/OUTPUT.md", "kforge/__pycache__/a.pyc"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    assert sorted(evaluate.package_files(tmp_path)) == ["kforge/a.py", "ops/x/checkpoints/00/kernel.cu",
                                                        "ops/x/node_eval.py"]
