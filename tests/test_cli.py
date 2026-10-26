import textwrap

import pytest

from kforge import cli, inbox


@pytest.fixture
def repo(kb, monkeypatch):
    (kb / "hosts.toml").write_text(textwrap.dedent("""
        [hosts.local]
        transport = "local"
        workdir = "/tmp/kf"
    """))
    (kb / "ops" / "demo" / "beams.toml").write_text(textwrap.dedent("""
        [[beams]]
        name = "waves8"
        kind = "structural"
        brief = "8 waves x 16 heads"
    """))
    monkeypatch.setattr(cli, "REPO", kb)
    return kb


def test_init_run_and_steering(repo, capsys):
    cli.main(["init-run", "r1", "--op", "demo", "--host", "local"])
    run = repo / "runs" / "r1"
    assert 'kind = "structural"' in (run / "run.toml").read_text()
    cli.main(["idea", "r1", "use", "32x32x8", "MFMA"])
    cli.main(["note", "r1", "focus on 100K"])
    k = repo / "mine.cu"
    k.write_text("// mine\n")
    cli.main(["try", "r1", str(k), "--note", "my ring"])
    assert [(i.kind, i.text) for i in inbox.items(run)] == [
        ("idea", "use 32x32x8 MFMA"), ("note", "focus on 100K"), ("try", "my ring")]
    cli.main(["pause", "r1"])
    assert (run / "PAUSE").exists()
    cli.main(["resume", "r1"])
    assert not (run / "PAUSE").exists()
    cli.main(["status", "r1"])
    out = capsys.readouterr().out
    assert "incumbent ckpt-00-base" in out and "inbox pending: 2" in out


def test_unknown_run_exits(repo):
    with pytest.raises(SystemExit):
        cli.main(["status", "nope"])
