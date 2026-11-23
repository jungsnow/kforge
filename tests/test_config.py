import textwrap

import pytest

from kforge.config import Beam, RunCfg, load_hosts, load_op, load_run, write_run


def test_load_op_fills_defaults_and_resolves_start(repo):
    op = load_op(repo, "demo")
    assert op.gates.min_gain == 0.02
    assert op.gates.max_regress == 0.01
    assert op.gates.repeats == 3
    assert op.start == repo / "ops" / "demo" / "checkpoints" / "00-base"
    assert op.editable == ("kernel.cu",)
    assert op.node == {"harness": "x"}
    assert op.confirm == {"seeds": [1, 2]}


def test_load_op_rejects_missing_key_and_unknown_gate(repo):
    path = repo / "ops" / "demo" / "op.toml"
    original = path.read_text()
    path.write_text(original.replace('editable = ["kernel.cu"]\n', ""))
    with pytest.raises(ValueError, match="editable"):
        load_op(repo, "demo")
    path.write_text(original.replace("min_gain = 0.02", "min_gian = 0.02"))
    with pytest.raises(ValueError, match="min_gian"):
        load_op(repo, "demo")


def test_run_roundtrip_and_beam_kind_check(tmp_path):
    cfg = RunCfg(name="r1", op="demo", host="local",
                 beams=[Beam("exploit", "exploit", 2), Beam("waves8", "structural", 1, "8 waves x 16 heads")])
    write_run(tmp_path, cfg)
    back = load_run(tmp_path)
    assert back == cfg
    assert back.budget_usd == 5.0 and back.parallel == 1

    (tmp_path / "run.toml").write_text(textwrap.dedent("""
        name = "r1"
        op = "demo"
        host = "local"
        [[beams]]
        name = "bad"
        kind = "nonsense"
    """))
    with pytest.raises(ValueError, match="nonsense"):
        load_run(tmp_path)


def test_load_hosts(tmp_path):
    (tmp_path / "hosts.toml").write_text(textwrap.dedent("""
        [hosts.mi300-9]
        transport = "kubectl"
        target = "dung-thai-v029-mi300-9"
        workdir = "/workspace/kforge"
        env = "source /workspace/mv5243/vm_env.sh"
        gpu = 7

        [hosts.mi300-9.ops.mv5243]
        optests = "/workspace/mv5243/optests"

        [hosts.local]
        transport = "local"
        workdir = "/tmp/kf"
    """))
    hosts = load_hosts(tmp_path)
    assert set(hosts) == {"mi300-9", "local"}
    h = hosts["mi300-9"]
    assert (h.transport, h.target, h.gpu, h.context) == ("kubectl", "dung-thai-v029-mi300-9", 7, "")
    assert h.ops["mv5243"]["optests"] == "/workspace/mv5243/optests"
    assert hosts["local"].target == ""


def test_a_host_may_set_its_arch_and_machine(tmp_path):
    (tmp_path / "hosts.toml").write_text(textwrap.dedent("""
        [hosts.g28-g0]
        transport = "ssh"
        workdir = "/w"
        arch = "gfx942"
        machine = "mi325x"

        [hosts.plain]
        transport = "local"
        workdir = "/tmp/kf"
    """))
    hosts = load_hosts(tmp_path)
    assert (hosts["g28-g0"].arch, hosts["g28-g0"].machine) == ("gfx942", "mi325x")
    assert (hosts["plain"].arch, hosts["plain"].machine) == ("", "")


@pytest.mark.parametrize("key, value, why", [("arch", "gfx9000", "arch"), ("machine", "MI325X", "machine"),
                                            ("machine", "mi 325x", "machine")])
def test_a_bad_host_arch_or_machine_is_refused(tmp_path, key, value, why):
    (tmp_path / "hosts.toml").write_text(f'[hosts.h]\ntransport = "local"\nworkdir = "/w"\n{key} = "{value}"\n')
    with pytest.raises(ValueError, match=why):
        load_hosts(tmp_path)
