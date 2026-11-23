"""Typed views of op.toml, run.toml and hosts.toml."""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

BEAM_KINDS = ("exploit", "near_miss", "structural", "human", "tidy", "stack")


@dataclass(frozen=True)
class Gates:
    min_gain: float = 0.01          # objective gain a win must reach (also floored by measured noise)
    max_regress: float = 0.01       # per-case slowdown allowed
    line_cost: float = 0.0005       # extra gain demanded per added line (simplicity criterion)
    repeats: int = 3                # timing runs in the explore stage
    confirm_repeats: int = 5
    max_head_cos_diff: float | None = None


@dataclass(frozen=True)
class Op:
    name: str
    title: str
    arch: str
    lang: str
    root: Path
    editable: tuple[str, ...]
    tags: tuple[str, ...]
    start: Path
    target_cases: tuple[str, ...]
    gates: Gates
    node: dict          # op-specific settings, read only by ops/<op>/node_eval.py
    confirm: dict       # hidden settings for the confirm stage; never shown to agents


@dataclass(frozen=True)
class Beam:
    name: str
    kind: str
    weight: int = 1
    brief: str = ""
    tags: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()            # structural: the plan, one attempt lineage step at a time
    budget_usd: float = 0.0                # this beam's agent budget and timeout (0: the run's)
    agent_timeout_s: int = 0


@dataclass
class RunCfg:
    name: str
    op: str
    host: str
    beams: list[Beam] = field(default_factory=list)
    model: str = "opus"
    effort: str = "high"
    budget_usd: float = 5.0
    agent_timeout_s: int = 3600
    parallel: int = 1
    max_attempts: int = 200
    stall_after: int = 25
    tidy: bool = True


@dataclass(frozen=True)
class Host:
    name: str
    transport: str              # local | kubectl | ssh
    workdir: str
    target: str = ""            # pod or ssh host
    container: str = ""         # ssh only: a long-lived docker container on that host that runs every node command
    context: str = ""           # kubectl --context
    namespace: str = ""
    env: str = ""               # shell snippet sourced before every node command
    python: str = "python3"
    gpu: int = 0
    gate: bool = True           # refuse jobs unless the GPU is idle; false only for CPU-only hosts (the toy op)
    max_busy: float = 0.05      # gate: GPU busy fraction at job start and end
    max_vram: float = 0.02      # gate: VRAM fraction already allocated (raise it to share a GPU with an idle server)
    min_free_gb: float = 0      # gate: free VRAM the job needs (use with a raised max_vram)
    cache: str = ""             # build cache on the host (local disk is faster than NFS); default <workdir>/cache
    ops: dict = field(default_factory=dict)   # per-op host settings (paths of harnesses on that host)
    arch: str = ""              # the host's GPU arch when it differs from the op's (a key of kforge.node.isa.ARCH)
    machine: str = ""           # the host's machine model, e.g. "mi325x": knowledge/machines/<machine>.toml


def _read(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _require(d: dict, keys: tuple[str, ...], where: Path) -> None:
    missing = [k for k in keys if k not in d]
    if missing:
        raise ValueError(f"{where}: missing {', '.join(missing)}")


def _gates(d: dict, where: Path) -> Gates:
    known = {f.name for f in fields(Gates)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(f"{where}: unknown [gates] keys {unknown}")
    return Gates(**d)


def load_op(repo: Path, name: str) -> Op:
    root = Path(repo) / "ops" / name
    path = root / "op.toml"
    d = _read(path)
    _require(d, ("name", "title", "arch", "lang", "editable", "start", "target_cases"), path)
    return Op(name=d["name"], title=d["title"], arch=d["arch"], lang=d["lang"], root=root,
              editable=tuple(d["editable"]), tags=tuple(d.get("tags", ())), start=root / d["start"],
              target_cases=tuple(d["target_cases"]), gates=_gates(d.get("gates", {}), path),
              node=d.get("node", {}), confirm=d.get("confirm", {}))


def _beam(d: dict, where: Path) -> Beam:
    _require(d, ("name", "kind"), where)
    if d["kind"] not in BEAM_KINDS:
        raise ValueError(f"{where}: beam {d['name']!r} has kind {d['kind']!r}, expected one of {BEAM_KINDS}")
    unknown = sorted(set(d) - {f.name for f in fields(Beam)})
    if unknown:
        raise ValueError(f"{where}: beam {d['name']!r} has unknown keys {unknown}")
    steps = d.get("steps", [])
    if not isinstance(steps, list) or not all(isinstance(x, str) for x in steps):
        raise ValueError(f"{where}: beam {d['name']!r}: steps must be a list of strings")
    return Beam(name=d["name"], kind=d["kind"], weight=int(d.get("weight", 1)), brief=d.get("brief", ""),
                tags=tuple(d.get("tags", ())), steps=tuple(d.get("steps", ())),
                budget_usd=float(d.get("budget_usd", 0.0)), agent_timeout_s=int(d.get("agent_timeout_s", 0)))


def load_run(run_dir: Path) -> RunCfg:
    path = Path(run_dir) / "run.toml"
    d = _read(path)
    _require(d, ("name", "op", "host"), path)
    beams = [_beam(b, path) for b in d.pop("beams", [])]
    known = {f.name for f in fields(RunCfg)} - {"beams"}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}")
    return RunCfg(beams=beams, **d)


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def write_run(run_dir: Path, cfg: RunCfg) -> Path:
    lines = [f"{f.name} = {_toml_value(getattr(cfg, f.name))}" for f in fields(RunCfg) if f.name != "beams"]
    for b in cfg.beams:
        lines += ["", "[[beams]]"] + [f"{f.name} = {_toml_value(getattr(b, f.name))}" for f in fields(Beam)
                                       if getattr(b, f.name) != f.default]   # defaults stay implicit
    path = Path(run_dir) / "run.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def load_hosts(repo: Path) -> dict[str, Host]:
    path = Path(repo) / "hosts.toml"
    if not path.exists():
        raise ValueError(f"{path} not found: copy hosts.toml.example and edit it")
    out = {}
    from .node.isa import ARCH
    for name, d in _read(path).get("hosts", {}).items():
        _require(d, ("transport", "workdir"), path)
        if d.get("arch") and d["arch"] not in ARCH:
            raise ValueError(f"{path}: host {name}: arch {d['arch']!r} is not one of {', '.join(sorted(ARCH))}")
        if d.get("machine") and not re.fullmatch(r"[a-z0-9-]+", d["machine"]):
            raise ValueError(f"{path}: host {name}: machine {d['machine']!r} must be lower-case letters, digits and "
                             f"'-' (the name of knowledge/machines/<machine>.toml)")
        out[name] = Host(name=name, **d)
    return out
