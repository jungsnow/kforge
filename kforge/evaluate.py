"""Mac side of an evaluation: ship the evaluator snapshot and the job, run it detached, fetch and vet the result."""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import time
from pathlib import Path

from .config import Host, Op
from .node.job import evaluator_sha
from .transport import Transport, TransportError, make_transport

PACKAGE_DIRS = ("kforge", "ops")
DEADLINE_S = {"compile": 1200, "quick": 900, "bench": 900, "explore": 3600, "confirm": 3 * 3600, "noise": 3 * 3600,
              "bakeoff": 6 * 3600, "counters": 2400, "power": 900, "trace": 3600, "roofline": 1800}
POLL_FAILURES = 6           # consecutive failed polls before a job is given up (kubectl hiccups are common)
SKIP = ("__pycache__", ".pytest_cache", "bakeoff", "scout")
SKIP_PREFIX = ("repro-", "selftest-")          # outputs written next to checkpoints and ops
ARTIFACT = re.compile(r"[A-Za-z0-9_.-]+")       # a file the job lists for fetching: a bare name in its job dir


def package_files(repo: Path) -> dict:
    """What the node needs: the kforge package and every op (checkpoints included, for repro and baselines), without
    the outputs that runs write back into ops/ (they would change the snapshot hash for nothing)."""
    repo = Path(repo)
    out = {}
    for top in PACKAGE_DIRS:
        for p in sorted((repo / top).rglob("*")):
            rel = p.relative_to(repo).parts
            if p.is_file() and p.suffix != ".pyc" and not any(x in SKIP or x.startswith(SKIP_PREFIX) for x in rel):
                out[p.relative_to(repo).as_posix()] = p
    return out


def files_sha(files: dict) -> str:
    h = hashlib.sha256()
    for rel, p in sorted(files.items()):
        h.update(rel.encode() + b"\0" + Path(p).read_bytes() + b"\0")
    return h.hexdigest()[:12]


def reachable(host: Host, timeout: float = 60) -> bool:
    try:
        return make_transport(host).run("true", timeout=timeout)[0] == 0
    except Exception:  # noqa: BLE001 - any failure means "not now"
        return False


def gpu_ready(repo: Path, host: Host) -> tuple:
    """(ready, state) for the host's GPU by its own gate limits; (False, None) when it cannot be read."""
    if not host.gate:
        return True, None
    try:
        t = make_transport(host)
        pkg = ensure_package(repo, host, t)
        env = f"{host.env}; " if host.env else ""
        st = json.loads(t.check(f"{env}cd {shlex.quote(pkg)} && {host.python} -m kforge.node gpu {host.gpu}",
                                timeout=120).strip().splitlines()[-1])
    except Exception:  # noqa: BLE001 - unreadable means not ready
        return False, None
    from .node.gpu import idle
    return idle(st, host.max_vram, host.max_busy, host.min_free_gb), st


def ensure_package(repo: Path, host: Host, t: Transport) -> str:
    """Push an immutable snapshot pkg-<sha>/ unless the host has it; jobs never see files change under them."""
    files = package_files(repo)
    d = f"{host.workdir}/pkg-{files_sha(files)}"
    if t.check(f"test -f {shlex.quote(d)}/.complete && echo yes || echo no").strip() != "yes":
        t.push(files, d)
        t.check(f"touch {shlex.quote(d)}/.complete")
    return d


def job_spec(op: Op, host: Host, job_id: str, mode: str, cases: list, repeats: int, extra: dict | None = None) -> dict:
    spec = {"id": job_id, "mode": mode, "op": op.name, "arch": host.arch or op.arch, "op_arch": op.arch,
            "machine": host.machine, "gpu": host.gpu, "cases": cases,
            "repeats": repeats, "cfg": {**op.node, **host.ops.get(op.name, {})},
            "cache": host.cache or f"{host.workdir}/cache", "gate": host.gate, "max_busy": host.max_busy,
            "max_vram": host.max_vram, "min_free_gb": host.min_free_gb, "extra": extra or {}}
    if mode in ("confirm", "noise"):
        spec["confirm"] = op.confirm
    return spec


def _editable(src_dir: Path, op: Op) -> dict:
    return {name: Path(src_dir) / name for name in op.editable if (Path(src_dir) / name).exists()}


def submit(repo: Path, op: Op, host: Host, job_id: str, mode: str, cand_dir: Path, inc_dir: Path | None,
           out_dir: Path, cases: list, repeats: int, poll_s: float = 10, timeout_s: float | None = None,
           transport: Transport | None = None, extra: dict | None = None) -> dict:
    """Run one node job; returns the node's result dict, or a status error/invalid dict. Never raises on the
    remote side failing: an unusable result is an inconclusive verdict, not a crash of the loop."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = transport or make_transport(host)
    local_sha = evaluator_sha(repo, op.name)
    spec = job_spec(op, host, job_id, mode, cases, repeats, extra)
    (out_dir / "job.json").write_text(json.dumps(spec, indent=1))
    try:
        pkg = ensure_package(repo, host, t)
        jd = f"{host.workdir}/jobs/{job_id}"
        files = {"job.json": json.dumps(spec).encode()}
        files.update({f"cand/{k}": v for k, v in _editable(cand_dir, op).items()})
        if inc_dir is not None:
            files.update({f"inc/{k}": v for k, v in _editable(inc_dir, op).items()})
        t.check(f"rm -rf {shlex.quote(jd)}")
        t.push(files, jd)
        env = f"{host.env}; " if host.env else ""
        # setsid detaches the job from the exec session (kubectl exec streams die after ~15 min); not on macOS.
        pid = t.check(f"{env}cd {shlex.quote(pkg)} && S=$(command -v setsid || true); $S nohup {host.python} "
                      f"-m kforge.node run {shlex.quote(jd)} > {shlex.quote(jd)}/stdout.log 2>&1 < /dev/null & "
                      f"echo $!").strip().splitlines()[-1]
        q = shlex.quote(jd)
        deadline = time.time() + (timeout_s or DEADLINE_S.get(mode, 3600))
        failures = 0
        while True:
            try:
                state = t.check(f"test -f {q}/result.json && echo done || (kill -0 {pid} 2>/dev/null && echo running "
                                f"|| echo dead)", timeout=120).strip()
                failures = 0
            except (TransportError, subprocess.TimeoutExpired):
                failures += 1
                state = "unreachable" if failures >= POLL_FAILURES else "running"
            if state == "done":
                break
            if state in ("dead", "unreachable") or time.time() > deadline:
                if state != "dead":     # a job we stop waiting for must not keep the GPU
                    t.run(f"kill -TERM -- -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null", timeout=60)
                tail = t.run(f"tail -c 3000 {q}/stdout.log", timeout=60)[1]
                why = "timed out" if state == "running" else state
                return {"status": "error", "reason": f"node job {why}: {tail}"}
            time.sleep(poll_s)
        raw = t.fetch(f"{jd}/result.json")
        for name in ("node.log", "stdout.log"):
            rc, text, _ = t.run(f"tail -c 200000 {q}/{name}")
            if rc == 0:
                (out_dir / name).write_text(text)
        bad = None
        for name in json.loads(raw).get("artifacts") or []:
            if not isinstance(name, str) or not ARTIFACT.fullmatch(name) or name.startswith("."):
                bad = name
                break
            (out_dir / name).write_bytes(t.fetch(f"{jd}/{name}"))
    except (TransportError, OSError, TimeoutError, subprocess.TimeoutExpired) as e:
        return {"status": "error", "reason": f"transport: {e}"}
    (out_dir / "result.json").write_bytes(raw)
    if bad is not None:
        return {"status": "error", "reason": f"the job listed an artifact that is not a bare file name: {bad!r}"}
    res = json.loads(raw)
    if res.get("evaluator_sha") != local_sha:
        return {"status": "invalid", "reason": f"evaluator drift: node {res.get('evaluator_sha')} != local {local_sha}"}
    return res
