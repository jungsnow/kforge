"""Run commands and move small files on a GPU host: local, kubectl exec, ssh, or ssh into a docker container.

Transfers go as a tar stream through the exec channel and are checked with sha256 on the far side: `kubectl cp` and
long exec streams have truncated files silently on our cluster.
"""
from __future__ import annotations

import hashlib
import io
import shlex
import subprocess
import tarfile
from pathlib import Path

from .config import Host


class TransportError(RuntimeError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Transport:
    """argv prefix + `bash -c <cmd>`; the prefix is empty for local, kubectl exec or ssh for remote."""

    def __init__(self, prefix: list, stdin_prefix: list | None = None, quote: bool = False):
        self.prefix = prefix
        self.stdin_prefix = stdin_prefix if stdin_prefix is not None else prefix
        self.quote = quote          # ssh joins argv into one remote command line

    def argv(self, cmd: str, stdin: bool = False) -> list:
        tail = ["bash", "-c", shlex.quote(cmd) if self.quote else cmd]
        return (self.stdin_prefix if stdin else self.prefix) + tail

    def run(self, cmd: str, timeout: float = 600, data: bytes | None = None) -> tuple:
        p = subprocess.run(self.argv(cmd, stdin=data is not None), input=data, capture_output=True, timeout=timeout)
        return p.returncode, p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace")

    def check(self, cmd: str, timeout: float = 600, data: bytes | None = None) -> str:
        rc, out, err = self.run(cmd, timeout, data)
        if rc != 0:
            raise TransportError(f"{cmd[:120]!r} failed (rc {rc}): {err.strip()[-800:]}")
        return out

    def push(self, files: dict, remote_dir: str) -> None:
        """files: relative path -> local Path or bytes. Verified by sha256 after extraction."""
        buf, want = io.BytesIO(), {}
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for rel, src in sorted(files.items()):
                data = src if isinstance(src, bytes) else Path(src).read_bytes()
                want[rel] = sha256(data)
                info = tarfile.TarInfo(rel)
                info.size, info.mode = len(data), 0o644
                tar.addfile(info, io.BytesIO(data))
        d = shlex.quote(remote_dir)
        names = " ".join(shlex.quote(r) for r in sorted(want))
        out = self.check(f"mkdir -p {d} && tar -C {d} -xf - && cd {d} && sha256sum {names}", data=buf.getvalue())
        got = {ln.split(None, 1)[1].strip().lstrip("*"): ln.split(None, 1)[0] for ln in out.splitlines() if ln.strip()}
        bad = [r for r, h in want.items() if got.get(r) != h]
        if bad:
            raise TransportError(f"push to {remote_dir}: checksum mismatch for {bad[:5]}")

    def fetch(self, remote_path: str) -> bytes:
        p = shlex.quote(remote_path)
        want = self.check(f"sha256sum {p}").split()[0]
        rc = subprocess.run(self.argv(f"cat {p}"), capture_output=True, timeout=600)
        if rc.returncode != 0 or sha256(rc.stdout) != want:
            raise TransportError(f"fetch {remote_path}: rc {rc.returncode}, checksum mismatch or truncated")
        return rc.stdout


def make_transport(host: Host) -> Transport:
    if host.container and host.transport != "ssh":
        raise ValueError(f"host {host.name!r}: container needs transport ssh, not {host.transport!r}")
    if host.transport == "local":
        return Transport([])
    if host.transport == "kubectl":
        base = ["kubectl"] + (["--context", host.context] if host.context else []) + \
               (["-n", host.namespace] if host.namespace else [])
        return Transport(base + ["exec", host.target, "--"], base + ["exec", "-i", host.target, "--"])
    if host.transport == "ssh":
        base = ["ssh", "-o", "BatchMode=yes", host.target]
        if host.container:          # a bare-metal docker host: commands run in the container, pids are its own
            return Transport(base + ["docker", "exec", host.container],
                             base + ["docker", "exec", "-i", host.container], quote=True)
        return Transport(base, quote=True)
    raise ValueError(f"unknown transport {host.transport!r}")
