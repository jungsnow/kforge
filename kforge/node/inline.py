"""Debug-info helpers for the roofline capture, run on the GPU host (Python >= 3.10, standard library only).

- `chains`: the inline chain of each code address of a device object, outermost frame first, from
  `llvm-symbolizer --inlines --output-style=JSON` (which prints the innermost frame first).
- `insn_sha`: a hash of a build's device instruction stream alone. A build with line tables adds `.file`/`.loc`
  directives, `.Ltmp` labels and debug sections to its assembly, which the build's `isa_sha` counts; this hash keeps
  only the instructions, so equal hashes mean the traced build runs the timed build's code.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

_MODULE = re.compile(r"kf_[0-9a-f]{16}")
_CUID = re.compile(r"__hip_cuid_[0-9a-f]+")


def parse(output: str, vaddrs: list[int]) -> dict[int, list[tuple[str, int]]]:
    """Frames per address from the symbolizer's JSON (one array, or one object per line), outermost first. Frames
    with an unknown file are dropped; an address with no frame left is absent."""
    output = output.strip()
    try:
        rows = json.loads(output) if output else []
        rows = rows if isinstance(rows, list) else [rows]
    except json.JSONDecodeError:
        rows = [json.loads(ln) for ln in output.splitlines() if ln.strip()]
    out = {}
    for n, row in enumerate(rows):
        addr = row.get("Address")
        try:
            a = int(addr, 0) if isinstance(addr, str) else int(addr) if addr is not None else vaddrs[n]
        except (ValueError, IndexError):
            continue
        frames = [(str(s.get("FileName", "")), int(s.get("Line") or 0)) for s in row.get("Symbol") or []]
        frames = [f for f in reversed(frames) if f[0] and f[0] != "??"]
        if frames:
            out[a] = frames
    return out


def chains(elf: Path, vaddrs: list[int], symbolizer: str) -> dict[int, list[tuple[str, int]]]:
    """Inline chains of `vaddrs` in the device object `elf`; {} when the symbolizer cannot run."""
    if not vaddrs:
        return {}
    try:
        p = subprocess.run([symbolizer, f"--obj={elf}", "--inlines", "--output-style=JSON"],
                           input="".join(f"0x{a:x}\n" for a in vaddrs), capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if p.returncode != 0:
        return {}
    try:
        return parse(p.stdout, vaddrs)
    except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
        return {}


def sources(code_rows: list) -> dict[int, tuple[str, int]]:
    """{vaddr: (file base name, line)} of the rows of a decoder `code.json` that carry a source line: "file:line", or
    for inlined code the chain "file:line -> file:line -> ..." whose first entry is the instruction's own line."""
    out = {}
    for r in code_rows:
        try:
            head, sep, tail = str(r[3] or "").split(" -> ")[0].strip().rpartition(":")
            if sep and tail.isdigit() and int(tail) > 0 and not str(r[0]).startswith(";"):
                out[int(r[5])] = (head.replace("\\", "/").rsplit("/", 1)[-1], int(tail))
        except (IndexError, TypeError, ValueError):
            continue
    return out


def match_rate(chains: dict, src: dict) -> float | None:
    """Share of the addresses with a decoder source line whose innermost inline frame names the same file and line:
    chains from the wrong object (a relocatable .o at another base) still resolve, but not to these lines. None when
    the trace gives no line to compare with."""
    if not src:
        return None
    hit = sum(1 for a, (f, n) in src.items()
              if chains.get(a) and (chains[a][-1][0].replace("\\", "/").rsplit("/", 1)[-1], chains[a][-1][1]) == (f, n))
    return hit / len(src)


def insn_sha(build_dir: Path, arch: str) -> str:
    """Hash of the instructions of a build's device assembly (`*amdgcn*<arch>*.s`), without comments, directives,
    labels, debug sections and the metadata block, with build-specific names normalized. Empty if there is none."""
    files = sorted(Path(build_dir).glob(f"*amdgcn*{arch}*.s")) if Path(build_dir).exists() else []
    if not files:
        return ""
    h = hashlib.sha256()
    for f in files:
        debug = meta = False
        for line in f.read_text(errors="replace").splitlines():
            t = line.split(";", 1)[0].strip()
            if not t:
                continue
            if t.startswith(".amdgpu_metadata"):
                meta = True
            if meta:
                meta = not t.startswith(".end_amdgpu_metadata")
                continue
            if t.startswith((".section", ".text", ".data", ".bss")):
                debug = t.startswith(".section") and ".debug" in t
                continue
            if debug or t.startswith(".") or t.endswith(":"):
                continue
            h.update(_CUID.sub("__hip_cuid_X", _MODULE.sub("kf_X", " ".join(t.split()))).encode() + b"\n")
    return h.hexdigest()[:16]
