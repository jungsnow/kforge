"""Build a candidate `kernel.cu` + the op's fixed binding into a torch extension.

The module name and build directory are keyed by the sha256 of everything that affects the binary, so a stale
`.so` can never answer for new source (the aiter "loads an existing .so without checking flags" trap).
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import isa

BASE_FLAGS = ["-O3", "-std=c++20"]
STALE_LOCK_S = 900
_SINGLE = re.compile(r"^(-O[0-3]|-funroll-loops|-fno-unroll-loops|-ffp-contract=(fast|on|off))$")
_LLVM = re.compile(r"^-amdgpu-[\w.-]+(=[\w.,-]+)?$")


@dataclass
class Built:
    ok: bool
    sha: str
    name: str = ""                  # module name; the .so exports PyInit_<name>
    log: str = ""
    so: str = ""
    module: object = None
    resources: dict = field(default_factory=dict)
    globals: list = field(default_factory=list)
    isa_sha: str = ""               # normalized device + host assembly: equal means the same program


def read_flags(src_dir: Path) -> list:
    """flags.txt: whitespace-separated, allowlisted. `-mllvm` must be followed by an `-amdgpu-*` option."""
    path = Path(src_dir) / "flags.txt"
    if not path.exists():
        return []
    toks = path.read_text().split()
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t == "-mllvm":
            if i + 1 >= len(toks) or not _LLVM.match(toks[i + 1]):
                raise ValueError(f"flags.txt: -mllvm must be followed by an -amdgpu-* option, got {toks[i + 1:i + 2]}")
            out += [t, toks[i + 1]]
            i += 2
            continue
        if not _SINGLE.match(t):
            raise ValueError(f"flags.txt: {t!r} is not allowed")
        out.append(t)
        i += 1
    return out


def source_sha(files: list, flags: list, toolchain: str) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(Path(f).name.encode() + b"\0" + Path(f).read_bytes() + b"\0")
    h.update(" ".join(flags).encode() + b"\0" + toolchain.encode())
    return h.hexdigest()


GLOBAL_RE = re.compile(r"__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?(?:static\s+)?void\s+(\w+)")


def global_names(source: str) -> list:
    """`__global__` function names defined in a HIP source (templates included)."""
    return sorted(set(GLOBAL_RE.findall(source)))


# sha -> compiler log of a build that failed in this process. torch's JIT versioner records the sources' hash before
# it builds, so a second load() of the same sources (the job's prebuild, then its evaluate) skips the build and fails
# at import with "cannot open shared object file", hiding the compiler's error.
_FAILED: dict = {}


def build(src_dir: Path, binding: Path, arch: str, cache: Path, extra_flags: list = ()) -> Built:
    """Compile src_dir/kernel.cu + binding (op-owned, fixed) for one arch; import the module."""
    import torch
    from torch.utils.cpp_extension import load

    src_dir, cache = Path(src_dir), Path(cache)
    kernel = src_dir / "kernel.cu"
    try:
        flags = BASE_FLAGS + list(extra_flags) + read_flags(src_dir)
    except ValueError as e:
        return Built(False, "", log=str(e))
    sha = source_sha([kernel, binding], flags, f"torch {torch.__version__} hip {torch.version.hip} {arch}")
    if sha in _FAILED:
        return Built(False, sha, log=_FAILED[sha])
    bdir = cache / sha[:24]
    srcs = bdir / "src"
    srcs.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(kernel, srcs / "kernel.cu")
    shutil.copyfile(binding, srcs / Path(binding).name)
    name = f"kf_{sha[:16]}"
    baton = bdir / "lock"                   # torch's build lock; a killed build leaves it and every later load waits
    if baton.exists() and time.time() - baton.stat().st_mtime > STALE_LOCK_S:
        baton.unlink(missing_ok=True)
    old_arch = os.environ.get("PYTORCH_ROCM_ARCH")
    os.environ["PYTORCH_ROCM_ARCH"] = arch    # a caller's arch list would rebuild for every arch (and fail on gfx1100)
    try:
        mod = load(name=name, sources=[str(srcs / "kernel.cu"), str(srcs / Path(binding).name)],
                   extra_cuda_cflags=flags + ["-save-temps"], extra_cflags=["-O3"], build_directory=str(bdir),
                   verbose=False)
    except Exception as e:  # noqa: BLE001 - the compiler output is in the message
        _FAILED[sha] = "\n".join(str(e).splitlines()[-150:])
        return Built(False, sha, log=_FAILED[sha])
    finally:
        if old_arch is None:
            os.environ.pop("PYTORCH_ROCM_ARCH", None)
        else:
            os.environ["PYTORCH_ROCM_ARCH"] = old_arch
    so = str(Path(mod.__file__).resolve())
    if not so.startswith(str(bdir.resolve())):
        return Built(False, sha, log=f"loaded {so}, expected a module under {bdir}: stale import")
    resources = isa.resources(bdir, arch)
    isa_sha = isa.code_sha(bdir, arch)          # before trim: it reads the host assembly too
    trim(bdir, arch)
    return Built(True, sha, name=name, so=so, module=mod, resources=resources,
                 globals=global_names(kernel.read_text()), isa_sha=isa_sha)


def trim(bdir: Path, arch: str) -> None:
    """Drop -save-temps output nobody reads (preprocessed sources, bitcode, host assembly); keep the .so and the
    device .s the ISA table comes from."""
    for p in bdir.iterdir():
        if p.suffix in (".hipi", ".bc", ".out", ".txt") or (p.suffix == ".s" and arch not in p.name):
            p.unlink(missing_ok=True)
