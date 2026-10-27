"""Register, LDS and occupancy facts of a build, read from the compiler's own output (no GPU needed).

Sources: the `.amdgpu_metadata` block that ends every AMDGPU `.s` file (the same YAML `llvm-readelf --notes`
prints) and the instruction stream between a kernel's label and its `.Lfunc_end` label.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

# Per CU: 4 SIMDs. Per SIMD: 512 VGPR+AGPR per lane (unified file, 8-register granule), at most 8 waves.
ARCH = {
    "gfx942": {"lds": 64 * 1024, "regs": 512, "granule": 8, "waves": 8},
    "gfx950": {"lds": 160 * 1024, "regs": 512, "granule": 8, "waves": 8},
}

KEYS = {".vgpr_count": "vgpr", ".agpr_count": "agpr", ".sgpr_count": "sgpr", ".vgpr_spill_count": "vgpr_spill",
        ".sgpr_spill_count": "sgpr_spill", ".group_segment_fixed_size": "lds",
        ".private_segment_fixed_size": "scratch", ".max_flat_workgroup_size": "threads"}

OPCODES = {           # counter -> opcode prefixes
    "mfma": ("v_mfma",),
    "lds_read": ("ds_read", "ds_load"),
    "lds_write": ("ds_write", "ds_store"),
    "global_load": ("global_load", "buffer_load"),
    "global_store": ("global_store", "buffer_store"),
    "scratch": ("scratch_", "buffer_load_dword off", "buffer_store_dword off"),
    "waitcnt": ("s_waitcnt",),
    "barrier": ("s_barrier",),
    "agpr_copy": ("v_accvgpr_read", "v_accvgpr_write", "v_accvgpr_mov"),
}

def parse_metadata(text: str) -> dict:
    """kernel name -> {vgpr, agpr, sgpr, vgpr_spill, sgpr_spill, lds, scratch, threads}.

    Kernel-level keys sit at one indentation column; the nested `.args` lists (which also have `.name`) sit deeper.
    """
    lines = text.splitlines()
    if "amdhsa.kernels:" not in (ln.strip() for ln in lines):
        return {}
    start = [ln.strip() for ln in lines].index("amdhsa.kernels:")
    kernels, cur, col = {}, None, None

    def close():
        if cur and "name" in cur:
            kernels[cur.pop("name")] = {v: cur.get(v, 0) for v in KEYS.values()}

    for ln in lines[start + 1:]:
        body = ln.strip()
        indent = len(ln) - len(ln.lstrip())
        if not body:
            continue
        if col is not None and indent < col - 2:
            break                                   # left the kernel list (amdhsa.target, ...)
        if body.startswith("- ") and (col is None or indent == col - 2):
            close()
            cur, col, body = {}, indent + 2, body[2:]
        elif indent != col:
            continue                                # nested under .args
        key, _, val = body.partition(":")
        if key == ".name":
            cur["name"] = val.strip().strip("'\"")
        elif key in KEYS:
            cur[KEYS[key]] = int(val)
    close()
    return kernels


def inst_counts(asm: str) -> dict:
    """kernel label -> Counter of OPCODES groups over its body."""
    out, cur = {}, None
    for ln in asm.splitlines():
        ln = ln.split(";", 1)[0]                # LLVM follows labels with "; @name"
        s = ln.strip()
        if not s:
            continue
        if s.startswith(".Lfunc_end"):
            cur = None
        elif s.endswith(":") and not s.startswith((".", "s_", "v_")) and " " not in s:
            cur = out.setdefault(s[:-1], Counter({k: 0 for k in OPCODES}))
        elif cur is not None and ln.startswith(("\t", " ")):
            for name, prefixes in OPCODES.items():
                if s.startswith(prefixes):
                    cur[name] += 1
    return {k: dict(v) for k, v in out.items()}


def waves_per_simd(arch: str, vgpr: int, agpr: int, lds: int, threads: int) -> int:
    """`vgpr` is the metadata's .vgpr_count: on gfx90a and later it is already the unified total (the AGPRs start
    at .amdhsa_accum_offset, after the arch VGPRs), so `agpr` must not be added again."""
    a = ARCH[arch]
    g = a["granule"]
    regs = max(g, -(-vgpr // g) * g)
    by_regs = a["regs"] // regs
    waves_per_wg = -(-threads // 64)
    by_lds = (a["lds"] // lds) * waves_per_wg // 4 if lds else a["waves"]
    return max(0, min(a["waves"], by_regs, by_lds))


def resources(build_dir: Path, arch: str) -> dict:
    """Per-kernel resources + waves/SIMD + instruction counts from the device `.s` files in a build directory."""
    out = {}
    for s in sorted(Path(build_dir).rglob(f"*amdgcn-amd-amdhsa*{arch}*.s")):
        text = s.read_text(errors="replace")
        counts = inst_counts(text)
        for name, r in parse_metadata(text).items():
            r["waves_per_simd"] = waves_per_simd(arch, r["vgpr"], r["agpr"], r["lds"], r["threads"] or 64)
            r["insts"] = counts.get(name, {})
            out[name] = r
    return out


_MODULE = re.compile(r"kf_[0-9a-f]{16}")
_CUID = re.compile(r"__hip_cuid_[0-9a-f]+")        # clang's -fuse-cuid=hash: hashes the source path and the options
_GPUBIN = re.compile(r"__hip_gpubin_handle_[0-9a-f]+")
_CACHE_PATH = re.compile(r"[^\"\s]*kforge-cache[^/\"\s]*/[0-9a-f]{24}")     # __FILE__ strings name the build dir
_LINE_ARG = re.compile(r"^(\s*movl\s+\$)\d+(,\s*%edx)$")
_DROP = (".file", ".loc", ".ident")
ISA_SHA_FILE = "isa-v2.sha"        # versioned: a hash saved under an older normalization is not reused
_SECTIONS = (".section", ".text", ".data", ".bss")


def _normalized(text: str, comment: str, host: bool = False) -> str:
    """Assembly with what a rename, a comment or the build directory changes removed: comments, file/line/ident
    directives, the source-hash module name, clang's per-build cuid and gpubin handle names, and kforge cache paths.
    In host assembly also the embedded device binary (hashed through the device assembly) and TORCH_CHECK's
    __LINE__ (the third argument of torchCheckFail), which moves whenever lines are added above a check."""
    out, in_fatbin = [], False
    for line in text.splitlines():
        line = line.split(comment, 1)[0].rstrip()
        t = line.lstrip()
        if not t or t.startswith(_DROP):
            continue
        if host and t.startswith(_SECTIONS):
            in_fatbin = ".hip_fatbin" in t
        if in_fatbin or (host and "__CLANG_OFFLOAD_BUNDLE__" in t):
            continue
        for rx, sub in ((_MODULE, "kf_X"), (_CUID, "__hip_cuid_X"), (_GPUBIN, "__hip_gpubin_handle_X"),
                        (_CACHE_PATH, "BUILD")):
            line = rx.sub(sub, line)
        out.append(line)
    if host:
        for i in range(len(out) - 1):
            if "torchCheckFail" in out[i + 1]:
                out[i] = _LINE_ARG.sub(r"\1N\2", out[i])
    return "\n".join(out)


def code_sha(build_dir: Path, arch: str) -> str:
    """Hash of the device and host assembly of a build (-save-temps), normalized: two sources with the same hash
    compile to the same program, so a tidy-up that keeps it needs no GPU timing. A build directory keeps the hash in
    ISA_SHA_FILE (the host assembly is trimmed after the first build, and a cache hit does not rebuild it). Empty if
    neither is there."""
    saved = Path(build_dir) / ISA_SHA_FILE
    h, n = hashlib.sha256(), 0
    for s in sorted(Path(build_dir).glob("*.s")):
        device = "amdgcn" in s.name
        if not device and "x86_64" not in s.name:
            continue
        h.update(b"device\0" if device else b"host\0")
        h.update(_normalized(s.read_text(errors="replace"), ";" if device else "#", host=not device).encode())
        n += 1
    if n == 2:
        saved.write_text(h.hexdigest()[:16])
        return h.hexdigest()[:16]
    return saved.read_text().strip() if saved.exists() else ""


def table(res: dict) -> str:
    """One line per kernel, for the agent and the logs."""
    if not res:
        return "(no ISA resources found)"
    rows = ["kernel | vgpr+agpr=total sgpr | spills v/s | scratch | lds | waves/SIMD | "
            "mfma lds_r lds_w gload waitcnt agpr_copy"]
    for name, r in res.items():
        i = r.get("insts", {})
        regs = f"{r['vgpr'] - r['agpr']}+{r['agpr']}={r['vgpr']}"    # .vgpr_count is the unified total
        rows.append(f"{name[:60]} | {regs} {r['sgpr']} | {r['vgpr_spill']}/{r['sgpr_spill']} | "
                    f"{r['scratch']} | {r['lds']} | {r.get('waves_per_simd', '?')} | {i.get('mfma', 0)} "
                    f"{i.get('lds_read', 0)} {i.get('lds_write', 0)} {i.get('global_load', 0)} {i.get('waitcnt', 0)} "
                    f"{i.get('agpr_copy', 0)}")
    return "\n".join(rows)
