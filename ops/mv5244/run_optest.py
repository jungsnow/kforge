"""Run Phuc's MV-5181 sparse-MLA op-test (decode phase) with one checkpoint registered as candidate `ckpt`, without
kforge.

    python run_optest.py --ckpt ops/mv5244/checkpoints/02-hybrid-v7-v8 --optests <dir with ops/ and common/> \\
        -- --mode time --phase decode --window trace --candidates ckpt,vllm_ragged_kernel

Arguments after `--` go to the op-test unchanged (see `python -m ops.test_sparse_mla -h` there). The checkpoint's
kernel.cu and this op's binding.cpp (which owns the split-K workspace) are built with torch.utils.cpp_extension and
the flags in the checkpoint's flags.txt, into a build directory named after their hash (so a stale build is never
reused).
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(ckpt: Path, arch: str):
    from torch.utils.cpp_extension import load

    srcs = [ckpt / "kernel.cu", HERE / "binding.cpp"]
    flags = (ckpt / "flags.txt").read_text().split() if (ckpt / "flags.txt").exists() else []
    h = hashlib.sha256(b"".join(p.read_bytes() for p in srcs) + " ".join(flags).encode()).hexdigest()[:16]
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    bdir = Path(os.environ.get("CKPT_BUILD_DIR", "/tmp/kforge-ckpt-builds")) / h
    bdir.mkdir(parents=True, exist_ok=True)
    return load(name=f"ckpt_{h}", sources=[str(p) for p in srcs], extra_cuda_cflags=["-O3", "-std=c++20", *flags],
                build_directory=str(bdir), verbose=bool(os.environ.get("CKPT_VERBOSE")))


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--optests", required=True)
    ap.add_argument("--arch", default="gfx942")
    split = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:split])
    sys.path.insert(0, a.optests)
    import torch
    from ops import test_sparse_mla as tsm

    mod = build(a.ckpt.resolve(), a.arch)

    @tsm.REG.candidate("ckpt", lib="kforge-hip", family=tsm.FAMILY, src=str(a.ckpt))
    def ckpt(inp, case):
        T, H, D = tsm._dims(inp)
        out = torch.empty(T, H, D, dtype=torch.bfloat16, device=inp.q.device)

        def fn(q, kv, idx, indptr, *, scale):
            mod.run(q, kv, idx, indptr, out, scale)
            return out

        return tsm._ragged_prep(fn, inp, inp.kv_cache, notes=f"checkpoint {a.ckpt.name}")

    return tsm.main(argv[split + 1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
