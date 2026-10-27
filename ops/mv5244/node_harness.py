"""One run of Phuc's sparse-MLA op-test with kforge builds registered as candidates. Runs in its own process:
    python node_harness.py spec.json       (cwd = the op-test's optests/ directory)

spec.json: {"optests": dir, "modules": [[alias, module name, .so path], ...], "argv": op-test arguments,
            "adapters": [[alias, adapter .py, fetched source dir, env], ...] (bake-off only),
            "warm": alias measured first in every case and then ignored}.
Registration order is the timing order within a case, so the caller alternates it between runs. At 100K the first
kernel timed in a case (every case but a process's first) ran ~4 % slow, the ones after it agreed within 0.2 %
(mi300-9, 2026-10-27): "warm" takes that slot.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path


def load(name: str, so: str):
    spec = importlib.util.spec_from_file_location(name, so)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# One output buffer per case, shared by every kforge registration. At 100K the output buffer's physical placement
# swung the same kernel's time by ~4 % (its 1 GB write stream competes with the KV working set in the Infinity
# Cache), so separate buffers made A/B comparisons unfair (A/A experiment on mi300-9, 2026-10-27).
_OUT: dict = {}


def shared_out(torch, inp, T: int, H: int, D: int):
    key = (id(inp), T)
    if key not in _OUT:
        _OUT.clear()
        _OUT[key] = torch.empty(T, H, D, dtype=torch.bfloat16, device=inp.q.device)
    out = _OUT[key]
    out.fill_(float("nan"))      # outside timing: rows a candidate does not write cannot inherit another's output
    return out


def register(tsm, alias: str, mod, so: str) -> None:
    import torch

    @tsm.REG.candidate(alias, lib="kforge-hip", family=tsm.FAMILY, src=so)
    def prepare(inp, case):
        T, H, D = tsm._dims(inp)
        out = shared_out(torch, inp, T, H, D)

        def fn(q, kv, idx, indptr, *, scale):
            mod.run(q, kv, idx, indptr, out, scale)
            return out

        return tsm._ragged_prep(fn, inp, inp.kv_cache, notes=f"kforge {alias}")


def main(path: str) -> int:
    spec = json.loads(open(path).read())
    sys.path.insert(0, spec["optests"])
    import torch  # noqa: F401  (the extension links libtorch)
    from ops import test_sparse_mla as tsm

    for alias, name, so in spec["modules"]:
        register(tsm, alias, load(name, so), so)
    for alias, adapter, src, env in spec.get("adapters", []):
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)                    # some sources read their switches at import (autotune)
        try:
            load(f"kf_adapter_{alias}", adapter).register(tsm, Path(src), alias)
        except Exception as e:  # noqa: BLE001 - a broken adapter is an unavailable row, not a lost bake-off
            tsm.REG.unavailable(alias, f"adapter failed: {type(e).__name__}: {str(e)[:300]}", doc=adapter,
                                lib="vendor", src=src, family=tsm.FAMILY)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    if spec.get("warm"):
        first = spec["warm"]
        tsm.REG._specs = {first: tsm.REG._specs[first], **{k: v for k, v in tsm.REG._specs.items() if k != first}}
    return tsm.main(known_candidates(spec["argv"], set(tsm.REG.names())))


def known_candidates(argv: list, known: set) -> list:
    """Drop --candidates names this op-test copy does not register: the op-test would reject the whole list."""
    if "--candidates" not in argv:
        return argv
    i = argv.index("--candidates") + 1
    wanted = argv[i].split(",")
    missing = [n for n in wanted if n not in known and not any(ch in n for ch in "*?[")]
    if missing:
        print(f"[kforge] not registered in this op-test, skipped: {missing}", file=sys.stderr)
    return argv[:i] + [",".join(n for n in wanted if n not in missing)] + argv[i + 1:]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
