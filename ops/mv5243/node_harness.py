"""One run of Phuc's sparse-MLA op-test with kforge builds registered as candidates. Runs in its own process:
    python node_harness.py spec.json       (cwd = the op-test's optests/ directory)

spec.json: {"optests": dir, "modules": [[alias, module name, .so path], ...], "argv": op-test arguments,
            "adapters": [[alias, adapter .py, fetched source dir, env], ...] (bake-off only)}.
Registration order is the timing order within a case, so the caller alternates it between runs.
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


def register(tsm, alias: str, mod, so: str) -> None:
    import torch

    @tsm.REG.candidate(alias, lib="kforge-hip", family=tsm.FAMILY, src=so)
    def prepare(inp, case):
        T, H, D = tsm._dims(inp)
        out = torch.empty(T, H, D, dtype=torch.bfloat16, device=inp.q.device)   # allocated once, outside timing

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
