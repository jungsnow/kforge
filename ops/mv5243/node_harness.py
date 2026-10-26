"""One run of Phuc's sparse-MLA op-test with kforge builds registered as candidates. Runs in its own process:
    python node_harness.py spec.json       (cwd = the op-test's optests/ directory)

spec.json: {"optests": dir, "modules": [[alias, module name, .so path], ...], "argv": op-test arguments}.
Registration order is the timing order within a case, so the caller alternates it between runs.
"""
import importlib.util
import json
import sys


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
    return tsm.main(spec["argv"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
