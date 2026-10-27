"""Run one kforge-built MV-5244 module on one MV-5181 decode case, for the profiling modes (counters and thread trace
under rocprofv3, power under amd-smi sampling). Runs in the op-test directory on the job's GPU.

python node_profile_run.py <module.so> <isl> <case label> once <calls>    # e.g. 8192 D8K_B192r129_tr once 1
python node_profile_run.py <module.so> <isl> <case label> loop <seconds>  # prints "us_per_call <x>"

A label ending in _tr is a trace config (rank 0's recorded window); D8K_B16 style labels are sweep cases (B rows).
"""
import importlib.machinery
import importlib.util
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
from common import builders  # noqa: E402
from common.scenario import decode_scenarios  # noqa: E402


def load(so: str):
    name = os.path.basename(so).split(".")[0]
    loader = importlib.machinery.ExtensionFileLoader(name, so)
    spec = importlib.util.spec_from_file_location(name, so, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def scenario(isl: int, label: str):
    if label.endswith("_tr"):
        found = decode_scenarios(isls=[isl], window="trace")
    else:
        m = re.search(r"_B(\d+)", label)
        found = decode_scenarios(isls=[isl], batches=[int(m.group(1))] if m else None)
    for s in found:
        if s.case_id == label:                   # the harness's case name (label is set for prefill steps only)
            return s
    sys.exit(f"no decode case {label} at ISL {isl}; have {[s.case_id for s in found]}")


def main() -> None:
    so, isl, label, how, amount = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5])
    mod = load(so)
    scn = scenario(isl, label)
    inp = builders.sparse_mla_decode_inputs(scn, seed=0, device="cuda")
    kv = inp.kv_cache[..., :512] if inp.kv_cache.shape[-1] != 512 else inp.kv_cache
    kv = kv.reshape(-1, 512) if kv.dim() == 3 else kv
    out = torch.empty_like(inp.q[..., :512])
    args = (inp.q[..., :512].contiguous(), kv, inp.paged_kv_indices, inp.paged_kv_indptr, out, float(inp.scale))
    if how == "once":
        for _ in range(int(amount)):
            mod.run(*args)
        torch.cuda.synchronize()
        print(f"ran {label} x{int(amount)}", flush=True)
        return
    for _ in range(3):                                   # warm-up
        mod.run(*args)
    torch.cuda.synchronize()
    print("start", flush=True)
    n, t0 = 0, time.time()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    while time.time() - t0 < amount:
        for _ in range(50):
            mod.run(*args)
        n += 50
        torch.cuda.synchronize()
    e1.record()
    torch.cuda.synchronize()
    print(f"us_per_call {e0.elapsed_time(e1) / n * 1000:.1f} calls {n}", flush=True)


if __name__ == "__main__":
    main()
