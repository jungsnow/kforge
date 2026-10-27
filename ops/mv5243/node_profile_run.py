"""Run one kforge-built MV-5243 module on one MV-5181 trace-step input, for the profiling modes (counters and thread
trace under rocprofv3, power under amd-smi sampling). Runs in the op-test directory on the job's GPU.

python node_profile_run.py <module.so> <isl> <step> once <calls>     # e.g. 100000 s20 once 1
python node_profile_run.py <module.so> <isl> <step> loop <seconds>   # prints "us_per_call <x>"
"""
import importlib.machinery
import importlib.util
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
from common import builders  # noqa: E402
from common.scenario import prefill_scenarios  # noqa: E402


def load(so: str):
    name = os.path.basename(so).split(".")[0]
    loader = importlib.machinery.ExtensionFileLoader(name, so)
    spec = importlib.util.spec_from_file_location(name, so, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def main() -> None:
    so, isl, step, how, amount = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5])
    mod = load(so)
    scn = [s for s in prefill_scenarios(isls=[isl], window="trace") if s.label.endswith(step)]
    if not scn:
        sys.exit(f"no trace step {step} at ISL {isl}")
    inp = builders.sparse_mla_prefill_inputs(scn[0], seed=0, device="cuda")
    out = torch.empty_like(inp.q)
    args = (inp.q, inp.kv_cache, inp.paged_kv_indices, inp.paged_kv_indptr, out, float(inp.scale))
    if how == "once":
        for _ in range(int(amount)):
            mod.run(*args)
        torch.cuda.synchronize()
        print(f"ran {scn[0].label} x{int(amount)}", flush=True)
        return
    for _ in range(3):                                   # warm-up
        mod.run(*args)
    torch.cuda.synchronize()
    print("start", flush=True)
    n, t0 = 0, time.time()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    while time.time() - t0 < amount:
        for _ in range(10):
            mod.run(*args)
        n += 10
        torch.cuda.synchronize()
    e1.record()
    torch.cuda.synchronize()
    print(f"us_per_call {e0.elapsed_time(e1) / n * 1000:.1f} calls {n}", flush=True)


if __name__ == "__main__":
    main()
