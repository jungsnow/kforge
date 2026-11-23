"""Run one glm53moe library on one case, for the profiling modes (counters and thread trace under rocprofv3, power
under amd-smi sampling). Runs on the job's GPU.

python node_profile_run.py <optests dir> <library> <variant | floor[@gx]> <case> once <calls>
python node_profile_run.py <optests dir> <library> <variant | floor[@gx]> <case> loop <seconds>   # prints us_per_call
python node_profile_run.py <optests dir> <library> <variant | floor[@gx]> <case> replay <replays>
python node_profile_run.py <optests dir> <library> <variant | floor[@gx]> <case> warm <calls>

once: `calls` eager calls on the original weights, after a 2 GiB read that pushes the weights out of the caches, so
      the counters of a call are those of cold weights. With "floor" the library is the op's pure-read kernel and
      the call reads the bytes of the case's distinct experts in one launch; "floor@512" launches 512 workgroups.
loop: replays a CUDA graph of 64 calls over 16 rotated weight copies for `seconds` (the clock of the evaluator).
replay: builds that graph and replays it `replays` times (the roofline's timed regime: a call inside a replay).
warm: `calls` eager calls on the 16 rotated weight copies in turn (the roofline's fallback regime).
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import node_moe as M  # noqa: E402


def main() -> None:
    optests, so, variant, case, how, amount = sys.argv[1:7]
    T = M.optest(optests)
    import torch

    weights = M.make_weights(T)
    x, wts, ids, experts = M.make_case(T, case)
    nbytes = experts * sum(M.EXPERT_BYTES)
    if variant.split("@")[0] == "floor":
        floor = M.Floor(so)
        gx = int(variant.split("@")[1]) if "@" in variant else 256

        def call(w):
            return floor.read(w["scratch"], nbytes, gx)

        def rotation(n):       # never written: every read comes from memory
            return [{"scratch": torch.empty((M.E * sum(M.EXPERT_BYTES),), dtype=torch.uint8)} for _ in range(n)]
    else:
        lib = M.Lib(so, int(variant))

        def call(w):
            return lib.fwd(x, w["w1"], w["w2"], wts, ids, w["w1_scale"], w["w2_scale"], swiglu_limit=T.SWIGLU_LIMIT)

        def rotation(n):
            return M.rotation(weights, n)

    if how == "once":
        w0 = rotation(1)[0]
        flush = torch.empty((2 << 30,), dtype=torch.uint8)
        for _ in range(int(amount)):
            flush.sum()                        # a kernel the profiler's filter does not match
            torch.cuda.synchronize()
            call(w0)
            torch.cuda.synchronize()
        print(f"ran {case} x{int(amount)} experts {experts} bytes {nbytes}", flush=True)
        return
    rot = rotation(16)
    if how == "warm":
        for i in range(int(amount)):
            call(rot[i % len(rot)])
        torch.cuda.synchronize()
        print(f"ran {case} warm x{int(amount)} experts {experts} bytes {nbytes}", flush=True)
        return
    graph = M.make_graph(lambda i: call(rot[i]), len(rot))
    if how == "replay":
        for _ in range(int(amount)):
            graph.replay()
        torch.cuda.synchronize()
        print(f"ran {case} replay x{int(amount)} of {M.GRAPH_CALLS} calls experts {experts} bytes {nbytes}", flush=True)
        return
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    print("start", flush=True)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < float(amount):
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize()
        n += 20 * M.GRAPH_CALLS
    print(f"us_per_call {(time.perf_counter() - t0) / n * 1e6:.2f} calls {n}", flush=True)


if __name__ == "__main__":
    main()
