"""One GPU process of the glm53moe evaluator: correctness or timing of built kernel libraries on a list of cases.

python node_harness.py <spec.json>

spec: optests (the campaign's op-test directory), mods [[alias, library, variant], ...] in timing order, floor (the
floor library or null), cases, mode (check | time), x_scales (check), rotate, replays, max_l2, warm (time the first
library once per case and discard it), out (a .jsonl path; one JSON row per line).

check rows: kind check, case, x_scale, candidate, status (ok | fail | error), l2, same_bits, graph_equal, notes.
time rows:  kind time, case, candidate, status, us (median wall per call), min_us, kernels, experts.
            The floor rows are candidates floor_k1 / floor_k2 (the bytes of each kernel, one launch each) and
            floor_all (all bytes in one launch).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import node_moe as M  # noqa: E402


def main() -> None:
    spec = json.loads(open(sys.argv[1]).read())
    T = M.optest(spec["optests"])
    import torch

    out = open(spec["out"], "a")

    def emit(row: dict) -> None:
        out.write(json.dumps(row) + "\n")
        out.flush()

    weights = M.make_weights(T)
    libs = [(alias, M.Lib(so, variant)) for alias, so, variant in spec["mods"]]
    limit = T.SWIGLU_LIMIT

    if spec["mode"] == "check":
        for case in spec["cases"]:
            for xs in spec.get("x_scales", [1.0]):
                x, wts, ids, experts = M.make_case(T, case, xs)
                ref = T.run_torch("fp8", x, weights, ids, wts, "model", torch.bfloat16)
                args = (x, weights["w1"], weights["w2"], wts, ids, weights["w1_scale"], weights["w2_scale"])
                for alias, lib in libs:
                    row = {"kind": "check", "case": case, "x_scale": xs, "candidate": alias, "experts": experts}
                    try:
                        a = lib.fwd(*args, swiglu_limit=limit)
                        torch.cuda.synchronize()
                        b = lib.fwd(*args, swiglu_limit=limit)
                        torch.cuda.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            g = lib.fwd(*args, swiglu_limit=limit)
                        graph.replay()
                        torch.cuda.synchronize()
                        l2 = float((a.float() - ref.float()).norm() / ref.float().norm())
                        same, geq = bool(torch.equal(a, b)), bool(torch.equal(a, g))
                        ok = l2 == l2 and l2 <= spec.get("max_l2", 0.01) and same and geq
                        row.update(status="ok" if ok else "fail", l2=l2, same_bits=same, graph_equal=geq,
                                   notes="" if ok else f"L2 to the model math {l2:.4g} (limit {spec.get('max_l2', 0.01)}), "
                                                       f"same bits on a second call {same}, graph replay equals "
                                                       f"the eager call {geq}")
                        del graph
                    except Exception as e:  # noqa: BLE001 - a kernel that cannot run a case fails that case
                        row.update(status="error", notes=f"{type(e).__name__}: {e}"[:600])
                    emit(row)
        return

    rot = M.rotation(weights, int(spec.get("rotate", 16)))
    replays = int(spec.get("replays", 60))
    floor = M.Floor(spec["floor"]) if spec.get("floor") else None
    # The one-launch floor reads more bytes than w1 holds at 64 tokens: give it buffers of the whole layer's size.
    scratch = [torch.empty((M.E * sum(M.EXPERT_BYTES),), dtype=torch.uint8) for _ in rot] if floor else []
    for case in spec["cases"]:
        x, wts, ids, experts = M.make_case(T, case)

        def call_of(lib):
            return lambda i: lib.fwd(x, rot[i]["w1"], rot[i]["w2"], wts, ids, rot[i]["w1_scale"],
                                     rot[i]["w2_scale"], swiglu_limit=limit)

        if spec.get("warm") and libs:          # the first slot of a process reads slow: time one and discard it
            try:
                M.replay_stats(call_of(libs[0][1]), len(rot), replays=10, profile=False)
            except Exception:  # noqa: BLE001 - the timed pass below reports it
                pass
        for alias, lib in libs:
            row = {"kind": "time", "case": case, "candidate": alias, "experts": experts}
            try:
                us, lo, kernels = M.replay_stats(call_of(lib), len(rot), replays)
                row.update(status="ok", us=us, min_us=lo, kernels=kernels)
            except Exception as e:  # noqa: BLE001
                row.update(status="error", notes=f"{type(e).__name__}: {e}"[:600])
            emit(row)
        if floor is not None:
            b1, b2 = experts * M.EXPERT_BYTES[0], experts * M.EXPERT_BYTES[1]
            for name, key, nbytes in (("floor_k1", "w1", b1), ("floor_k2", "w2", b2), ("floor_all", None, b1 + b2)):
                bufs = scratch if key is None else [r[key] for r in rot]
                us, lo, _ = M.replay_stats(lambda i: floor.read(bufs[i], nbytes), len(rot), replays, profile=False)
                emit({"kind": "time", "case": case, "candidate": name, "status": "ok", "us": us, "min_us": lo,
                      "experts": experts, "bytes": nbytes})


if __name__ == "__main__":
    main()
