"""Edge-case correctness for MV-5243 candidates: inputs the production traces never produce. Runs in its own process:
    python node_edge.py spec.json      (cwd = the op-test's optests/ directory)

spec.json: {"optests": dir, "cand": [module name, .so], "inc": [module name, .so] or null}.
Prints one JSON list of checks on the last stdout line. Reference and tolerance are the op-test's own
(run_torch in fp32, check_close "attn_bf16", per-(row, head) cos diff); the incumbent's head cos diff is reported
next to the candidate's so the numerics gate can be relative.
"""
import importlib.util
import json
import sys

H, D = 64, 512
SCALE = 256 ** -0.5
COUNTS = [0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 1023, 1024, 1025,
          2047, 2048]

# name: (seed, key counts per row, pool rows, index pattern, q scale, dominant last key)
CASES = {
    "edge_counts": (1, COUNTS + [37, 700, 1500, 2048, 5, 0, 2048, 900, 64, 3, 2000, 16], 65536, "uniform", 1.0, False),
    "edge_duplicates": (2, [2048] * 8 + [700] * 3, 65536, "dups", 1.0, False),
    "edge_runs_of_4": (3, [2048] * 64 + [100] * 5, 300000, "runs4", 1.0, False),
    "edge_sharp_softmax": (4, [2048] * 16 + [33] * 3, 65536, "uniform", 16.0, False),
    "edge_dominant_last_key": (5, [2048] * 8 + [17] * 3, 65536, "uniform", 1.0, True),
    "edge_one_row": (6, [2048], 65536, "uniform", 1.0, False),
    "edge_three_rows": (7, [5, 2048, 0], 65536, "uniform", 1.0, False),
    "edge_pool_end": (8, [2048] * 9, (1 << 22) + 3, "pool_end", 1.0, False),   # byte offsets past 2^32
}


def load(name, so):
    spec = importlib.util.spec_from_file_location(name, so)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def indices(torch, g, n, rows, pattern):
    if pattern == "dups":
        return torch.randint(0, 64, (n,), generator=g)
    if pattern == "pool_end":
        return torch.randint(rows - 4096, rows, (n,), generator=g)
    if pattern == "runs4":
        starts = torch.randint(0, rows - 4, ((n + 3) // 4,), generator=g)
        return (starts[:, None] + torch.arange(4)[None, :]).flatten()[:n]
    return torch.randint(0, rows, (n,), generator=g)


def inputs(torch, seed, counts, rows, pattern, q_scale, dominant):
    g = torch.Generator().manual_seed(seed)
    T = len(counts)
    q = (torch.randn(T, H, D, generator=g) * q_scale).bfloat16().cuda()
    kv = torch.randn(rows, D, generator=torch.Generator(device="cuda").manual_seed(seed), device="cuda",
                     dtype=torch.bfloat16)
    idx = [indices(torch, g, n, rows, pattern) for n in counts]
    if dominant:                     # the last key of every row aligns with all heads of its query: its p is ~1
        for t, ix in enumerate(idx):
            if len(ix):
                kv[int(ix[-1])] = q[t].float().sum(0).bfloat16()
    indptr = torch.zeros(T + 1, dtype=torch.int64)
    indptr[1:] = torch.cumsum(torch.tensor(counts, dtype=torch.int64), 0)
    flat = torch.cat(idx) if sum(counts) else torch.zeros(0, dtype=torch.int64)
    return q, kv, flat.int().cuda(), indptr.int().cuda(), torch.tensor(counts)


def run_once(torch, mod, q, kv, idx, indptr):
    out = torch.full_like(q, float("nan"))          # poisoned: an unwritten row cannot pass
    mod.run(q, kv, idx, indptr, out, SCALE)
    torch.cuda.synchronize()
    return out


def check(torch, mod, ref, args, counts, check_close, head_metrics):
    outs = [run_once(torch, mod, *args) for _ in range(3)]
    valid = counts > 0
    o = outs[0]
    notes = []
    if not all(torch.equal(o, x) for x in outs[1:]):
        notes.append("outputs differ across identical calls (race?)")
    if bool((~valid).any()) and not bool((o[~valid.cuda()] == 0).all()):
        notes.append("rows with no keys are not exactly zero")
    hm = {"head_cos_diff_max": None}
    if bool(valid.any()):
        c = check_close(o[valid.cuda()], ref[valid.cuda()], "attn_bf16")
        hm = head_metrics(o[valid.cuda()], ref[valid.cuda()])
        if not c.passed:
            notes.append(c.note)
    return not notes, hm.get("head_cos_diff_max"), "; ".join(notes)


def main(path):
    spec = json.loads(open(path).read())
    sys.path.insert(0, spec["optests"])
    import torch
    from common.check import check_close
    from ops.test_sparse_mla import head_metrics, run_torch

    cand = load(*spec["cand"])
    inc = load(*spec["inc"]) if spec.get("inc") else None
    results = []
    for name, (seed, counts, rows, pattern, q_scale, dominant) in CASES.items():
        q, kv, idx, indptr, cnt = inputs(torch, seed, counts, rows, pattern, q_scale, dominant)
        ref = run_torch(q, kv, idx, indptr, SCALE)
        r = {"case": name, "set": "edge"}
        try:
            r["passed"], r["head_cos_diff_max"], r["note"] = check(torch, cand, ref, (q, kv, idx, indptr), cnt,
                                                                   check_close, head_metrics)
        except Exception as e:  # noqa: BLE001 - a HIP error in one case is a failed check, not a crash
            r.update(passed=False, head_cos_diff_max=None, note=f"{type(e).__name__}: {str(e)[:300]}")
        if inc is not None:
            try:
                r["inc_head_cos_diff_max"] = check(torch, inc, ref, (q, kv, idx, indptr), cnt, check_close,
                                                   head_metrics)[1]
            except Exception:  # noqa: BLE001
                r["inc_head_cos_diff_max"] = None
        results.append(r)
    print(json.dumps(results))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
