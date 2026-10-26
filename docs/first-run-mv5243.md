# First MV-5243 run on a GPU

Nothing in kforge has touched a GPU yet. Run these steps in order and stop at the first surprise. Every GPU step
refuses to start unless its GPU is idle, and holds a lock while it runs.

## Before you start

1. **`hosts.toml`.** Check the `mi300-9` entry.
   - `target` is the pod. `gpu` is the HIP index; GPU 7 is the one the MV-5243/5244 sessions used.
   - `env` is the script that puts torch and aiter on the path (`/workspace/mv5243/vm_env.sh`).
   - `ops.mv5243.optests` points at a directory holding `ops/test_sparse_mla.py` and `common/`.
2. **The GPU is free:** `kubectl exec <pod> -- rocm-smi --showuse --showmemuse`.
3. **Nobody else is on that GPU.** The MV-5243 GPU work so far belongs to session minhdung-d7; check `ListAgents`
   or ask before you take GPU 7.

## Steps

| # | Command | Takes | Expect |
|---|---|---|---|
| 1 | `uv run kforge sync mi300-9 --op mv5243` | 1 min | `mv5243: evaluator <sha> (local <sha>) OK` |
| 2 | `uv run kforge selftest mv5243 --host mi300-9` | 30-45 min | six PASS rows (see below) |
| 3 | `uv run kforge harvest mv5243 --host mi300-9` | 30-60 min | `ops/mv5243/bakeoff/<date>-mi300-9/leaderboard.md` |
| 4 | `uv run kforge init-run mv5243-a --op mv5243 --host mi300-9` | - | edit `runs/mv5243-a/run.toml`: beams, model, `budget_usd`, `parallel` |
| 5 | `uv run kforge run mv5243-a` | until stopped | an A/A calibration first (~10 min), then attempts |

**Step 2, the selftest, is the gate.** Do not start a run until every mutant gets its expected verdict:

| Mutant | Expected verdict | If it gets something else |
|---|---|---|
| `identical` | neutral | Noise beats the bar: raise `repeats` or check the clocks. |
| `scale_1pct` | check_fail | The per-(row, head) numerics gate is not working. |
| `drop_last_tile` | check_fail | The checks miss lost keys. |
| `unwritten_empty_rows` | check_fail | The edge suite is not running. |
| `foreign_kernel` | invalid | The kernel identity check is not running. |
| `slow` | regress | The timing cannot see a regression. |

**Step 3, the bake-off,** should roughly match MV-5181 and the d7 numbers:
- production: 1.00x;
- `sglang_triton_pad576`: about 1.7-1.9x;
- `kforge_ckpt00` (e04f7d91): about 3.3-3.6x.

The two aiter-main variants are new. If one of them shows "adapter failed", run `kforge scout mv5243` or fix
`ops/mv5243/adapters/aiter_sparse_prefill.py`.

## While it runs

```bash
uv run kforge status mv5243-a          # scoreboard (incl. % of speed of light), verdicts, recent attempts
tail -f runs/mv5243-a/loop.log
uv run kforge idea mv5243-a "..."      # your idea is the next attempt
uv run kforge pause mv5243-a           # or stop
```

What to read first:
- The A/A noise in `loop.log`. It should be under 1-2 % per case.
- The first `TASK.md` (`runs/mv5243-a/attempts/0001/TASK.md`). Is the context what you would give a colleague?
- The first verdicts. Many `inconclusive` results mean host or transport trouble, not kernel trouble.

## Cost

- **Agent:** $1-5 per attempt on Opus at effort high (the toy op cost about $0.23 per attempt on Sonnet at
  medium).
- **GPU:** about 5 minutes per explore stage. About 15-20 minutes per confirm stage, which only winners get.
