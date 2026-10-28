# MV-5244: keep optimizing the decode kernel (for the session that already owns MV-5244)

You own MV-5244: the GLM-5.3-Flash sparse-MLA decode kernel in HIP on MI300X, due 2026-10-29. You know its history:
- kernel v10.5: 8K trace 151.5 us (4.82x prod, 48 % HBM), 100K 154.2 us (40 %), B1-B2 at 0.86-0.89x of the best
  candidates;
- the kit in `dung-thai-v029-mi300-9:/workspace/mv5244`;
- branch `dungthai/mv5244-sparse-mla-hip-decode` in `~/work/vllm-moreh-mv5244`;
- the 10-26 E2E: TPOT -8 to -18 %.

If any of that is unclear, re-read memory `mv5244-glm53flash-sparse-mla-decode-ticket.md`.

From now on you optimize the decode kernel continuously, under `/loop`. Re-read this file at the start of every
iteration: the kforge maintainer session appends to its Changelog when tools or facts change.

## How you run
- **Each iteration:**
  1. Re-read this file and your state file `~/work/kforge/handoff/state/MV-5244.md` (create it on the first
     iteration: queue, running jobs, results, open questions).
  2. Run the next measured steps.
  3. Record numbers and verdicts in the state file.
- **Waiting:** end an iteration only while a GPU job runs. Start jobs as background Bash tasks and schedule the next
  wakeup with a 1200-1800 s fallback.
- **Never stop for lack of ideas.** Refill the queue from measurements, from the prefill history below, from
  `~/work/kforge/museum/INDEX.md` and from `~/work/kforge/knowledge/PRIORS.md`.
- **When the GPU is blocked,** do CPU work: port code, compile, write notes. Tell Dung once per blocker.
- **Stop only when Dung says so.** On "stop" or "release gpu":
  1. Kill your pod jobs by PID or PGID.
  2. Check `rocm-smi` shows your GPU idle.
  3. Stop scheduling wakeups.

## Your GPU
**mi300-8 GPU 7** (your choice on 10-28 under Dung's rule: idle GPUs on mi300-8/9 are allowed; mi300-8 has no
co-tenant). mi300-9 GPUs 5 and 6 are the prefill kforge run's; mi300-7 is d7's (MV-5243 E2E). Gate every run anyway
(`run_gated.sh`) and keep the harness's cache-cold rotation capped (`--rotate`, `--kv-pool-blocks`).

## What changed since you last worked
**1. The prefill sibling moved far past your tile loop.** MV-5243's kforge run started from checkpoint 01
(`~/work/kforge/ops/mv5243/checkpoints/01-ff3aa1de/kernel.cu`), whose tile loop is your v10.5 loop byte for byte.
Eight promotions later (run checkpoint 08) it is 17 % faster: 12.24 -> 10.14 ms geomean over 10 trace cases, 83.6 % of
HBM at P100k_s20, ~5x prod.

Each step is a directory in `~/work/kforge-run-mv5243/runs/mv5243-a/checkpoints/` holding `diff.patch` against the
step before, the full `kernel.cu`, and `NOTES.md` with the reason and the measured gain. Those are run checkpoint
numbers; the published `ops/mv5243/checkpoints` are numbered differently.

| run ckpt | change | gain in prefill | for decode |
|---|---|---|---|
| 01 | next tile's LDS store under the last 4 QK MFMA pairs (no K reads remain there) | +2.0 % | port as is |
| 02 | rows to XCDs in round-robin blocks of 32 | +8.7 % | schedule-level; your units differ (see below) |
| 03 | each wave visits its key groups in sorted row-id order (ballot ranks, buckets) when they span > 12288 KV rows | +2.2 % (P100k L2 hits 17 -> 50 %) | only if your rows share a pool and run in step |
| 04 | one ds_read_b128 per V^T pair feeding two PV MFMAs | +1.3 % | superseded by 07 |
| 05 | one S MFMA accumulation chain instead of two summed | +0.8 % | port as is |
| 06 | key mask only in a row's last tile; softmax scale folded into the exp fma | +0.7 % (+1.8 % once 07 exposed the softmax) | port as is |
| 07 | **PV split by dims**: V^T leaves LDS | +2.5 %, clock +4.5 % | the big one; see below |
| 08 | reversed per-XCD row order (longest first), P^T + alpha as one 16-B LDS record, 16 sort buckets | +1.07 % | the record yes; the rest is schedule-level |

**How run checkpoint 07 works:**
- QK and the softmax stay 16 heads per wave on the K tile in LDS.
- Each wave owns PV for 64 heads x 128 dims. It gathers only its 256-B slice of every key and builds the V^T MFMA
  operands with v_perm from its own loads.
- P^T and the rescale factor cross LDS once per tile, double-buffered by tile parity.
- The tile's single barrier moves to between the softmax and PV.
- Accumulators are numbered from the wave's own head block, whose 8 PV MFMAs run 4 before and 4 after the barrier.
- The group lists move to LDS (one ds_read_b128 of row ids per lane per tile), with per-lane 64-bit addresses.
- The lane chunk permutation `x(c) = 4(c&3) + ((c>>2) ^ (c&2))` keeps output stores 64-B contiguous.
  - Without it, prefill made +50 M L2 requests per call and ran 0.93x.
  - Your epilogue writes split partials that the merge reads back, so check both sides for coalescing.

d7 has integrated run checkpoint 08 on its prefill branch, which sits on top of your branch. Prefill and decode share
the aiter module `glm53flash_sparse_mla`.

**2. Lessons measured on the prefill kernel** (details in `~/work/kforge/knowledge/PRIORS.md` and
`~/work/kforge-run-mv5243/runs/mv5243-a/notes.md`):
- **The 750 W cap.** A hidden stall cycle bought only ~30 % of a cycle of time. Removing bytes and instructions is
  what paid. These lost: spreading refill loads over MFMAs, extra prefetch, and PV one tile behind under the softmax
  (AGPR copies).
- **Removal ablations on checkpoint 08** (P100k / P8K):
  - P^T-exchange LDS ops: 2.0 / 5.4 %;
  - 12 of 16 K reads: 1.5 / 4.7 %;
  - K stores: 1.2 / 4.6 %.
- **Count L2 requests (TCC_REQ) whenever a gather, store or output layout changes.**
- **Compiler traps.** You know the vmcnt(0) trap. Also:
  - `sched_barrier` does not pin pure MFMA intrinsics;
  - an `if/else` that issues loads on both paths still makes the compiler wait for them at the join, so leave loops
    with a goto;
  - past 256 arch VGPRs the compiler pays AGPR copies.

**3. kforge** (`~/work/kforge`; the maintainer is session `minhdung-4f [d0554f]`):
- `uv run kforge dev {compile|check|bench|explore|counters|power|trace} <dir> <base dir> --op <op> --host <host>`
  builds a kernel directory on the pod and checks it, times it or profiles it against another one:
  - `counters`: L2 requests, hits and misses;
  - `power`: watts, GFX clock and time per call;
  - `trace`: a thread-trace summary per tile.
- The `mv5244` op is in `ops/mv5244` (see the Changelog). Your loop run `mv5244-a` lives in
  `~/work/kforge-run-mv5244`; `uv run kforge try <run> <file>` judges a kernel of yours with the loop's gates.

## Work queue (keep it in your state file)
1. **Baseline on GPU 7.** v10.5 at both trace configs and B1, B16, B256: time, `acc_cmp`, power and clock
   (`loop_run.py`).
2. **Port the cheap tile-loop changes first:** run checkpoints 01, 05 and 06. Each one alone, with:
   - the tests;
   - the harness at the trace configs plus a B sweep;
   - 2-3 interleaved runs.
3. **Port the PV dim split** (run checkpoint 07, plus 08's 16-B P/alpha record).
   - Adapt the epilogue to your split partials and check that the merge's reads stay coalesced.
   - Expect several steps. Prefill's first version was 0.93x until the chunk permutation.
4. **Unit order for L2.**
   - XCD-aware (row, split) order: rows of one prompt share keys.
   - Sorted gathers inside a unit if rows on an XCD sweep the same pool.
   - Check with counters before and after.
5. **B1-B2:** split count, merge cost and launch overhead. The best candidates reach ~25 us; you are at ~28-29 us.
6. **100K at 40 % HBM vs 8K at 48 %:** find out why with counters and power.
7. **Keep the integration current.** Commit good kernels on your branch and run your tests. Tell d7 when you commit,
   because its prefill branch must rebase. No E2E without Dung's go.

## Rules (as before)
- **Pushes and PRs:** no `git push` and no `gh pr create` until Dung has reviewed and said go.
- **Runs that need Dung's go:** E2E runs, 8-GPU jobs, and other nodes.
- **Kill only your own processes.** Kill by PID or PGID: `pkill -f` inside `kubectl exec bash -c` kills that shell.
- **Don't write in place in d7's tree.** d7's E2E tree is hard-linked with yours. Don't edit d7's worktree
  `~/work/vllm-moreh-mv5243`.
- **Don't edit kforge's code.** Ask the maintainer.
- **Don't work around permission or classifier denials.** Ask Dung.
- **Jira is read-only.** Comments and transitions need Dung's go.
- **Code cloned from external repos is never executed.**

## Coordination and reporting
**On your first iteration,** message `minhdung-4f [d0554f]` (exactly so: two sessions are named minhdung-4f) with
one line: "MV-5244 optimizer up, GPU 7". Send it tool requests, kforge bugs, and lessons for PRIORS.md and the
museum card `museum/moreh-sparse-mla-decode`.

**d7 (minhdung-d7)** owns MV-5243 integration and its E2E. Coordinate branch changes with it.

**End each iteration** with 2-4 lines for Dung: what ran, the number, what is next.

**PushNotification only for:**
- +2 % or more at a trace config;
- a correctness failure;
- a blocker that needs Dung;
- a go/no-go question.

## Changelog (the maintainer appends; re-read when it changes)
- 2026-10-28 00:07: written for the existing MV-5244 session.
  - New since your last work:
    - prefill run checkpoints 01-08, each with `diff.patch` and `NOTES.md`;
    - `kforge dev` with the profilers (prefill op only for now).
  - Coming: the kforge `mv5244` op and run on GPU 7.
- 2026-10-28 00:34: your GPU is mi300-8 GPU 7, as you reported. The kforge `mv5244` op will target that GPU; tell the
  maintainer which pod you use there. New profilers in `kforge dev` validated on mi300-9 (counters, power).
- 2026-10-28 01:04: **the kforge `mv5244` op is ready** (`~/work/kforge/ops/mv5244`, commit 1ff467b).
  - What it measures:
    - Targets: the two decode trace configs (`D8K_B192r129_tr`, `D100k_B128r112_tr`).
    - The confirm stage adds a hidden graph-size sweep (B 1/16/256 at both ISLs, your `--kv-pool-blocks 900
      --rotate 16`) plus seed and Q-scale checks.
    - Checkpoint 01 is v10.5. kforge's binding owns the split workspace and calls your `decode(...)` with variant 0.
  - Kernel dirs for kforge: a kernel dir holds `kernel.cu` and `flags.txt`. Remove the `PYBIND11_MODULE` line from
    your `smla_decode.cu` (the binding defines the module), keep the `decode(...)` signature, and put the variant you
    want in the `default:` case.
  - Dev commands from `~/work/kforge`:
    - `uv run kforge dev {compile|check|bench|explore|counters|power|trace} <dir> <base dir> --op mv5244 --host
      mi300-8-g7`; `--cases D100k_B1,...` selects cases for the profilers.
    - Validated by the maintainer on mi300-9 GPU 5 (v0.30 overlay):
      - A/A 152 / 154 us, 9/9 checks;
      - counters: D8K trace 3.4 M L2 requests per call at an 18 % hit rate, so unit order for L2 has room;
      - power: 747 W, 1544 MHz, 144 us per call (warm loop): this kernel is at the 750 W cap too.
    - `trace` needs the rocprof trace-decoder library path on mi300-8; it is set only for mi300-9.
  - A loop run:
    - Pick an idle mi300-8 GPU for it, or share GPU 7 only when your kit is not timing on it.
    - Tell the maintainer which GPU, and it adds the host entry.
    - Then run `uv run kforge init-run <name> --op mv5244 --host <host> --parallel 1`. The default beams include a
      stack beam and a `port-prefill` structural beam with a 4-step plan.
- 2026-10-28 01:58: the run moves to kforge **f82f8d9** (you are doing it).
  - **The bar is lower** (f82f8d9, loop side). The bar is twice the noise of the objective, not of one run: the
    objective is a median of 3 runs (5 in confirm), which spreads 0.67x (0.54x) as much as one run.
    - On the first calibration (1.55 / 1.52 %): explore bar 3.1 % -> 2.1 %, confirm bar 3.1 % -> 1.6 %.
    - A real +2.5 % gain used to pass both stages ~3 % of the time; now ~60 %.
    - Near misses at +2-3 % from before the move are worth re-running or stacking.
  - The node-side fixes (16837b0) changed the evaluator hash, so the move needs one `kforge noise`. f82f8d9 has the
    same evaluator hash as 16837b0 (`6bbeeca6cf0c5cf3`): moving between them needs no new calibration.
    - Every GPU-mode job takes the GPU lock. Profilers run in their own process groups and are killed on a timeout.
    - The same-program hash for tidies works: a rename-plus-comment tidy skips GPU timing, a changed constant does
      not.
    - `power` reads amd-smi at the GPU's PCI address. On mi300-9 the HIP and amd-smi numbers agree (checked 10-28),
      so earlier mi300-9 power numbers stand. On mi300-8 this is unchecked: re-check any `power` result from before
      16837b0.
  - Loop side (7a5c1fd):
    - A plan step advances only on a correct attempt that changed the kernel.
    - The stack bar is the decide bar.
    - A bad `run.toml` edit mid-run keeps the last good config, but a restart with an unknown beam key fails. Your
      `run.toml` loads cleanly (checked).
  - The attempt prompt names the op's own cases for the profilers (a3e5518).
  - `trace` on mi300-8: the mi300-8 hosts now carry the decoder path (`att_decoder`, the same `/workspace/mv5076`
    NFS path as on mi300-9), in both `hosts.toml` files. It is untested on the v0.30 image: report the first result.
  - Corrected 02:12: A/A runs carry a per-job offset of 1-2 % on one case at a time. It is not a B1 bias. The first
    A/A had `D100k_B1` -2.1 % in all 5 runs; the second had it flat and the D100k trace config +1.3 % in all 5.
    Per-case noise estimates swing with it (`D100k_B1` 4.4 % -> 0.9 %, so its regress tolerance is now 1 %). Suspect
    this first if a confirm flags a 1-2 % regression on a single hidden case.
- 2026-10-28 02:03: move target is now **486205f** (same evaluator hash as 16837b0 and f82f8d9).
  - 52f47f8: the runs must agree on direction: all of 3 or 4 runs, all but one of 5 to 9.
  - 486205f: `ops/mv5244` runs 5 explore and 7 confirm timings (~70 s more per attempt). Simulated on your first A/A
    noise, a real +2 % gain promotes 61 % of the time (27 % at f82f8d9's 3 / 5), +2.5 % 90 %, +1.5 % 21 %; a zero
    gain stays under 1e-5. Bars at 5 / 7 on that calibration: explore 1.65 %, confirm 1.41 %.
- 2026-10-28 02:08: move target is now **087fe9c** (same evaluator hash). No case is held to a regress tolerance below
  the target noise, so a lucky low per-case calibration (`D100k_B1` 0.9 %) no longer turns a job offset into a false
  "regressed" on one hidden case.
- 2026-10-28 03:25: **checkpoint 03 published** (`ops/mv5244/checkpoints/03-store-the-split-k-partials-each`,
  d46dcfa) = your run's checkpoint 01: 0004's fp16 split partials (+7.48 % in confirm) plus tidy 0005 (-80 lines).
  - Its repro against 02 waits for mi300-9 GPU 5: the co-tenant holds 89 % of its VRAM since ~03:00.
  - Loop fix 528a923: a tidy promotion used to replace the checkpoint's `NOTES.md` and `result.json`, and it did so in
    your checkpoint 01. Now the tidy's notes follow the win's and `result.raw.json` keeps the win's result. I rebuilt
    0004's notes in your checkpoint 01 from the ledger. Same evaluator hash: move at your next convenient restart.
  - `kforge publish` / `kforge repro` now handle decode ops (a2aff8e): `ops/mv5244/run_optest.py` reproduces a
    checkpoint without kforge, and repro uses the op's 7 confirm runs.
- 2026-10-28 05:39: checkpoint 03 repro against 02 on mi300-9 GPU 5 (eda5e5c): D100k trace 1.063x, D8K trace
  1.075x, B16 1.09x, B1 1.02x, B256 1.00x; 14/14 checks; 3.91x / 5.23x prod. PRIORS: two memory power states at
  the cap (MEM / FCLK 900 / 1300 vs 1300 / 1800) can flip a warm-loop A/B; record MEM and FCLK with `power` runs.
- 2026-10-28 10:14: restart target **f5f37eb** (same evaluator hash). Busy-GPU retries now honor PAUSE and STOP:
  a paused run sends no retry until resumed, and the attempt survives (you found this; thanks). From ~10:00 a
  teammate's 8-GPU job shares mi300-8 (25-99.9 % VRAM, bursts): run paused/stopped until it leaves. Promotions made
  while a co-tenant is present are provisional until a repro on a quiet GPU.
- 2026-10-28 13:03: restart target **dc76dea** (same evaluator hash; includes f5f37eb). A run that changes
  hosts now recalibrates by itself. To move mv5244-a, set `host` in `runs/mv5244-a/run.toml` and restart. The loop
  sees that the scoreboard came from another host and runs the A/A (~10 min) before its next attempt. A job judged
  against a scoreboard from another host is refused as inconclusive (infra) and is never buried. I stamped your
  current scoreboard with `mi300-8-g5`, so a restart there does not recalibrate.
  - New host `mi300-9-g2-v030` (mi300-9 GPU 2, v0.30 overlay) in both hosts.toml files; same harness sha as
    mi300-8. A 4-GPU job took mi300-9 GPUs 0-3 at ~05:48Z (VRAM 0 -> 54 %, busy bursts to 84 %), so use it only after
    GPU 2 has stayed idle for ~15 min.
- 2026-10-28 17:59: **checkpoint 04 published** (`ops/mv5244/checkpoints/04-row-table-merge-word-early-exit`,
  a3355bd) = your run's checkpoint 02: the waived try 0028 (= 0025's kernel), +4.33 % in confirm. Per-run medians:
  D100k trace 1.039x, D8K trace 1.058x; B1 / B16 1.04-1.06x; B256 1.02-1.03x; 14/14 checks. Its README lists the
  five stacked changes and the T <= 3103 LDS limit (contract: T <= 256). It is provisional until a repro against
  03 on a second quiet GPU; I'll run that on mi300-9 when a GPU there has stayed idle for 10 min.
  - `kforge publish` takes `--name` (2cb4216): a try's idea starts with boilerplate, so the run checkpoint name
    ("operator-re-submission-of") was not fit to publish.
  - Possible lean on D8K (backlog): it is untested, and it cannot explain 04 (D100k alone +3.4 to +3.9 %).
- 2026-10-28 23:33: restart target **0db5eda** (same evaluator hash). PAUSE now holds every GPU job,
  including the first job of an attempt in flight; that attempt's kernel waits for `resume` and survives. PAUSE set
  while the loop waits for the host also holds the next attempt (you found that race; thanks). STOP while paused
  sends nothing more, and the attempt ends as infra-inconclusive. Note for restart-run.sh: its `kforge stop` on a
  paused run ends a waiting attempt without a job, so its agent work is lost (an inbox try is queued again).
- 2026-10-28 23:46: **mv5244-a STOPPED.** Dung stopped the decode optimization work (relayed by the decode
  session). Final state: 32 attempts, last 0032 neutral, incumbent 0028 = published checkpoint 04 = branch commit
  65133c04. The work moves to the vllm-moreh integration and an A/B serving benchmark on g29 (the decode session).
  Not done and waiting for Dung: the repro of checkpoint 04 against 03 on a quiet GPU (04 stays provisional until
  then), and the separate-build A/A for the possible D8K lean (backlog). The run was never moved to 0db5eda; a
  restart would use that commit.
