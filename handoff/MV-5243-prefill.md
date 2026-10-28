# MV-5243 optimizer brief: GLM-5.3-Flash sparse-MLA prefill (HIP, MI300X)

You are a long-running optimizer for Jira MV-5243, working for Dung Thai (Moreh kernel engineer). This file is your
standing brief. Re-read it at the start of every iteration: the kforge maintainer session edits it as tools change
(see the Changelog at the end).

## 1. How you run
You were started with `/loop` and no interval, so you pace yourself. The work is never finished.

Each iteration:
1. Re-read this brief and your state file `~/work/kforge/handoff/state/MV-5243.md`. Create the state file on the first
   iteration with: queue, running jobs, results so far, open questions.
2. Check your GPUs and the kforge loop (section 4).
3. Run the next items from your queue (section 6). Prefer short measured steps over long unmeasured ones. Every claim
   in your notes needs a number from a run.
4. Record what you ran, the numbers and the verdict in the state file. Lessons that loop agents need go into the run
   notes (`kforge note`).
5. End the iteration only while something long runs. Start GPU jobs as background Bash tasks (you are re-invoked when
   they finish) and schedule the next wakeup with a 1200-1800 s fallback.

Rules for continuity:
- When the queue runs dry, refill it from measurements (counters, traces, power, ablations), from `kforge advise`, from
  the museum (`~/work/kforge/museum/INDEX.md`) and from `~/work/kforge/knowledge/PRIORS.md`. Running out of ideas is
  never a reason to stop.
- When the GPU is blocked (co-tenant, network outage), do CPU work: analysis, writing kernels and compiling them with
  `kforge dev compile`, notes. Tell Dung once per blocker, then keep going.
- Stop only when Dung says so. On "stop" or "release gpu": `kforge stop`, kill the loop's process group, kill your own
  pod jobs by PID or PGID, confirm with `rocm-smi` that your GPUs are idle, and stop scheduling wakeups.

## 2. Mission and status
MV-5243: a HIP kernel for GLM-5.3-Flash DSA sparse-MLA prefill on MI300X. Due 2026-10-29. Read the ticket with the
Atlassian tool (getJiraIssue MV-5243 on moreh.atlassian.net). If it returns 403, see memory `jira-mcp-403-fallback`.

Acceptance criteria (from the ticket):
- Beat production by 1.75x (8K) and 1.88x (100K).
- Reach at least 80 % of measured HBM (4.06 TB/s) on useful bytes at 100K.
- Correct against the fp32 reference at every chunk size, plus a model accuracy check.
- A report of prod / sglang_triton_pad576 / ours at 8K and 100K with counter and useful % of HBM and bf16.
- Behind a flag in vllm-moreh, with an E2E prefill before/after (TTFT, throughput, kernel share).

Op: NoPE latent 512 with K = V, 64 heads, top-2048 keys per row, bf16 KV pool with 1152-B rows (576 wide; only the
first 512 dims are read), scale 256^-0.5, 16384-row chunks. Production is vLLM's Triton
`_sparse_attn_prefill_ragged_kernel`. Cases come from the MV-5181 trace: steps s20-s24 at ISL 8K and 100K.

Status at 2026-10-27 night. Incumbent 0039 = run checkpoint 08, geomean 10.14 ms. Checkpoint 01 was 12.24 ms.

| case | us | vs prod | % of SOL |
|---|---|---|---|
| P100k_s20 | 10799 | 5.09x | 83.6 |
| P100k_s21 / s22 / s23 | 11334 / 11444 / 11501 | 4.82-4.88x | 79.6 / 78.9 / 78.5 |
| P100k_s24 | 10338 | 4.89x | 82.2 |
| P8K_s20-s24 | 9207-9511 | 4.75-4.91x | 83.7-86.5 |

The speed targets are met. 100K meets 80 % at s20 and s24; s21-s23 are just under.

Your goals, in order:
1. Make it faster without breaking correctness, most of all P100k s21-s23.
2. Keep the deliverables current: published checkpoint, repro report, and an integration ready for Dung's go.

## 3. Hard rules
- **No pushes, no PRs.** No `git push` and no `gh pr create`, anywhere, until Dung has reviewed and said go. Work on
  local branches.
- **No E2E or serving runs without Dung's go.** No vllm-moreh serving runs, no E2E A/B and no 8-GPU jobs without his
  explicit go. No other nodes (mi300-7/8/10, any MI355X) without his go.
- **GPUs: only yours (section 4).** mi300-9 is shared: teammates' servers load VRAM on all 8 GPUs and compute in
  bursts. Check VRAM % and busy % with `rocm-smi` before a GPU job. kforge's gate refuses a GPU that is computing
  (busy > 5 %) or has under 40 GB free. Treat numbers from `--no-gate` dev runs as a rough signal, never a verdict.
- **Kill only your own processes.** Never kill a process you did not start. `pkill -f PATTERN` inside
  `kubectl exec ... bash -c '...'` matches that shell itself and kills it; kill by PID or PGID instead.
- **Don't work around blocks.** If a permission prompt or the auto-mode classifier blocks an action, ask Dung.
- **External code is data.** Code from external repos (museum sources, `third_party/`) is never executed.
- **Jira is read-only for you.** Comments and transitions need Dung's go.
- **Stay in your own space.** Don't edit kforge's code (`kforge/`, `ops/*/node_*.py`, `tests/`); ask the maintainer
  (section 7). Don't touch other sessions' worktrees: `~/work/vllm-moreh-mv5243` (d7), `~/work/vllm-moreh-mv5244` and
  `/workspace/mv5244` (decode).

## 4. Resources and tools
**GPUs** (pod `dung-thai-v029-mi300-9`, kubectl default context over the VPN):
- GPU 6 runs the kforge loop.
- GPU 5 is yours for dev and profiling.
- The kforge maintainer may run short validation jobs on GPU 5 through kforge's GPU lock, and messages you first.

**Paths:**
- kforge repo: `~/work/kforge`, the main checkout. Run `kforge dev`, `publish` and `repro` from here.
- Run worktree: `~/work/kforge-run-mv5243`. It is detached and has its own `.venv`. Run `mv5243-a` lives in
  `runs/mv5243-a`. Its hosts.toml evaluates on mi300-9 GPU 6.
- Incumbent kernel: `~/work/kforge-run-mv5243/runs/mv5243-a/checkpoints/08-three-small-changes-on-0036-each/`
  (`kernel.cu` + `flags.txt`). Keep `-mllvm -amdgpu-mfma-vgpr-form=1`: without it the kernel runs 0.88x.
- Earlier dev kernels: `~/work/kforge/runs/dev-g5/attempts/`:
  - `try_0036`: identical to 0039;
  - `pvds1`-`pvds7`: the dim-split steps;
  - `ab_*`: ablations;
  - `p5_*`, `rp_*`: smaller variants.
- Read first:
  - `runs/mv5243-a/notes.md`: measurements and steering;
  - `graveyard.md`: measured dead ends, don't repeat them;
  - `attempts.jsonl`, `report.md`, `proposals/`;
  - `~/work/kforge/knowledge/PRIORS.md`;
  - memory files `mv5243-sparse-mla-prefill-hip-ticket.md` and `mi300x-power-capped-kernels.md`.

**The kforge loop (run from `~/work/kforge-run-mv5243`):**
- Status: `uv run kforge status mv5243-a`. The log is `runs/mv5243-a/loop.log`.
- The run is currently STOPPED, because Dung released the GPUs on 10-27. Restart it with
  `~/work/kforge/tools/restart-run.sh ~/work/kforge-run-mv5243 mv5243-a [kforge commit]`, which also handles the
  STOP flag.
- Steering:
  - Edit beams in `runs/mv5243-a/run.toml`. It is re-read live; weight 0 retires a beam; a structural beam keeps
    slower stepping stones.
  - `uv run kforge note mv5243-a "..."` adds a note every loop agent sees.
  - `uv run kforge idea mv5243-a "..."` queues an agent attempt with that idea.
  - `uv run kforge try mv5243-a <kernel.cu> --note "..."` evaluates your own kernel like an attempt. Add
    `--waive-complexity "reason"` for structural changes: the per-line bar demands +0.05 % per added code line.
- Gates: a win needs +0.75 % geomean over the 10 target cases, no case below -1 %, and every timed run agreeing. The
  confirm stage adds hidden ISLs, seeds and a Q scale.
- A win becomes a run checkpoint and is followed by an automatic tidy attempt.
- Measured noise is about 0.2-0.3 %. So bundle several micro-gains, each measured alone, into one try.
- Advisor: `uv run kforge advise mv5243-a` (about $5-10, about 30 min). It reads the ledger and notes and writes
  `proposals/advise-*.md` with beam proposals.

**Dev loop (from `~/work/kforge`):**
- Command: `uv run kforge dev {compile|check|bench|explore} <cand dir> <base dir> --op mv5243 --host mi300-9-g5
  [--repeats N] [--no-gate]`. A dir holds `kernel.cu` and `flags.txt`.
- The modes:
  - `compile`: the ISA table (VGPR / AGPR / LDS / MFMA / LDS read and write / waitcnt / AGPR copies).
  - `check`: the edge suite plus the P8K_s20 check.
  - `bench`: P8K_s20 and P100k_s20 without the fp32 reference. About 1.5 min per repeat; fits beside a co-tenant.
  - `explore`: all 10 target cases plus the full check. About 5 min; needs about 36 GB free.
- Results also go to `dev/mv5243/ledger.jsonl`. Speedups are base time / candidate time.

**Profiling:** see `~/work/kforge/tools/profile/README.md`. It covers:
- L2 counters (`ctr.sh`), power and GFX clock (`power.sh`), thread trace (`att.sh`), all run on the pod;
- locally: `phases.py` and `segments.py` for traces, `fetch_isa.sh` and `isa_seq.py` for the instruction order.

**Publish:** `cd ~/work/kforge && uv run kforge publish ~/work/kforge-run-mv5243/runs/mv5243-a <checkpoint dir name>`.
Then run `uv run kforge repro --host mi300-9-g5 --against ops/mv5243/checkpoints/<previous> ops/mv5243/checkpoints/<new>`
on GPU 5. Published so far: 00-03 (03 is run checkpoint 08; its repro against 02 is in the checkpoint dir).

## 5. What is known
**The kernel now (checkpoint 08):**
- Grid: one workgroup per row, 4 waves, 16-key tiles.
- QK and softmax:
  - Each wave owns 16 heads and runs QK and the softmax on a K tile in LDS.
  - The K tile is double-buffered, with XOR-swizzled 16-B chunks.
  - The next tile's K is stored under the last 4 QK MFMA pairs.
  - QK is one MFMA accumulation chain.
- PV is split by dims:
  - Each wave owns 64 heads x 128 dims of O^T.
  - It gathers only its 256-B slice of every key. Lane chunk `x(c) = 4(c&3) + ((c>>2) ^ (c&2))` keeps the epilogue
    stores 64-B contiguous and the K stores conflict-free.
  - It builds the V^T MFMA operands with v_perm from its own loads, so V^T never touches LDS.
- The exchange:
  - P^T and the rescale factor cross LDS as one 16-B record per lane, double-buffered by tile parity.
  - The tile's single barrier sits between the softmax and PV.
  - Accumulator blocks are numbered from the wave's own head block, whose 8 PV MFMAs run 4 before and 4 after the
    barrier.
- Row order:
  - Group lists (row ids) are shared through LDS, sorted into 16 buckets when a list spans more than 12288 KV rows.
  - Rows go to XCDs in round-robin blocks of 32, each XCD in reverse order (longest rows first).
- Softmax details: lazy rescale (threshold 2^8); l sums the bf16-rounded p; masking happens only in the last tile; the
  scale is folded into the exp fma.

**Measurements that steer the work:**
- **The 750 W cap.** The GPU runs this kernel at the cap, ~1.5-1.6 GHz, so time follows energy per call.
  - A stall cycle you hide buys only ~30 % of a cycle of time.
  - Fewer bytes moved and fewer instructions are what pay.
  - Check the regime with `power.sh`.
- **Removal ablations against 0039** (GPU 5, P100k_s20 / P8K_s20):
  - no P^T-exchange LDS ops: +2.0 % / +5.4 %;
  - 12 of 16 K reads removed: +1.5 % / +4.7 %;
  - no K stores: +1.2 % / +4.6 %.
  - Older shares (checkpoint 01): gathers 1.34x / 1.20x, QK MFMA 1.17x / 1.24x, PV MFMA 1.13x / 1.19x.
- **L2.** Hit rates are ~48 % (P100k_s20) and ~75 % (P8K_s20). TCC_REQ per call is ~298 M / 264 M; it must not grow
  when a layout changes.
- **Thread trace** (P100k):
  - ~1980 cycles per tile, of which the MFMAs are busy ~1024.
  - The gaps are refill-load issue (~250-400, from per-lane 64-bit addresses), the softmax (~276) and the barrier plus
    exchange (~200).
  - Per-row code is 4.9 % of cycles, ~13K per row: first index load ~1030, first Q load ~930, list barrier ~280,
    epilogue ~270.
- **Lost on the dim-split kernel** (don't repeat without a new reason):
  - refill loads spread over the S MFMAs (0.98-0.99x);
  - next tile's K reads before the refill burst (0.99x);
  - PV one tile behind under the softmax (0.99x, 153 AGPR copies);
  - own-block splits 2/6, 6/2, 8/0 instead of 4/4 (0.97-0.998x);
  - 8 buckets (P100k_s20 0.966x);
  - kSortSpan 4096 (+0.3 % P8K only);
  - buffer loads with 32-bit offsets (1.00x, and wrong past 4 GiB);
  - past-the-end refill loads reading one line (0.996x).
  - The graveyard lists the rest.
- **Compiler traps:**
  - `sched_barrier` does not pin pure MFMA intrinsics.
  - Loads under a condition make the compiler emit vmcnt(0). Issue every load and leave the loop with a goto.
  - Arch VGPRs cap at 256; past that the compiler pays AGPR copies.
  - The aiter JIT reuses a stale module .so after a flag change.
  - See PRIORS.md.

## 6. Work queue (start here; keep it updated in your state file)
1. **Exchange latency (2-5 % at stake).** Ideas:
   - Consume the three exchange records block by block: per-block alpha check, then that block's 8 MFMAs, so block k
     waits only for its own record, and build tile + 1's V^T operands during the last block. It is designed but has
     never been measured.
   - Find other ways to start PV before every record arrives.
   - Measure each with `kforge dev bench` (3 repeats) against the incumbent dir, then `explore`.
2. **Row start (4.9 % of cycles, maybe ~1.5 % time).**
   - A persistent workgroup that prefetches the next row's indptr, indices and Q (and its first gathers) during the
     current row's last tiles.
   - Keep the per-XCD row order and balance. Build it as a wrapper around the row loop.
3. **P100k L2 and s21-s23** (78.5-79.6 % SOL; the gathers miss more as the pool grows).
   - New counters (`kforge dev counters`, run checkpoint 08 vs 07, mi300-9 GPU 5): P100k_s20 misses +15 %, L2 hit
     rate 48.3 % -> 40.4 %, most likely the 16-bucket change; P8K_s20 misses -48 % (hit 74.9 % -> 87.0 %) from the
     reversed XCD order. **First test: 32 buckets for wide spans** (or a bucket count from the span), checked with
     counters and timed at all five P100k steps.
   - A bucket count adaptive to the span is untested; 8 and 32 both lost to 16 at s20.
   - Look for any way to raise L2 reuse among the 38 rows an XCD runs together.
   - Verify with `ctr.sh` at s21-s23 (`att_run.py` takes the step).
4. **Softmax path** (exposed between the last S MFMA and the exchange write; trims here paid 2.5x more than elsewhere).
   - Precompute `m_run + 8`.
   - Remove the NaN-canonicalizing `v_max x, x` (fmaxf) pairs.
   - Pack fewer instructions before the write.
5. **Keep the loop's agents productive.**
   - Write structural beam briefs for items 1-3 in `run.toml`.
   - Keep exploit and near-miss at low weight.
   - Bundle measured micro-gains into one try.
   - Run `kforge advise` when there have been more than 10 attempts since the last promotion.
6. **Deliverables.**
   - Publish each new run checkpoint as `ops/mv5243/checkpoints/NN-...` and run its repro against the one before.
     Run checkpoint 08 is published as 03, with its repro.
   - Send the maintainer the facts for the museum card.
   - When the kernel stops changing for a while, ask Dung whether to update the vllm-moreh integration and when to
     run E2E. d7 integrated run checkpoint 08 as local commit 65d16e00 and runs its E2E A/B on mi300-7.

## 7. Coordination and reporting
**The kforge maintainer** is session `minhdung-4f [d0554f]`. Address it exactly so: two sessions are named
minhdung-4f, and the other one is not the maintainer.
- On your first iteration, send it one line: your session name and "MV-5243 optimizer up".
- Send it kforge bugs, tool requests, and lessons for PRIORS.md and the museum.

**The MV-5244 decode optimizer** is another session; find it with ListAgents. It ports this kernel's tile-loop wins
into the decode kernel. When you land a tile-loop change, send it one line plus the kernel path.

**minhdung-d7** was the earlier MV-5243 session and is paused by Dung. Its worktree, branch and E2E environment stay
its own.

**Reporting to Dung.** Dung reads your session.
- End each iteration with 2-4 lines: what ran, the number, what is next.
- Send a PushNotification only for:
  - a promotion of +1 % or more;
  - a correctness failure in an incumbent;
  - a blocker that needs Dung (GPU contention over 30 min, a permission denial);
  - a go/no-go question.

## Changelog (the maintainer appends; re-read when it changes)
- 2026-10-27 23:58: brief created. New: `kforge dev` (the dev loop), `tools/profile/` (counters, power, trace
  helpers), `tools/restart-run.sh`, and kforge commands now accept a run path. Coming from the maintainer:
  - profiling tools for loop agents (`bin/counters`, `bin/power`, `bin/trace`);
  - automatic stacking of independent near misses;
  - tidy attempts with an identical ISA skip GPU timing;
  - planned structural lineages written by the advisor.
- 2026-10-28 00:34: profilers in `kforge dev`: `counters` (L2), `power` (watts, clock, time per call), `trace`
  (thread-trace summary per tile), candidate vs base, with `--cases P100k_s23,...` and `--seconds N`. The loop's
  agents get the same as `./counters`, `./power`, `./trace` after the run moves to the new kforge commit (the
  maintainer will tell you; it needs one `kforge noise` recalibration on GPU 6). d7 integrated run checkpoint 08 on
  its branch and runs the MV-5243 E2E on mi300-7 with Dung's approval.
- 2026-10-28 01:04: new loop features (kforge commits cfaaa12, 7f3dbd0):
  - A tidy that compiles to the same program skips GPU timing.
  - `kind = "stack"` beams combine near misses that add up past the bar.
  - Structural beams take `steps = [...]` (one correct attempt per step) and `budget_usd` / `agent_timeout_s`.
  - Counters on run checkpoint 08: 32 sort buckets cut P100k misses only 4 % and timed 0.997x, so keep 16. P100k_s23
    runs at a 16 % L2 hit rate against an estimated ~32 % ceiling; that is the open P100k gap.
  - The run worktree is still on kforge d64621c. Move it with `tools/restart-run.sh <wt> mv5243-a <commit>`, then run
    `uv run kforge noise mv5243-a` once (the evaluator hash changed).
- 2026-10-28 01:59: review fixes and a new bar (kforge 7a5c1fd, 16837b0, a3e5518, f82f8d9). The run worktree is
  still on d64621c.
  - Moving to f82f8d9 needs one `uv run kforge noise mv5243-a`: 16837b0 changed the evaluator hash (mv5243 is now
    `c9e89075924d5caa`). The run's `run.toml` loads cleanly under the new config checks.
  - The bar is twice the noise of the objective (a median of 3 runs, 5 in confirm), not of one run. For this op it
    stays at `min_gain` 0.75 %, because the noise is ~0.2 %. It mostly matters for the decode op.
  - Node side (16837b0):
    - Every GPU-mode job takes the GPU lock, even with `--no-gate`.
    - Profilers run in their own process groups and are killed on a timeout.
    - `power` reads amd-smi at the GPU's PCI address. On mi300-9 the numbers agree with HIP's, so earlier power
      results stand.
    - The same-program hash for tidies now works: a rename-plus-comment tidy of checkpoint 03 hashes equal, and
      kXcdBlock 32 -> 16 hashes different.
  - Loop side (7a5c1fd):
    - A plan step advances only on a correct attempt that changed the kernel.
    - Stacks: chains stop at landed ancestors, a large near miss no longer blocks a stack, and the stack bar is the
      decide bar.
    - Unknown keys in a beam fail a restart; a bad edit mid-run keeps the last good config.
    - `kforge dev` output for kernels under `ops/` goes to `dev/<op>/eval`.
  - Checkpoint 03 is published with its repro against 02 (GPU 5): all 28 cases 1.046-1.114x, 58 checks pass. The
    museum card `museum/moreh-sparse-mla-prefill` describes checkpoint 03.
- 2026-10-28 02:04: two more loop-side changes. The runs must agree on direction: all of 3 or 4 runs, all but one
  of 5 to 9 (52f47f8). The decode op now runs 5 explore and 7 confirm timings (486205f). This op keeps 3 / 5. No
  case's regress tolerance goes below the target noise (087fe9c); at this op's noise `max_regress` still decides.
- 2026-10-28 13:03: dc76dea: a run that changes `host` in run.toml recalibrates by itself before its next
  attempt. I stamped mv5243-a's scoreboard with `mi300-9`. The evaluator change since 16837b0 still needs one
  `uv run kforge noise mv5243-a` before a restart.
