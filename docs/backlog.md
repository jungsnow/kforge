# Backlog

Changes that wait for a reason to touch the evaluator. Each one changes the evaluator hash, so every run that moves to
it needs one `kforge noise`. Batch them.

## Evaluator (node side)
- **Activity between the start and end checks goes unseen** (mi300-9, 2026-10-28). The gate reads busy % and free
  VRAM at job start and end, so a co-tenant still allocated or busy at the end is caught, but one that comes and goes
  inside the job is not. A `power` job at P8K reported `ok` with its baseline 14 % slow; the co-tenant's VRAM rise
  (59 -> 90 %, GPUs 0-3 at 100 %) was first seen at the next job's start. Fix: sample busy % and VRAM during the job
  (a thread in `kforge.node.job`) and mark the job `contaminated` on any foreign activity.
- **Our jobs can squeeze a co-tenant that is still growing** (mi300-8, 2026-10-28 ~10:00). A teammate's job swung
  between 25 % and 99.9 % VRAM on every GPU. The start gate admits us at >= 40 GB free, and then their allocation can
  fail against our 10-30 GB. Fix: admit a job only after foreign VRAM has held steady for a few minutes (a stability
  window), and stop retrying a GPU whose foreign VRAM keeps changing. Until then, pause runs on such a node.
  Seen again on mi300-9 GPUs 4-7 (2026-10-28 ~07:50Z): 0 % busy at 20 % VRAM, then 51 % within minutes, then 93 %
  VRAM and 100 % busy within two more minutes. The window has to be ~10 min to cover a job that is starting up.
- **False "contaminated" from our own tail** (mv5244-a 0010, mi300-8 GPU 5, 2026-10-28): busy 24 % at the end check
  with 0.1 % foreign VRAM, right after our subprocesses exited; the busy average still holds our last kernels. Once
  in ten decode attempts; each costs a retry (~5 min). Fix: wait ~2 s before the end check, or require foreign VRAM.
  Our VRAM lingers too: 0025's end check (mi300-8 GPU 5, 2026-10-28 ~09:20Z) read 18.6 % VRAM (~36 GB, about the
  job's own footprint) at 0 % busy, with nobody else on the node. So "foreign VRAM" must be measured after our
  memory is freed (poll until it drops), or per process. This matters for the in-job sampling fix above.
- **Calibration from one job is luck-prone** (mv5244-a, 2026-10-28). A/A offsets of 1-2 % last a whole job, and a case's
  noise estimate swung 0.9-4.4 % between two calibrations. Option: run the A/A as two jobs and keep the larger estimate
  per case. The regress tolerance already has a floor at the target noise (087fe9c).
- **`power` should report MEM and FCLK next to GFX** (2026-10-28): the SMU runs MEM / FCLK at 900 / 1300 or
  1300 / 1800 MHz per workload, and that state flipped a P100k A/B (PRIORS, "Two memory power states at the cap").
  `_smi` already parses `amd-smi metric --clock`; add the `MEM_0` and `FCLK_0` lines and print them per kernel.
- **A possible candidate-slot lean on D8K** (mv5244-a, 2026-10-28): over 15 explore jobs the candidate measured
  +0.85 % per run on D8K_B192r129_tr (14 of 15 positive, including the tidy 0005 and neutral attempts) and
  +0.41 % on D100k, the same in either run order. The A/A calibration (one binary loaded as both sides) shows none.
  Untested: an A/A with a separate build of identical source (scratchpad `aa-distinct`: ckpt 03 plus a comment).
  If it shows the lean, look at what differs only between distinct binaries: `warm=inc` loads the incumbent's
  .so, so WARM and INC share one dlopen'd module while CAND has its own.
- **Long lines in `ops/mv5244/node_eval.py`** (style only).
- **An edge case with large |V|** for ops that store split partials in fp16 (`kv * 1e3`, a flat q): today's suite
  draws V from randn.

## Loop side
- Nothing pending.
