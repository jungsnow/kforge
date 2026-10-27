# Backlog

Changes that wait for a reason to touch the evaluator. Each one changes the evaluator hash, so every run that moves to
it needs one `kforge noise`. Batch them.

## Evaluator (node side)
- **Co-tenant start-up during a job goes unseen** (mi300-9, 2026-10-28). The gate reads busy % and free VRAM at job
  start and end only. A co-tenant server started during a `power` job (VRAM 59 -> 90 % on all 8 GPUs, GPUs 0-3 at
  100 %) and the baseline timed 14 % slow, yet the job reported `ok`. Fix: mark a job `contaminated` when the GPU's
  used VRAM (other processes) moves by more than a few GB between start and end, or sample it during the job.
- **Calibration from one job is luck-prone** (mv5244-a, 2026-10-28). A/A offsets of 1-2 % last a whole job, and a case's
  noise estimate swung 0.9-4.4 % between two calibrations. Option: run the A/A as two jobs and keep the larger estimate
  per case. The regress tolerance already has a floor at the target noise (087fe9c).
- **Long lines in `ops/mv5244/node_eval.py`** (style only).
- **An edge case with large |V|** for ops that store split partials in fp16 (`kv * 1e3`, a flat q): today's suite
  draws V from randn.

## Loop side
- Nothing pending.
