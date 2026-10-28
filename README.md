# kforge

An agent loop that makes AMD CDNA3 / CDNA4 kernels faster. An agent proposes one change at a time. Code measures
it with the team's own op-test harness on a GPU host and decides what to keep. A person steers by choosing
directions and adding ideas while the run is going.

The first op is **MV-5243**, GLM-5.3-Flash sparse MLA prefill in HIP on MI300X. It starts from vllm-moreh
`e04f7d91`.

`docs/design.md` has the design, including the table of what we took from Proteus, autoresearch, the two GPU MODE
write-ups, GEAK and FlyDSL, and how kforge applies each lesson.

## What a run gives you

| You asked for | Where it is |
|---|---|
| Minimal, readable kernel checkpoints | `runs/<run>/checkpoints/NN-*/`, each followed by a readability (tidy) pass; `kforge publish` copies one into `ops/<op>/checkpoints/` with a README, `diff.patch` and `repro.sh` |
| Logs of what failed and what worked | `runs/<run>/attempts.jsonl`, `results.tsv`, `graveyard.md`, `report.md`; every attempt directory keeps its TASK.md, diff, agent transcript and raw results |
| Scripts that reproduce perf and validity against the reference | `kforge repro <checkpoint> --host H`, and `ops/mv5243/run_optest.py`, which runs without kforge |
| Vendor kernels across versions and variants, to pick the baseline | `ops/<op>/vendors.toml` → `kforge harvest`; `kforge scout` proposes more |
| Steering mid-run: prompts, ideas, proposed changes | `kforge idea`, `note`, `try`, `pause`, `resume`, `stop`; edits to `run.toml` take effect at the next attempt |
| A museum of optimized kernels with their techniques | `museum/` (13 exhibits: aiter, ATOM, FlyDSL, GEAK/SGLang, HipKittens and our own); `knowledge/` (priors, lessons, pinned GEAK v4.2 and FlyDSL corpora) |

## How it works

```
 Mac: loop + claude -p                                 GPU pod: kforge.node (frozen evaluator)
 scheduler → beam → attempt dir → agent edits ──push──► idle gate → lock → sha-keyed build → ISA table
 decide (code) ← result.json  ◄──────────fetch──────── edge suite → team harness (A/B, R runs) → checks
```

1. **One attempt.** Each attempt is one fresh, sandboxed `claude -p` call. It can edit `kernel.cu` (and
   allowlisted flags in `flags.txt`), run `./compile` (the ISA table next to the parent's) and `./check` (small
   correctness cases), and read the museum and the knowledge base. It cannot time anything and cannot reach the
   evaluator.
2. **Explore stage.** The evaluator times the candidate against the current incumbent in the same harness process,
   alternating the order over several runs.
3. **Decision, in code.**
   - Gains are judged per case, against a noise bar from an A/A calibration.
   - No case may regress, and numerics may not regress.
   - Every added line raises the bar; removing code at equal speed wins.
   - Correct near-misses become parents for later attempts.
4. **Promotion.** A winner needs a confirm stage first: hidden cases, seeds and a sharper softmax that agents never
   see, plus more repeats. After promotion, a tidy pass makes the kernel readable without changing what it does.
5. **Beams.** Several directions at once: exploit, near-miss, structural directions and human ideas. Code schedules
   them; you choose them.

## Quick start

```bash
uv sync                                              # Python >= 3.11; no runtime dependencies
cp hosts.toml.example hosts.toml                     # then edit: pod, workdir, env script, GPU, optests path
uv run kforge sync mi300-9 --op mv5243               # push the evaluator snapshot, compare evaluator hashes
uv run kforge selftest mv5243 --host mi300-9         # the evaluator must catch every known-bad mutant
uv run kforge harvest mv5243 --host mi300-9          # vendor bake-off → ops/mv5243/bakeoff/<date>/leaderboard.md
uv run kforge init-run mv5243-a --op mv5243 --host mi300-9
uv run kforge run mv5243-a                           # A/A calibration first, then attempts until stopped
```

Every GPU step waits until its GPU is idle (VRAM ≤ 2 %, busy ≤ 5 %) and holds a lock while it runs. It never
touches other people's jobs. Ask before using MI355X nodes: permission is per window and per node.

**Without a GPU**, the CPU toy op runs the same loop on your Mac:

```bash
uv run kforge init-run toy --op toy_softmax --host local --model sonnet --effort medium --budget 1
uv run kforge run toy --attempts 3 && uv run kforge status toy
```

## Steering a run

```bash
kforge status RUN                      # scoreboard (incl. % of speed of light), verdict counts, recent attempts
kforge idea RUN "try 32x32x8 MFMA with 32 heads per wave"     # next attempt implements it
kforge note RUN "100K matters more than 8K this week"         # every later prompt shows it
kforge try RUN ~/my_kernel.cu --note "hand-tuned ring"       # measured like an attempt, no agent
kforge try RUN k.cu --waive-complexity "why it is worth it"  # same, without the per-line bar (logged)
kforge pause RUN | resume RUN | stop RUN
kforge advise RUN                      # stalled? a max-effort agent proposes new beams (you paste them in)
kforge report RUN                      # runs/RUN/report.md: promotions, predictions vs measurements
```

`runs/RUN/run.toml` is re-read before every attempt. Use it to add or retire beams, change weights or switch the
model. Change `host` to move the run to another GPU: noise and times belong to one GPU, so the loop recalibrates
on the new host before its next attempt (~10 min), and refuses a job judged against a scoreboard from another host.

## After a run

```bash
kforge publish RUN 03-kv-once-tile     # → ops/<op>/checkpoints/NN-*/ with README, diff.patch, repro.sh
ops/mv5243/checkpoints/NN-*/repro.sh mi300-9                  # re-measure against the previous checkpoint
kforge distill RUN                     # lesson drafts → knowledge/lessons/drafts/ for review
```

## Layout

```
kforge/            the loop (Mac side) and kforge/node/ (the frozen evaluator, runs on the GPU host)
ops/<op>/          op.toml, CONTRACT.md (what agents see), node_eval.py + binding.cpp (evaluator), checkpoints/,
                   beams.toml, vendors.toml + adapters/, selftest.toml
museum/            exhibits (CARD.md per kernel at a pinned commit); INDEX.md is generated
knowledge/         PRIORS.md, lessons/, sources.toml (pinned external corpora → third_party/)
prompts/           attempt, advise, distill, scout
runs/              one directory per run (gitignored)
docs/design.md     design and the lessons → mechanisms table
```

## Adding an op

Write `ops/<name>/` with these files:
- `op.toml`: target cases, gates, and hidden settings under `[confirm]`;
- `CONTRACT.md`: the only description agents get;
- `checkpoints/00-*/`: the starting kernel;
- `node_eval.py`: `evaluate(job) -> dict` in the result format of `kforge/decide.py`, using the op's own harness
  as the clock and the reference;
- `selftest.toml`: mutants the evaluator must catch;
- optionally `beams.toml` and `vendors.toml`.

For a HIP op, `kforge.node.hipext.build` gives the sha-keyed build and the ISA resources. Run `kforge selftest`
before the first real run.

Tests: `uv run pytest` (the slow ones run the toy op end to end through a real local node job).
