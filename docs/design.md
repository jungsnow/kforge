# kforge design

2026-10-26 · Dung Thai (owner) · v1. Dung said "go on" after the GEAK / FlyDSL review, so this document went straight
to a build without a separate review round. The calls I made on my own are listed at the end.

## Intent

kforge is an agent loop that makes AMD CDNA3 / CDNA4 kernels faster. It is modelled on Databricks' Proteus: an
agent proposes code and a strict loop decides. Code does the measuring and a person does the steering.

It must hand back what a kernel engineer can use:
- readable checkpoints;
- a log of every attempt;
- scripts that reproduce the numbers;
- a bake-off of vendor kernels;
- a museum of techniques;
- a way to steer a run while it is going.

The first op is MV-5243: GLM-5.3-Flash sparse MLA prefill, in HIP, on MI300X. It starts from the kernel in
vllm-moreh `e04f7d91`. That kernel takes 13.6 / 15.1 ms per 16384-token chunk at 8K / 100K, about 59 % of measured
HBM. The ticket asks for at least 80 %, about 11.3 ms at 100K.

## Goals

1. **Checkpoints.** Each promoted step is a small, readable diff. Its README says what changed, why, and the
   measured numbers.
2. **Log.** Every attempt is recorded, failed or not: the idea, the diff, the verdict and the numbers.
3. **Repro.** One command reproduces a checkpoint's speed and validity against the reference, using the team's
   op-test harness. A standalone script does the same without kforge.
4. **Vendor bake-off.** For each op, collect vendor kernels at several versions:
   - aiter (Triton, Gluon, FlyDSL, asm, CK);
   - vLLM;
   - SGLang.

   Run them all through the same harness and pick the strongest baseline.
5. **Steering.** A person can add ideas, notes, directions or a hand-written kernel at any time. The loop picks them
   up at the next attempt.
6. **Museum and knowledge.**
   - Exhibits of optimized kernels, reduced to situation → action techniques.
   - Priors from our CDNA notes.
   - Pinned AMD knowledge: GEAK v4.2 `perf_knowledge` and the FlyDSL skills.

## Non-goals (v1)

- No LLM orchestrator. Code schedules the work and a person chooses the directions.
- No new clock. The op's own harness measures time. For MV-5243 that is Phuc's MV-5181 op-test: aiter perftest,
  cache-cold, IQR filter.
- No end-to-end serving A/B, and no pushes or PRs into vllm-moreh.
- One GPU per run. No cross-team GPU scheduler.

## Anti-goals

Any of these makes kforge a failure, even if it runs:
- a speedup that does not reproduce in a fresh process, on hidden shapes, or in the team's harness;
- a faster kernel that nobody can read;
- an agent that can change what it is measured by;
- a run that stalls without saying so, or takes a shared GPU while someone else is using it;
- knowledge lookups that eat the budget, as in Proteus's first version.

## Constraints

- **Shared GPUs.** mi300-8/9/10 and the mi355 nodes are shared. A job starts only if its GPU is idle at that moment
  (VRAM ≤ 2 %, busy ≤ 5 %). kforge never stops other people's jobs. MI355X runs need Dung's permission per window
  and per node.
- **Where things run.** The loop runs on the Mac, where `claude` is logged in. GPU work runs in a k8s pod through
  `kubectl exec`.
  - Exec streams drop after about 15 minutes, so jobs run detached and the Mac polls them.
  - `kubectl cp` can truncate silently, so every transfer is checked with sha256.
- **Python.** The Mac side needs 3.11 or newer (uv venv). The node side runs on the pod's Python, which already has
  torch and aiter. kforge itself has no third-party runtime dependencies.
- **Clones are data.** Cloned external repos are never executed, except a vendor adapter during a GPU bake-off.

## Architecture

```
 Mac: loop + claude -p                                 GPU pod: kforge.node (frozen)
 ┌───────────────────────────────────────────┐ push  ┌──────────────────────────────────────────┐
 │ scheduler → beam → attempt dir             │ ────► │ idle gate → lock → build (sha-keyed)     │
 │ TASK.md (curated) → agent → kernel.cu      │       │ → ISA resources → identity → checks      │
 │ decide (code) ← result.json                │ ◄──── │ → timing (team harness, A/B, R runs)     │
 │ ledger · graveyard · checkpoints · inbox   │ fetch │ → GPU state before/after → result.json   │
 └───────────────────────────────────────────┘       └──────────────────────────────────────────┘
```

| Part | Runs on | Job |
|---|---|---|
| `kforge.loop` | Mac | attempt lifecycle, confirm, promote, tidy, inbox, pause |
| `kforge.beams` | Mac | weighted round-robin over beams; parent choice |
| `kforge.prompt` | Mac | TASK.md from the ledger, the inbox, the op and the museum / knowledge index |
| `kforge.agent` | Mac | `claude -p` in a sandbox: restricted tools, budget, wall timeout, JSON answer |
| `kforge.transport`, `kforge.evaluate` | Mac | ship a job to the node, poll it, fetch the result, check the evaluator hash |
| `kforge.decide` | Mac | pure functions: result + op gates → verdict |
| `kforge.ledger` | Mac | `attempts.jsonl`, `results.tsv`, `graveyard.md`, `state.json` |
| `kforge.node` | GPU host | gate, lock, sha-keyed build, ISA resources, the op's evaluator, `result.json` |
| `ops/<op>/` | both | `op.toml`, `CONTRACT.md`, `node_eval.py`, `checkpoints/`, `vendors.toml` |
| `museum/`, `knowledge/` | Mac | cards and their index; priors, lessons, pinned external corpora |

## One attempt

1. **Pick a beam.** Ideas from the inbox go first. Otherwise smooth weighted round-robin, skipping beams that have
   no parent.
2. **Pick the parent.**
   - exploit → the incumbent;
   - near-miss → the best near-miss that has not been expanded yet;
   - structural → the best correct attempt in the beam's own lineage, else the incumbent;
   - human → the incumbent, or the file the person gave.
3. **Prepare the attempt directory:** the parent's editable files, `TASK.md`, and the `./compile` and `./check`
   wrappers.
4. **Run the agent:** one fresh `claude -p` call per attempt.
   - The working directory is the attempt directory, run with `--restricted`.
   - Tools: Read, Edit, Write, Glob, Grep. Bash is allowed only for `./compile` and `./check`.
   - It can read `museum/` and `knowledge/`.
   - A budget cap and a wall timeout bound the call.
   - It ends with a JSON answer: the idea, the expected gain with its arithmetic, and tags.
5. **Explore stage on the node:**
   - build the candidate and the incumbent;
   - run the edge suite;
   - run the team harness on the target cases R times, checking in the first run and alternating the order.
6. **Decide in code.** Verdict ∈ build_fail · check_fail · invalid · inconclusive · suspicious · regress · neutral ·
   near_miss · win · simpler.
7. **Confirm stage** for win and simpler: a fresh job on the target and hidden cases, with more repeats, hidden
   seeds, a sharper softmax and the numerics gate. The same verdict again means promote.
8. **Promotion.**
   - Write run checkpoint NN: kernel, notes, results, diff.
   - Run a **tidy** attempt for readability. It replaces the checkpoint only if it stays correct and within noise.
9. **Log everything.** check_fail, regress and neutral ideas go to the graveyard with their evidence. Inconclusive
   results never do.

## Measurement rules (the frozen evaluator)

- **Frozen.** The evaluator is `kforge/node/**`, `ops/<op>/node_eval.py` and `ops/<op>/binding.cpp`. Both sides
  hash it, and a mismatch makes the result invalid. The agent cannot reach these files.
- **Build.** The module name and build directory are keyed by sha256 of the sources, the flags and the toolchain,
  so a stale `.so` cannot be loaded. `flags.txt` takes allowlisted flags only.
- **Identity.**
  - Every kernel the timed call launches must be defined by the candidate. rocclr fill and copy are also allowed.
  - The loaded `.so` must be the one just built.
- **Correctness.** All of these must pass:
  - the team harness check (attn_bf16: element mismatch ≤ 1 %, cos diff ≤ 1e-4) on every visible case;
  - the per-(row, head) cos diff bound from `op.toml`, which keeps numerics from regressing;
  - the edge suite: 0 / 1 / 15 / 16 / 17 / 2047 / 2048 keys, T not a multiple of 8, duplicate rows, a sharp
    softmax;
  - at confirm, hidden seeds, q-scales and ISLs.
- **Timing.**
  - The clock is the harness's only. The candidate and the incumbent are timed in the same process in each run.
  - There are R runs with alternating order.
  - The decision uses the per-case median. The runs must agree on the sign of the objective: all of 3 or 4 runs,
    all but one of 5 to 9.
- **Noise.** An A/A run (incumbent against itself) measures noise per case and per run (twice the median
  deviation). The win threshold is max(op `min_gain`, 2 × noise × s(R)). s(R) is the spread of a median of R runs
  relative to one run: 0.67 at R = 3, 0.54 at R = 5.
- **Physics alarm.** A time below the spec-sheet floor (bytes at 5.3 TB/s, or FLOPs at 1307 TFLOPS on MI300X) is
  marked suspicious. A person must look at it before anything is promoted.
- **GPU state** is read before and after each job. Signs of a co-tenant make the result inconclusive.

## Decision rule

- **Objective:** the geometric-mean speedup over the incumbent across the target cases.
- **No regression:** no case, target or hidden, may slow down by more than max(`max_regress`, that case's noise,
  the target noise). A/A offsets the size of the target noise last a job and land on one case at a time.
- **Numerics:** the candidate's worst head cos diff must stay within the op's bound.
- **Win:** objective ≥ the bar, the runs agree, no regression, and the numerics hold.
- **Simplicity:**
  - The complexity bar is `min_gain + line_cost × Δlines` when the diff adds lines.
  - A win below that bar is a near-miss.
  - A diff that removes lines and causes no regression is "simpler", and gets promoted.
- **Near-miss:** correct, and either the objective is in (−5 %, bar) or the result is mixed (some targets gain at
  least `min_gain` while others regress). Near-misses are parents for the near-miss beam.

## Steering

| Command | Effect |
|---|---|
| `kforge idea RUN "…"` | one attempt in the human beam, next in line |
| `kforge note RUN "…"` | shown in every later prompt |
| `kforge try RUN file.cu` | evaluated like an attempt, with source = human |
| `kforge pause RUN` / `resume RUN` | no GPU job is sent and no attempt starts until resume; an agent working now finishes, and its kernel waits |
| edit `runs/RUN/run.toml` | beams, weights and the objective are re-read before every attempt; a new `host` is calibrated before the next attempt |
| `kforge advise RUN` | a stronger model reads the run and proposes new beams; a person adds them |

## Knowledge

- `knowledge/PRIORS.md`: hand-curated CDNA3 / CDNA4 facts and rules, each with a source (Dung's notes).
- `knowledge/lessons/*.md`: situation → action cards distilled from runs by `kforge distill`.
  - They follow GEAK v4's card format: a discovery header, relative numbers only, and symptom → cause → fix.
  - People review them in git.
- `knowledge/sources.toml`: pinned external corpora (GEAK v4.2 `perf_knowledge`, FlyDSL skills). `kforge knowledge
  fetch` puts them in `third_party/`.
- **Selection.** The harness picks cards by tag when it writes `TASK.md`, as a reading list of paths with one-line
  summaries. The agent opens what it needs. There is no embedding search in v1.

## Museum

See `museum/README.md` for the card format. Each exhibit is one kernel at one pinned commit, broken into
techniques. Each technique gives a situation, an action, `path:line`, evidence and pitfalls. `kforge museum index`
builds the tag index that the prompt builder reads.

## Vendor bake-off

- `ops/<op>/vendors.toml` names two kinds of candidate:
  - candidates built into the harness, by name;
  - external sources, each with a repo, refs, paths and an adapter.
- `kforge harvest OP`:
  1. fetches each ref on the node;
  2. registers the adapters;
  3. runs the harness over all cases;
  4. writes a leaderboard to `ops/<op>/bakeoff/<date>.md` and proposes a baseline.
- `kforge scout OP` runs an agent that searches more repos and proposes entries and adapters for a person to
  review.

## What a run leaves behind

```
runs/<run>/run.toml            config (hot-reloaded)
runs/<run>/state.json          incumbent, beam weights, noise, counters
runs/<run>/attempts.jsonl      one row per attempt: beam, parent, idea, diff stats, verdict, per-case numbers, cost
runs/<run>/results.tsv         the same, one line each, for a terminal
runs/<run>/graveyard.md        dead ideas with their evidence
runs/<run>/attempts/NNNN/      TASK.md, kernel.cu, NOTES.md, diff.patch, transcript.jsonl, eval/
runs/<run>/checkpoints/NN-*/   promoted kernels with their numbers
runs/<run>/report.md           scoreboard, progress, per-beam verdict counts
ops/<op>/checkpoints/NN-*/     published checkpoints (kforge publish): kernel, README, repro.sh, run_optest.py
```

## Lessons → mechanisms

| Lesson | Source | What kforge does |
|---|---|---|
| Verify in a fixed order; time only what passed | Proteus | node stages gate → build → identity → checks → timing, with early exit |
| Keep correct-but-slower candidates as parents | Proteus | the near_miss verdict feeds the near-miss beam |
| Stale compiled state fakes wins | Proteus; our aiter stale-`.so` trap | sha-keyed module names and build directories; check of the loaded `.so` |
| Mismatched timers (graph vs eager) | Proteus; our launch-bound microbench trap | one clock (the harness); candidate and incumbent timed in the same process |
| Overfitting the visible shapes (2.59 → 9.81 ms on a secret set) | Proteus; Mike Lutz | hidden cases, seeds and q-scales at confirm; the agent never sees them |
| Re-time winners; flag impossible speedups | Proteus | confirm stage in a fresh job; physics alarm |
| Store lessons as situation → action; lookups ate the budget | Proteus | lesson cards picked by tag by the harness, with no retrieval loop |
| Frozen evaluator, one editable file, fixed budget, `results.tsv`, never stop | Karpathy | evaluator hash; `kernel.cu` only; budget per attempt; `results.tsv`; the loop runs until its budget ends |
| Simplicity criterion | Karpathy | a complexity bar per added line; the "simpler" verdict |
| Several beams beat one incumbent | Sankalp | exploit, near-miss, structural and human beams |
| Only completed pass / fail / timing is evidence; a timeout proves nothing | Sankalp | inconclusive results never reach the graveyard; the decision ignores what the agent claims |
| The agent quits early | Sankalp | the loop belongs to the harness, and each attempt is a fresh, bounded call |
| Ask an advisor when stuck | Sankalp | `kforge advise`, suggested after N attempts with no promotion |
| Blind to the real input distribution | Sankalp | cases come from the MV-5181 traces (real chunking, kpool runs); a hidden sharper softmax |
| One strong agent per human-chosen direction beat an orchestrator | Mike Lutz | no orchestrator; beams are directions, each with its own lineage |
| Narrow goals and no-regress tables, not one score | Mike Lutz | per-case gates, plus a numerics gate |
| Do the arithmetic before choosing a direction | Mike Lutz | speed-of-light column per case in `TASK.md`; the agent must state its expected gain with the arithmetic; logged against the result |
| A readability rewrite made later patches sharper | Mike Lutz | a tidy attempt after each promotion |
| `PRIORS.md`; dashboards from a jsonl | Mike Lutz | `knowledge/PRIORS.md`; `kforge report` |
| Diminishing returns (~600 experiments for 11 %) | Mike Lutz | stall detection, budgets, and a prompt to the person |
| The base can regress, and self-reported speedups get trusted | GEAK v3.2.2 | the incumbent changes only through a confirmed promotion; the decision never reads the agent's numbers |
| The shipped harness timed a different kernel | GEAK v3.2.2 | kernel identity check |
| Frozen oracle, source binding, GPU idle lock, bake-off, learned cards | GEAK v4.2 | adopted |
| Measurement passes through an LLM | GEAK v4.2 (gap) | measurement and verdict are code only |
| Prove a compiler knob reached the ISA; gfx950 clocks vary ±14 % | FlyDSL `llvm` skill | ISA table per build (a flags change must change the ISA); repeats and interleaving |
| Tests that cannot fail; warm caches; the wrong benchmark | FlyDSL review rules T / P | `kforge selftest`: mutants must fail and a slowed kernel must lose; the harness is cache-cold |
| Shared GPUs: gate at launch, not minutes before | our notes | idle gate inside the node job; GPU state before and after |

## Calls I made (check these)

- Name `kforge`, in `~/work/kforge`, with no runtime dependencies.
- The loop runs on the Mac and evaluation runs on the pod. The agent never gets a shell on the GPU host.
- Each attempt may edit one file (`kernel.cu`) plus `flags.txt`, which takes allowlisted flags only.
- Decision defaults: explore R = 3, confirm R = 5, `min_gain` 1 %, `max_regress` 1 %, `line_cost` 0.05 % per line.
- Attempt agent: Claude Opus at effort high, a $5 cap per attempt, two attempts in flight, one GPU.
- MV-5243 target cases are the MV-5181 trace window (`P8K_s20…s24`, `P100k_s20…s24`). The hidden cases are the sweep
  steps, ISL 10000 and 32768, seeds 1 and 2, and q-scale 4.
- A tidy attempt runs after every promotion.

## Left for later

- Running the loop on a server instead of the Mac.
- Embedding search over knowledge.
- Automating the E2E serving A/B.
- Evaluating on several GPUs in parallel.
- Agents with GPU timing access inside an attempt.
