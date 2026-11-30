# Instruction-level roofline profiler for kforge: design

Date: 2026-11-18. Status: draft for Dung's approval. Nothing is built.

## Why

On 2026-11-17 Dung showed a screenshot of another team's profiler: an "instruction level roofline model per
implementation". It shows, for one kernel, where each stage runs on a time axis, next to where a machine model says
it should run. That team uses it inside an agent loop to choose tile sizes, prefetch depth and pipeline layout.

We do the same analysis by hand today. `~/work/glm53flash-moe/results/kforge/HEADROOM.md` (2026-11-11) took a day of
traces, counters and ablations to say where the FP8 MoE spike kernel loses time. We want a tool that produces that
picture from one traced run, and that says how much of the time the instruction stream itself explains.

We have only the screenshot. Their model is not public (no code or description in aiter, FlyDSL, ATOM, vLLM or
SGLang as of 2026-11-17). This design is ours.

## Decisions Dung made (2026-11-18)

1. The first kernel is the FP8 small-batch MoE spike (kforge op `glm53moe`, checkpoint `04-expert-major`), on MI355X.
2. Milestone 1 delivers "empirical against predicted": replay one traced run through a machine model, and show both
   on one page with the gaps ranked. It needs one traced GPU run per kernel variant and case.
3. We design from the screenshot and from our own trace data.
4. From the comparison with LEO (below), milestone 1 takes all three ideas: A dependency chains, B the top-down and
   occupancy lines, C "if this stage were free".
5. He asked whether the arcs include data dependencies between instructions (which instruction writes a register
   that which others read). They do: see "Arcs" under Timeline. Idea A is widened from "chains behind awaited loads"
   to the full register def-use graph of each wave.

## What milestone 1 is

One command, for one build and one case:

```
uv run kforge dev roofline CAND [BASE] --op glm53moe --host mi355-a-g0 --cases T1
```

It runs the existing thread-trace job on the GPU, brings the full trace back, and writes one HTML page per traced
kernel launch. The page has:

- **The stage view.** One row per stage (for example: arguments, input rows to LDS, weight stream, MFMA, activation,
  result store, sync). Each stage instance is a bar on a time axis in cycles, with microseconds on a second axis. An
  empirical lane sits above a predicted lane. Thin arcs join a wait to the instructions it waited for.
- **The wave view.** One block per wave of the traced compute unit, named by SIMD, slot and role. Each instruction is
  a tick in the row of its stage or its class; a wait is a bar.
- **Three numbers per wave role**, and the same three per stage:
  - *empirical*: what the trace measured;
  - *predicted*: the same instruction stream on the machine model, with every dependency kept;
  - *roof*: the largest single-resource bound, that is the time if only the busiest resource (memory stream, LDS,
    MFMA, instruction issue) limited the wave.
- **Two gaps, ranked by stage:**
  - *structure loss* = predicted minus roof. This is what a better order, prefetch depth or pipeline could win.
  - *unexplained* = empirical minus predicted. This is either an effect the model lacks or a model error. The page
    never hides it; it is the list of things to learn next.
- **The static facts** kforge already has: registers, LDS bytes, spills, waves per SIMD.
- **The model's own error** on kernels it was not fitted on.

### Which call is traced, and in which unit

- **The page describes the timed regime**: a warmed-up call inside the replay loop that the timings use, not the
  first eager call of a process. The existing job traces the first call, and that call runs at a lower clock than
  the replay (checkpoint NOTES.md: "use its shares, not its times"). Capture therefore selects a later call
  (rocprofv3 `--kernel-iteration-range`, used in our traces of October).
- Capture keeps the first-call mode too. HEADROOM.md's thread-trace findings were taken that way, so the comparison
  with them uses the same mode.
- **Cycles are the unit.** Each trace carries its own clock (`realtime.json`); the page converts to microseconds
  with it and prints the clock. A model parameter declares its kind: `cycles` (instruction, LDS and MFMA costs, which
  scale with the core clock) or `time` (memory latencies and byte rates, which do not).
- A launch with no wave on the traced compute unit is listed as "not traced" (`kx0` is one workgroup). Milestone 1
  does not chase it.

### The three levels, defined

- A **single-resource bound** has no dependencies in it: bytes divided by rate for the memory stream (the cold bytes
  of the unit's waves, and dirty lines at the store rate), and count times cost for LDS, MFMA and instruction issue,
  per wave, then the largest wave. No bound exceeds the replay that contains its resource.
- The **roof** is the largest bound. It contains no latency, no wait and no barrier. The launch overhead is outside
  the wave and appears only in the call's total.
- **Predicted** is the replay: every dependency, the load window, the latencies (the first-load latency too) and
  the barriers.
- **Structure loss** = predicted minus roof, split by cause from the predicted timeline: waiting for data, stalled
  at issue, barrier, start-up latency. A shallow prefetch is structure loss, not roof.
- **A wait is charged to what it waited for.** An `s_waitcnt` carries the source line of the instruction that
  consumes the data, so a line rule would bill the memory stream to the MFMA stage. The diff charges a wait to the
  stage of the latest-issued instruction it waited for (loads return in issue order); a barrier wait goes to `sync`.
  The wave view still shows waits in their own row.
- A **stage's bound** is its own demand: bytes over rate, or count times cost.

## Goals

- From one traced run, the page reproduces the main findings of HEADROOM.md without being told them (see
  Acceptance).
- A stage is named in the kernel source, not in the tool. A kernel with no stage marks still gets a useful page from
  instruction classes alone.
- The predictor's parameters live in one readable file, each with its unit, value, source and date.
- Tracing does not change the kernel: the traced build has the same instruction stream as the timed build.
- The parts are separate (capture, timeline, model, predictor, diff, page), so that a later milestone can feed the
  predictor from compiled code in place of a trace.

## Non-goals for milestone 1

- Prediction without a GPU run (from compiled code). Later milestone; it needs an emulator for scalar control flow.
- A tool for the agent sandbox, and automatic re-fitting of the model. Later milestones.
- A search over tile sizes or prefetch depth.
- MI300X (gfx942). Its kernels run at the power cap, which needs an energy term.
- A whole-chip view. The trace covers one compute unit; the rest of the chip enters only as one parameter (the share
  of the memory stream this unit gets).
- In-kernel time stamps (the FlyDSL KTRACE way). They change the compiled kernel. They stay an optional cross-check
  for later.

## Anti-goals

- **A model fitted to the kernel it explains.** Parameters are fitted on micro-benchmarks and on the pure-read
  kernel only. The MoE kernels are held out, and their error is printed.
- **A profile that changes what it measures.** No source change that alters code generation, and a check that the
  traced build's instruction stream equals the timed build's.
- **A page that needs hand labels to mean anything.** Stage marks add names; they are not required.
- **Made-up precision.** Each number says where it comes from: trace, model or estimate.

## What we already have (checked 2026-11-18)

- **The trace format.** `rocprofv3 --att` writes, per traced kernel launch, a directory
  `ui_output_agent_<pid>_dispatch_<n>/` with one JSON file per wave, `se<SE>_sm<SIMD>_sl<slot>_wv<n>.json`, and a
  `code.json`. Checked on `~/work/att/smla_v24_att_rcv/d1/ui_output_agent_59624_dispatch_275` (72 waves):
  - `wave.instructions` is a list of `[time, class, stall, duration, code index]` in execution order, time in shader
    cycles. Summed per code index over all waves, the count, duration and stall equal the `Hit`, `Latency` and
    `Stall` columns of `code.json` for all 8,096 rows.
  - The class is the decoder's own: 1 scalar memory load, 2 scalar ALU, 4 vector memory, 5 LDS, 6 vector ALU, 7 and
    8 branches, 9 `s_waitcnt`, 11 end. (The full table is not confirmed; MFMA and barrier classes did not occur in
    that sample.)
  - `wave.waitcnt` is a list of `[code index of an s_waitcnt, [[code index of an instruction it waits for, flag],
    ...]]`. Example: the `s_waitcnt vmcnt(3)` at 3162 waits for the `global_load_dword` at 3135.
  - `wave.timeline` is a list of `[state, duration]` whose durations sum to the wave's lifetime. The meaning of the
    four state codes is not confirmed.
  - `wave.begin`, `wave.end`, `wave.simd`, `wave.slot` exist. `wave.id` was 0 for every wave: the trace does not
    name the workgroup of a wave.
  - `realtime.json` maps shader cycles to real time; `occupancy.json` lists slot occupancy events.
  - `code.json` rows carry the instruction text, a line number and a source file when the build has line tables.
- **The trace job.** `ops/glm53moe/node_eval.py:546` (`trace`) runs `rocprofv3 --att ... --att-activity 10` on one
  case and returns summaries of `stats_*.csv` only. The wave files stay on the node. One profiled run is about 35 s.
  The default trace target is one compute unit, so a launch needs enough workgroups for that unit to get waves.
- **No source lines in today's MoE traces.** The `Source` column of the saved `stats_*.csv` is empty: the op's
  traced build has no line tables. `-gline-tables-only` gives lines without changing code generation (checked on
  another kernel family on 2026-10-09); `kforge/node/isa.py::code_sha` can prove it per build.
- **Static facts.** `kforge/node/isa.py` reads registers, spills, LDS size, waves per SIMD and instruction counts
  from the compiler output.
- **Measured costs for gfx950** (2026-11-11, in the notes `gfx950-small-kernel-cost-model` and
  `gfx950-hip-streaming-kernel-lessons`, and in HEADROOM.md): launch 1.57 us; about 90-115 KiB/us per compute unit
  for contiguous loads with 8 waves; chip stream 6.3-7.0 TB/s; a cold dependent batch of U loads in about
  240 ns + 63 ns x (U - 1); loads return in issue order; more than 8 loads in flight per wave is slower; the first
  data-carrying load of a kernel takes about 1.0 us; LDS read of 16 B per lane 60-74 cycles; LDS write 37 / 55 / 104
  cycles at 1 / 4 / 8 waves; scalar FMA 3.8 / 3.8 / 5.6; MFMA 16x16x32 bf16 about 19 cycles in a chain; VALU and MFMA
  overlap as cycles = 4 x max(P, m + slots); a dirty cache line costs about 5 times a read line.
- **Known answers.** HEADROOM.md sections 3 and 7.
- **The pure-read kernel** `kread_*` lives in the same harness as the MoE kernels (`kernel.cu:936`). Its bytes are
  known, so it is the calibration target for the memory stream.
- **The kernels to explain** (`ops/glm53moe/checkpoints/04-expert-major/kernel.cu`): `k1_*` (gate/up and
  activation), `k2_*` (down projection), and above 16 tokens `kx0` (work list), `kx1` (gate/up), `kx2` (down), `kx3`
  (sum). Workgroups are 256 threads (4 waves). They use `__syncthreads()` and no in-kernel timers.

## Parts

### 1. Capture

Extend the op's trace mode so that it also brings back each `ui_output_agent_*_dispatch_*` directory (packed), the
device assembly of the traced build, and the realtime map. Build the traced library with `-gline-tables-only` and
refuse to continue if its normalized instruction stream differs from the timed build's (`code_sha`). Store a run
under `dev/<op>/roofline/<build>-<case>/`.

### 2. Timeline

Turn one launch directory into a table of events: wave (SE, SIMD, slot, ordinal), index in the wave, start, duration,
stall, class, code index, instruction text, source line. Then add:

- **Stage.** From marks in the kernel source: a comment `// @stage <name>` opens a stage and `// @end` closes it.
  Marks are comments, so they cannot change the build. An instruction with no stage gets a "native" row by class
  (wait, ALU, control, LDS, memory, MFMA, barrier).
- **Inlined helpers.** In `kernel.cu` nearly every load, MFMA and barrier comes from a forced-inline helper
  (`ntload`, `mfma16`, `__syncthreads`), and `code.json` gives only the innermost line. Capture therefore extracts,
  on the node, the inline chain of every instruction address from the traced build's debug info and joins it by
  address. The rule: walk the chain from the kernel body inward; the first frame whose line lies in a marked range
  gives the stage; inside one frame the innermost range wins. So a mark around a call site names the helper code
  inlined there, and a mark inside a helper is the default where no call site is marked.
- **First task of the plan:** find the debug flag that gives inline chains while the instruction stream stays
  identical. If none does, the fallback is marks on helpers only (one helper is one stage in every kernel), and the
  page says so.
- **Memory kind.** A stage mark may carry `cold` or `hot` (`// @stage weights cold`). Cold means the bytes come
  from memory, hot means they are expected in L2. The trace has no addresses, so the model needs this hint.
- **Role.** Waves that execute the same sequence of stages form a role. A mark `// @role <name>` may name it;
  otherwise roles are A, B, ...
- **Workgroup.** Inferred, because the trace does not give it: waves of one workgroup start within a few cycles of
  each other on different SIMDs. The rule must be checked against barriers (all waves of a group leave a barrier
  together), and the page says when the check fails.
- **Iteration.** A mark `// @loop <name>` on a loop lets the timeline number its passes, so that stage bars can be
  shown per pass.
- **Dependencies.** For every executed `s_waitcnt`, the earlier instructions of the same wave that it waited for
  (from `wave.waitcnt`). The arrival time of a load, as the wave saw it, is the end of the first wait that covers it.

#### Arcs: three kinds

The trace gives the order and timing of instructions and the wait lists. It does not give register dependencies.
The timeline computes them.

1. **Wait arcs** (exact, from the decoder): an `s_waitcnt` to the memory instructions it waited for.
2. **Register arcs** (exact, computed): from the instruction that last wrote a register to every later instruction
   of the same wave that reads it. The executed sequence is linear, so one pass with a "last writer" table per
   register is enough; no control-flow graph and no pruning. The registers come from the instruction text
   (`global_load_dwordx4 v[2:5], v[6:7], off` writes v2..v5 and reads v6, v7):
   - the first operand is the destination, except for stores, compares and branches;
   - register ranges are expanded; SGPRs, VGPRs and the implicit SCC, VCC and EXEC are tracked;
   - a partial write (a lane write, a DPP move) keeps the earlier writer as well;
   - an instruction also read by an MFMA as its accumulator is a producer of that MFMA.
   The saved MoE traces use 154 distinct mnemonics (79 vector, 58 scalar, the rest memory and control). An opcode
   the rules do not know is treated as "first operand written, the others read" and is listed on the page. LEO's
   `binary/disasm/amd.py` (Apache-2.0) uses the same first-operand rule for gfx942 and is the reference.
3. **Memory arcs** (inferred, and marked so): data that travels through LDS from one wave to another, which is the
   producer-to-consumer link of a cross-wave pipeline. The trace has no addresses, so the rule works per stage: an
   LDS read after a barrier depends on the LDS writes of the same workgroup before that barrier. Data that travels
   through global memory (one launch stores, the next loads) is not tracked in milestone 1.

What the arcs are used for:
- **Chains (idea A).** For any instruction, the chain of producers back to a load, an LDS read or a kernel argument.
- **Ready time and slack.** An instruction's inputs are ready when its last producer ends. For a load, the time
  between "inputs ready" and "issued" is its *reorderable slack*; a load whose inputs become ready only when another
  load arrives is *chained*. The diff sums both per stage: this is how structure loss is split.
- **Drawing.** The stage view draws arcs between stages (stage X to stage Y when an instruction of Y reads what X
  wrote, or waits for it, or reads its LDS data). The wave view shows the producers and consumers of the instruction
  under the pointer, and by default the chain behind the longest wait of each wave.

The predictor in milestone 1 still issues instructions in the recorded order, so register arcs do not change
predicted times. They explain; they do not yet reschedule.

### 3. Machine model

One file, `knowledge/machines/gfx950.toml`, read by the predictor. Each entry: name, value, unit, what it means, how
it was measured, date. First content: the measured costs listed above. Parameters, not code, hold every number.

The model is of one compute unit:

- four SIMDs; a wave issues one instruction at a time; waves on one SIMD share its issue capacity;
- a memory pipeline for vector loads and stores: a window of loads in flight per wave, a byte rate for the unit,
  completion in issue order per wave, a separate cost for dirty lines, and near-zero cost for a later `hot` load.
  A cold load's data comes one latency after its request at the earliest, and the unit's share of the stream
  spaces the arrivals of its cold loads in the order they were asked (changed 2026-11-30: the replay had served the
  stream from the issue, so every early load was served during its latency and came back in a burst, and the fit
  pushed the start-up latency to 1.45 us to make up for it). The latency is read from the traces, not fitted: the
  first load of the earliest wave on the traced unit has nothing queued ahead of it (MI355X 485 ns, MI325X 408 ns).
  The "first data-carrying load takes about 1.0 us" of HEADROOM.md is that latency plus the queue behind the other
  waves' first loads;
- launch context is taken from the trace, not modelled: a wave starts at its recorded first instruction, and its
  kernel-argument reads (the scalar loads before any other memory or LDS instruction) return when the trace says.
  Both are 13 to 105 ns after a dispatch that left the caches warm, and 0.4 to 1.1 us each for a dispatch traced
  right after another traced dispatch and at the first call (MI355X, 2026-11-30). The page shows them as a measured
  start-up;
- the unit's byte rate is the smaller of its rate alone and its fair share of the chip stream; the share is
  computed from the launch's grid and bytes and shown on the page. It is one number when the launch has no more
  workgroups than the chip has units. With more, the chip's stream is split over the units that are still
  streaming: the units that hold one workgroup fewer finish first, and the others then share the stream, so the
  share has two phases (changed 2026-11-25 after the MI325X pure reads: one number per launch missed the time of a
  unit with one workgroup more than its neighbours by 17 to 27 %);
- an LDS operation is done one latency after its issue, several of one wave can be in flight and they return in
  issue order; the latency grows with the number of waves of the workgroup that use LDS (changed 2026-11-25: "one
  latency apart" made the 1920 LDS reads of a `kx1` wave cost 115,000 cycles; in the MI355X traces a read is back
  48 to 72 cycles after its own issue);
- an MFMA takes one issue slot of its wave; the SIMD's MFMA unit runs one MFMA at a time, and an instruction that
  reads the result waits for it (changed 2026-11-25: in the MI355X traces 91 to 100 % of the MFMA events last 4
  cycles and two MFMA starts are never less than 19 cycles apart; charging every MFMA its full time counted the
  instructions between two MFMAs twice);
- one matrix unit per SIMD with the measured VALU overlap rule;
- `s_waitcnt` ends when the instructions it waits for have completed; a barrier ends when every wave of the
  workgroup has reached it.

### 4. Predictor (replay)

Input: the events of one launch (the instruction sequence of every traced wave, in order, with stage, class and
dependencies) and the machine model. It does not use the trace's times.

It simulates the waves together, event by event, and gives each instruction a predicted start and end. Output: the
same event table with predicted times.

It also computes the single-resource bounds: the wave's time with only one resource active and every other one
free. The roof is the largest of them, and the resource that gives it is the binding resource.

Known limit, to state on the page: the replay follows the recorded control flow. A loop that polled N times in the
trace polls N times in the prediction.

### 5. Diff

Join empirical and predicted events (same wave, same index). Report per role and per stage: empirical, predicted,
roof, structure loss, unexplained; the binding resource; the share of time in loads stalled at issue, in waits for
data, in barriers; and the largest single differences with their instruction and source line.

Chosen from LEO:
- **Top-down line (B).** Per wave role: issue, stalled at issue, waiting for data, barrier, idle, exact from the
  trace. **Occupancy line (B).** Waves per compute unit and the resource that limits them, from `node/isa.py`.
- **Structure loss split (A).** Reorderable slack and chained time per stage, from the register arcs.
- **"If this stage were free" (C).** One extra replay per stage with that stage's cost set to zero; the page ranks
  stages by the predicted gain.

### 6. Page

One self-contained HTML file per launch, written by kforge with no new runtime dependency (kforge has none today).
The two views, the numbers, the ranked gaps, the static facts, the parameters used and the model error. It must be
readable in light and dark and at phone width, and colour must separate stages. A session can publish the file as a
private page for Dung when he asks.

### 7. Calibration for milestone 1

By hand, once: trace the pure-read kernel at several block counts and unit sizes, fit the memory-stream parameters
on half of the configurations, and report the error on the other half. The other costs start from the measured
values of 2026-11-11. The MoE kernels are never used for fitting.

One kind of parameter is allowed from a MoE kernel: a hardware cost that was measured there by an ablation, not
fitted to a timeline. Today that is the dirty-line cost (HEADROOM.md section 7, from `kx2`). The model file marks
such a parameter `from_target`, and the page marks every stage whose prediction uses it and does not call that
stage's error a hold-out error. A store micro-benchmark replaces it only if `kx2`'s unexplained time turns out
large.

## Acceptance

On MI355X, kernel build `04-expert-major`, cases T1, T16 and T64:

1. The command writes a page, in the timed regime, for every launch that has waves on the traced unit, and lists
   the launches that have none. The timed and traced builds have the same instruction stream.
2. Empirical side, checked against HEADROOM.md on the same build and case, in the first-call mode it was measured
   in, by shares where the clock differs:
   - at 1 token, the first data-carrying load of each kernel arrives about 1.0 us after it is issued (2026-11-30:
     0.8 to 1.3 us on the pages; the unloaded latency is about 0.5 us and the rest is the queue behind other
     waves' first loads);
   - at 1 token, kernel 1 spends about a third of its wave time in loads stalled at issue and about a third waiting
     for data (36 % and 38 % on 2026-11-11);
   - at 64 tokens, the gate/up kernel shows its per-tile barrier and activation as a visible sync cost (an ablation
     put it at about 6 us per call).
   A difference from these numbers is acceptable when the page shows why.
3. Predictor: on pure-read configurations that were not used for fitting, predicted wave time is within 15 % of
   empirical. If it is not, milestone 1 reports the error and what the model lacks; it does not tune until it fits.
4. For the MoE kernels the page prints the prediction error per role and lists the unexplained time by stage. There
   is no pass mark for this number in milestone 1: it is what we want to learn.
5. Unit tests run on a small trace fixture with no GPU.
6. Arcs: at 1 token the page prints the chain behind kernel 2's first weight load (kernel arguments, then the
   routing table, then the weights), which is the reason HEADROOM.md gives for its late issue. Every opcode the
   register rules did not know is listed.

GPU time needed: about 16 traced runs of 35 s on one MI355X (pure read at about 8 configurations; three MoE cases
in two modes), so about 10 minutes of one GPU. Each window needs Dung's go for the node.

## Compared with LEO (asked by Dung, 2026-11-18)

LEO is "Tracing GPU Stall Root Causes via Cross-Vendor Backward Slicing" (Xia and Mellor-Crummey, Rice, SC26
submission). Artifact read: `github.com/yuninxia/leo_sc26_ae` at `1674540` (2026-07-22), Apache-2.0, 19.7k lines of
Python under `src/leo`. Nothing of it was run.

| | LEO | This design |
|---|---|---|
| Question | Which instruction causes the stall cycles, and how much would removing it gain? | When does each stage run, and how far is it from what its instruction stream should cost? |
| Measurement | PC samples through an HPCToolkit fork: whole program, every compute unit, no time order, sparse per instruction | Hardware thread trace: every instruction of one compute unit in one launch, in order, in cycles |
| Dependencies | Static: control-flow graph and register def-use from the binary, several hops back, four pruning rules (opcode, barrier, latency, branch). For AMD it goes through an `s_waitcnt` to the pending memory operations by counter value | One hop, from the trace decoder: each wait and the loads it waited for |
| Split of blame | Weights by distance, efficiency and issue count | A wait goes to the latest-issued load it waited for |
| Prediction | None. An Amdahl estimate per root cause (total / (total - blamed)); latency ranges from ISA documents, used only to prune | Replay on a model of one compute unit with measured costs; a roof from single-resource bounds |
| AMD support | MI300A (gfx942), ROCm 6.3; no gfx950 | gfx950 first |
| Output | Text and JSON: stall location, root cause, cycles, share, estimated speedup; dependency chains; occupancy; a top-down split into issue, hidden and exposed cycles | A page: stage bars, wave raster, three levels, two gaps |
| Proof | 21 workloads on three vendors, with the fixes measured | Known answers from HEADROOM.md |

Two facts from LEO's own AMD sample (llama.cpp `mul_mat_q` on MI300A, `benchmarks/llamacpp/optimized/`):
- The main finding was occupancy: the kernel used 160 to 256 VGPRs, so no second wave fitted. A narrower tile gave
  1.13 to 1.46x. This is the "tune M and N against register pressure" of the screenshot.
- Sampling is thin there: 201 of 138,005 instructions had samples, and the stall breakdown was missing for 126 of
  599 edges ("conservative pruning").

The two tools answer different questions, and LEO has no timeline and no prediction, so it does not replace this
design. Three of its ideas fit milestone 1 (Dung decides which):

- **A. Dependency chains on the trace.** For each awaited load, walk the wave's executed sequence backward through
  the last writer of each register it reads, until another load, an LDS read or a kernel argument. LEO does this on a
  control-flow graph with pruning heuristics; on a trace the control flow is already linear, so it is one pass.
  It lets the page split structure loss into *reorderable* (the load's inputs were ready earlier) and *chained* (its
  address came from another load), and it would print the chain behind HEADROOM.md's "first weight load is issued
  2.0 us after the wave starts" (arguments, then routing table, then weights). It needs the registers each opcode
  reads and writes; LEO's `binary/disasm/amd.py` has such a table for gfx942. Effort: medium.
- **B. A top-down line and an occupancy line** at the top of each page: issue, stalled at issue, waiting for data,
  barrier, idle (exact from the trace, where LEO samples), and waves per compute unit with the limiting resource
  (from `node/isa.py`). Effort: small.
- **C. "If this stage were free".** Replay with one stage's cost set to zero and report the predicted gain per
  stage. It is LEO's Amdahl estimate with the overlaps simulated. Effort: small once the predictor exists.

Not for milestone 1: PC sampling as a second source that sees every compute unit (a later cross-check that the
traced unit is typical), and running LEO itself on our gfx942 kernels (it needs its HPCToolkit fork in our
containers and targets ROCm 6.3).

## Later milestones (outline only; each gets its own design round)

- **2. Predict from compiled code.** Extract each wave's instruction sequence from the device assembly for a given
  case, so that a candidate can be predicted in the agent sandbox without a GPU. This is the piece that makes a
  search over tile sizes and prefetch depth cheap.
- **3. The agent tool and the model's own loop.** A `predict` command inside a kforge attempt; after each real
  measurement, re-fit the parameters on a growing set of traces and keep a change only if held-out error falls.
- **4. More kernels and gfx942.** KDA decode (workgroups that hand off to each other), sparse MLA on MI300X (energy).

## Constraints

- kforge conventions: Python 3.11, no runtime dependencies, the evaluator on the node is a frozen snapshot, every
  GPU step waits for an idle GPU and holds a lock.
- GPU use needs Dung's go per node and window. Nothing is committed or pushed unless he asks.
- The op `glm53moe` and its transport are still uncommitted work in `~/work/kforge`.
- The decoder cannot follow a kernel that reads `s_memtime` or `s_memrealtime`; such kernels cannot be traced.

## Risks and open technical points

- **Workgroup identity** is inferred. If the rule fails for some launches, barriers cannot be replayed for them.
- **One compute unit.** The other 255 units shape the memory stream. One share parameter per launch may be too
  coarse at 1 token, where blocks are few and unequal (HEADROOM.md: 288 blocks lose 23 to 45 % against 256).
  2026-11-25: this risk was real, and the share now has two phases (see the unit's byte rate above). What stays
  coarse: the model shares a unit's stream evenly among its workgroups, the hardware serves them largely one after
  another, so the time of a launch on the unit is predicted and the spans of its single waves are not.
- **Class table and timeline states** of the decoder are only partly confirmed.
- **Load arrival** is seen only through waits. A load that nothing waits for has no empirical arrival time.
- **The first-load latency** (about 1.0 us) is a measured fact with no known cause. The model carries it as a
  parameter; it explains nothing.
- **Hot or cold** is a hand hint per stage. A wrong hint shows up as unexplained time, which is the intended signal.
- **Tracing a call inside a replayed graph** is not verified. The fallback is an eager call after a warm-up loop in
  the same process, with rotated weights.
- **Inline chains** from line-table debug info are not verified on this toolchain (see Timeline).

## My calls (Dung has not decided these; check them)

- The empirical source is the hardware thread trace, not in-kernel stamps.
- Three levels (roof, predicted, empirical) and two gaps (structure loss, unexplained) in place of one "predicted"
  lane.
- Stage, role and loop marks are comments in the kernel source.
- The model is fitted on micro-benchmarks and the pure-read kernel only.
- The tool lives in kforge as `kforge dev roofline`, and the page is a local HTML file.
- The 15 % target for the pure-read hold-out.
- Cases T1, T16, T64 for the first pages.
- The page describes the timed regime (a warmed-up replayed call), in cycles, with microseconds from the trace's own
  clock. (From the builder check.)
- The roof is free of dependencies; a wait is charged to the stage it waited for. (From the builder check.)
- A call-site mark names inlined helper code, through the inline chain. (From the builder check.)
- A hardware cost measured on a MoE kernel by ablation may be used when it is labelled. (From the builder check.)

## Left to the builder

Module layout and names, the event table's storage format, the simulator's internal structure, how the charts are
drawn, the exact stage list for each MoE kernel, the fixture for the tests, and the fitting method for the
memory-stream parameters.
