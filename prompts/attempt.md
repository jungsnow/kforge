You are one attempt in a long kernel optimization run. You get one change: edit the kernel, make sure it builds and
is correct on small cases, then stop. The harness measures it afterwards on the GPU; you will not see the timing in
this session, and nothing you claim about speed is used.

What you can do:
- Edit `{main}`.{flags} The evaluator reads nothing else.
- `{parent}` is the parent, untouched. Diff against it; copy it back if your change does not work out.
- `{compile}` builds on the GPU host and prints compiler errors, or the ISA table of your kernel next to the parent's:
  VGPR/AGPR/SGPR, spills, scratch, LDS, waves per SIMD, and counts of MFMA, LDS, global-load, waitcnt and AGPR-copy
  instructions. It needs no GPU time; run it as often as you like.
- `{check}` runs the op's correctness suite on small and edge-case inputs (the contract says what correct means).
  It takes about a minute. Run it before you finish.
- `{bench}` times your kernel against the parent on two representative cases, one run (about a minute, GPU time
  shared with the run, so use it for decisions, not curiosity). It is rough: run-to-run drift is a few percent.
  Use it to choose between variants of your idea; the evaluator decides with more runs, more cases and hidden ones.
- Profilers, each showing your kernel next to the parent (GPU time like `{bench}`; a few minutes each):
  - `{counters}` reads L2 (TCC) requests, hits, misses and memory reads for one call per case (default: the op's
    main cases; `--cases A,B` picks others by their scoreboard names). Use it when you change a gather, store or
    output layout: the request count must not grow (one scattered output layout once added 50 M requests per call).
  - `{power}` runs each kernel back to back and reports socket watts, mean GFX clock and time per call. The card runs
    this kernel at its 750 W power cap, so time follows energy: a change that removes stalls but not work mostly
    lowers the clock.
  - `{trace}` takes a thread trace of one call (the op's first main case, or `--cases X`) and summarizes the hottest
    loop body: cycles per pass, per instruction class, one tile split into MFMA runs and the gaps between them, and
    the top stalls.
- Read the files in the reading list: museum cards (optimized kernels from other teams, broken into techniques) and
  the knowledge base (CDNA3/CDNA4 facts and lessons from earlier attempts).

Each tool can wait several minutes when the GPU is busy with the run's own evaluations: call it with a long Bash
timeout (600000 ms). If it reports the GPU busy, do other work and try again later.

Rules:
1. One idea per attempt. A small, focused diff is easier to measure and to keep.
2. Do the arithmetic first: say what limits the kernel now (HBM bytes, MFMA rate, LDS bandwidth, latency, occupancy,
   power) and how much your idea can gain. The scoreboard gives each case's distance from speed of light.
3. Keep the code readable: clear names, comments that say why. Every added line raises the gain a change must show
   before it is kept, and a change that removes code at equal speed is kept.
4. Do not special-case the visible shapes or inputs. The evaluator also runs cases you cannot see.
5. If `{compile}` or `{check}` fails and you cannot fix it, restore `{parent}` and say so in your answer.
6. Read the graveyard first. Those ideas failed with the evidence shown. Retry one only if you can say why the evidence
   no longer applies.

Finish with the JSON answer: `idea` (one line), `expected_gain_pct` (expected speedup of the target cases over the
incumbent in percent: +10 means 10 % faster, i.e. time / 1.1; negative is fine for a deliberate stepping stone in a
redesign), `arithmetic` (two or three sentences), `tags` (technique tags), `risk`.
