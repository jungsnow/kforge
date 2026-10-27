# Priors: CDNA3 / CDNA4 facts and rules

Hand-curated from Dung's measurements and reviews, 2026-09 to 2026-10. Each section has tags; the harness picks
sections by tag for an attempt's reading list. A fact keeps its source and date. When a run disproves one, fix it
here and say what measured otherwise. Learned lessons from runs go to `lessons/`, not here.

## MI300X (gfx942) budget
Tags: gfx942, occupancy, memory, compute, register-pressure, lds-bandwidth, xcd-remap

- **Layout.** 304 CUs in 8 XCDs (38 CUs each). Each XCD has a 4 MB L2; all share a 256 MB Infinity Cache (MALL).
  Workgroup i is dispatched to XCD i % 8.
- **Per CU.** 64 KB of LDS and 4 SIMDs. Per SIMD: 512 VGPR+AGPR per lane, allocated in 8-register granules, at most
  8 waves. Wave64. So a 256-thread workgroup at more than 256 registers per lane runs 1 wave per SIMD.
- **Peaks.** Measured on tw031 (MV-5181 `measured_peaks.json`): 4.06 TB/s HBM and 614 TFLOPS bf16, so the ridge is
  about 151 FLOP/B. The spec sheet says 5.3 TB/s and 1307 TFLOPS dense bf16; those are hard ceilings, not targets.
- **MFMA bf16.** `v_mfma_f32_16x16x16bf16_1k` and `v_mfma_f32_32x32x8bf16_1k`. Free fma slots per MFMA in the same
  wave: 2 for 16x16x16 and 5 for 32x32x8 (VALU/MFMA study, 2026-10-07).

## MI355X (gfx950) differences
Tags: gfx950, compute, mfma-16x16x32, mfma-32x32x16, direct-to-lds, transpose-in-lds

- **Layout.** 256 CUs at 2.4 GHz and 160 KB of LDS per CU.
- **CDNA3 MFMA shapes run at half the CDNA4 peak.** The full-rate bf16 shapes are 16x16x32 and 32x32x16 (2.5 PF).
- **FP8 rates.** The old fp8 instructions run at bf16 speed. FP8's 5 PF needs the F8F6F4 instructions (16x16x128,
  32x32x64). F8F6F4 takes FP8 cycles if either side is FP8, so a8w4 runs at the FP8 rate (ISA guide, 2025-08-05).
- **New memory and data-movement instructions.**
  - Direct HBM-to-LDS loads of 12 or 16 bytes per lane (gfx942 has only 4).
  - `ds_read_b64_tr_b16`: transposed LDS reads.
  - `v_permlane16/32_swap`.
- **Clock noise.** Clocks vary about ±14 % (FlyDSL `llvm` skill). Take the median of several runs and interleave A/B.

## The power cap shapes the schedule
Tags: power, occupancy, split-k, persistent-kernel, gfx942

- **MV-5244, mi300-9, 750 W.** The clock fell from 1.93 to 1.56 GHz as busy CUs went from 192 to 304.
  - About 258 busy CUs was the fastest point.
  - Stream-K over all 304 CUs was slower.
  - A read-only gather of the same rows reached 4.9 TB/s, so HBM was not the limit.
- **Energy per tile matters:** MFMA work plus LDS reads. Fewer LDS bytes per MFMA FLOP, as with 32x32 shapes or
  more heads per wave, can buy clock.
- **A/B on a power-capped GPU:** interleave the order, and compare in the same process. GEAK v4.2 learned card
  `a-b-protocol-and-oracle-confounds-on-a-power-capped-gpu`.
- **MV-5243 (mi300-9, 2026-10-27): the kernel sits at the 750 W cap at ~1.41-1.55 GHz**, so time follows energy per
  call. A hand software-pipelined loop cut cycles per tile 11 % in a thread trace yet ran 2.5 % faster; fewer CUs
  (288 / 256 / 240 of 304) gave 0.97 / 0.91 / 0.87x. Check with `amd-smi metric --power --clock` (average only the
  `CLK:` lines under `GFX_n:`) before optimizing for latency.
- **Same kernel, same 750 W cap, two nodes 4-7 % apart** (MV-5243, d7's same-.so kit, 2026-10-28). The same
  prefill `.so` ran 7.4 % faster at P8K_s20 and 4.3 % faster at P100k_s20 on mi300-7 GPU 2 than on mi300-9 GPU 5.
  Both sat at 750 W, but mi300-7 ran a *lower* mean GFX clock: 1513 vs 1605 MHz at P8K, 1335 vs 1490 MHz at P100k.
  That is 13-14 % fewer core cycles per call, so the memory side sets the time. On mi300-7 the SMU kept MEM / FCLK
  at their lowest levels at P8K (900 / 1300 MHz, 87 % L2 hits) and at their top levels at P100k (1300 / 1800 MHz).
  The checkpoint 08 / 04 ratio moved too: 1.076x on GPU 5 vs 1.09x on mi300-7 at P8K. Measure on the node that
  serves production, and sample loaded seconds only: averages that include the process start-up read ~610 W.
  GPU 5 at P8K also sat at MEM 900 / FCLK 1300 (`amd-smi metric --clock`, loaded seconds), so the fabric and HBM
  clocks do not explain the gap. Neither does the co-tenant: on mi300-7 another process holding 81 % of VRAM cost
  0.1-0.3 % (d7), and on mi300-9 GPU 5 with no other process at all checkpoint 08 timed 9260 us at P8K, the same as
  with the co-tenant's 59 % (9264 us). Left: firmware or silicon.
- **Two memory power states at the cap** (mi300-9 GPU 5, empty, 2026-10-28, `kforge dev power` + `amd-smi metric
  --clock` per loaded second). The SMU runs MEM / FCLK either at 900 / 1300 or at 1300 / 1800 MHz, picked per
  workload. The high state costs ~4 % of GFX clock under the 750 W cap. At P100k_s20, checkpoint 08 landed in the high
  state (GFX 1444 MHz, 11640 us) and 04 in the low state (GFX 1503 MHz, 11459 us): 08 was 0.984x of 04, where an
  earlier run had it 1.018x. A warm-loop A/B at the cap can flip on which state each kernel lands in. The cache-cold
  harness did not flip: on mi300-7 it had 08 at 1.06-1.11x of 04 over P100k s20-s24 (d7), and the E2E agreed. Record
  MEM and FCLK with every power comparison, and trust cache-cold harness timings (A/A noise 0.2 %) over warm loops.
- **Measure energy shares with ablations** (remove one component, time it against the full kernel in one process).
  Caveat: when an ablation freezes the data (no gathers, no stores), MFMA and LDS stop toggling and draw less, so
  the measured share is an upper bound for that component.
- **Balance work across XCDs.** Idle XCDs do not hand their power to busy ones fast enough: giving rows to XCDs in
  round-robin blocks of 32 instead of contiguous ranges was +17.5 % at P8K (requests that start at position 0 have
  short first rows) and +2 % at P100k.
- **Longest rows first.** Running each XCD's rows in reverse order (a chunk's short rows last, longest first) was
  +2.1 % at P8K and 0 at P100k (MV-5243, 2026-10-27): in the forward order the long rows ran last, staggered, and
  the kernel ended on a ragged row of idle CUs.
- **At the cap, hiding latency pays a fraction and can lose** (MV-5243 dim-split kernel, 2026-10-27). Paid: running
  the wave's own PV MFMAs around an LDS-exchange barrier (+2.2 %); trimming VALU on the exposed path between the
  last S MFMA and the exchange write (+1.8 %, vs ~0.7 % for the same trim when it was not exposed). Lost: spreading
  the refill loads over MFMAs (0.98-0.99x), reading the next tile's first K fragments before the refill burst
  (0.99x), and software-pipelining PV under the softmax (0.99x, with 153 AGPR copies). Taking V^T out of LDS
  (-45 % LDS bytes per tile) raised the clock 4.5 % (1498 -> 1570 MHz at P100k).

## Compiler flags and register allocation
Tags: mfma-vgpr-form, register-pressure, gfx942, register-ring-prefetch

- **`-mllvm -amdgpu-mfma-vgpr-form=1`** keeps MFMA operands in VGPRs.
  - MV-5244: 256+240 registers became 256+109, the depth-3 ring spills disappeared, 5-7 % faster, bit-identical.
  - MV-5076: 483 registers became 355.
  - aiter's default JIT flags do not include it.
  - aiter loads an existing module `.so` without checking its flags, so delete it after a flag change.
- **An `if` around prefetch loads** makes the compiler merge buffers and emit `s_waitcnt vmcnt(0)`, which drains the
  ring. Issue loads unconditionally and clamp the indices (MV-5244, MV-5076).
- **Scalar loads of per-tile row ids** serialize on `lgkmcnt(0)`. Keep the ids in VGPRs (`readlane`) or vector-load
  them tiles ahead.
- **What spilled:**
  - batching all K and V LDS reads of a tile;
  - a merge fused into the main kernel (150 to 215 us).

  Read the ISA table after every structural change.
- **Prove that a flag reached the ISA:** compare the ISA with and without it, and add a misspelled negative control
  (FlyDSL `llvm` skill).

## VALU and MFMA co-execution
Tags: compute, sched-barrier, mfma-16x16x16, mfma-32x32x8, lazy-rescale

- **Cost.** One MFMA plus k VALU ops in the same wave costs `4 * max(P, m + slots)`. On gfx942, m = 1 and exp takes
  4 slots (study 2026-10-07).
- **No co-execution** with an XDL MFMA for packed-FP32 ops (`v_pk_fma_f32` and friends) or `v_dot2`: each costs
  +12 cycles. Keep softmax math scalar fp32 next to MFMAs.
- **No hardware interlocks** on MFMA results. The compiler pads the wait, which is why hand-placed reads look
  "slow".
- **Arbitration.** Among MFMA waves of one SIMD, the oldest goes first.

## Gathers and L2
Tags: gather, memory, buffer-load, xcd-remap, kv-reuse-across-heads

- **Gather pattern** (MV-5076, 576-B rows):
  - 32 rows × 32 B per instruction: 2.4 TB/s;
  - 16 rows × 64 B: 3.0 TB/s;
  - whole rows: 3.4-3.5 TB/s.

  Deeper prefetch does not fix a scattered pattern, because the loads stall at issue.
- **One row per wave.** A 1 KB bf16 latent row is exactly 64 lanes × 16 B: one `dwordx4` per wave per row.
- **XCD locality.** An XCD-aware blockIdx remap cut prefill load time from 290 to 127 us (MV-5076).
  - Rows of one request share most of their keys, so keep them on one XCD.
  - HipKittens found that tuning L2 alone can lose to the MALL (museum/hipkittens-gemm).
- **Large pools.** The GLM-5.3-Flash pool is about 9.4 GB per layer, so byte offsets pass 2^31. Use 64-bit
  addressing. buffer_load needs a base split above 2 GiB.
- **MV-5243 at 100K (estimate, 2026-10-27).** One 16384-row chunk makes ~33.5 M row gathers over roughly 100 K
  unique KV rows (~100 MB). Each unique row is reused ~300 times, and the set fits the 256 MB Infinity Cache, so
  most gathers can be served from it. The 1 GB output written per chunk competes with that set; keep it out of the
  caches if you can (non-temporal stores, untested).

- **Sorted gathers buy L2 hits only while rows run in lockstep** (MV-5243). Visiting each wave's key groups in
  bucketed row-id order raised P100k_s20 L2 hits from 17 % to 50 % (+4 %): all its rows have 2048 keys, so the 38
  rows an XCD runs together sweep the pool in step. At P8K, short rows finish early and refill out of phase, so the
  same sort changed nothing (76 % hits either way). 32 buckets beat 64 (0.993x); 16 was +0.4 % on top.
- **Check write coalescing whenever the output layout changes** (MV-5243, 2026-10-27). An epilogue whose store
  instructions wrote 64 scattered 16-B pieces (the 4 lanes of a head 64 B apart) added 50 M L2 requests per call
  (TCC_REQ 298 -> 348 M) and, at P100k, 41 M fabric reads for the partial lines: 0.93x. Permuting which 16-B chunk
  each lane gathers, so that each store instruction writes 64 contiguous bytes per head, restored parity. Read
  TCC_REQ with rocprofv3 before and after any layout change.
- **Cross-workgroup sync costs a whole XCD's L2 on gfx942** (MV-5244 session, 2026-10-28): merging 2-way split-K
  partials inside the main kernel (a per-row counter, the second workgroup combines) lost 20-60 %. An agent-scope
  acquire load in a spin invalidates the XCD's L2 on every iteration (8K trace 149.5 -> 237.5 us at ~600 W); even a
  relaxed spin with one acquire and a release-only fence cost +30 us, because the release is a `buffer_wbl2` that
  writes back the whole XCD L2 and the acquire a `buffer_inv`. Keep split-K merges in a separate kernel; only a
  same-XCD pairing with L1-bypass loads and no fences might work (inline-asm cache bits).
- **Partial-output stores count too** (MV-5244 session, 2026-10-28): the decode kernel's fp32 split partials stored as
  16 B per lane with 64 B per head per instruction made 7.4e5 DRAM write requests (64 B) at the 8K trace config,
  +40 % against the dim-split kernel's 32-B-per-lane pattern (5.3e5). Count write requests too, not only reads.
- **Per-lane 64-bit gather addresses** (each dwordx4 covering 4 rows x 256 B) stall ~80-110 cycles per load at issue
  when a CU's 16 loads arrive together (~10 with an SGPR base). Buffer loads with 32-bit offsets ran no faster, so
  the stall is not where the time goes.
- **Cache-policy bits on gathers lost** (MV-5243): buffer loads with sc0 / nt / sc1 gave 0.985 / 0.80 / 0.86x at
  100K against plain global loads; nt streams evict the reused working set.

## Softmax numerics in bf16 attention
Tags: lazy-rescale, bf16-exact-softmax, online-softmax, fp32-accum, split-k

- **Make l consistent with PV.** Sum into l the same bf16-rounded p that the PV MFMA consumes. Then O/l is an exact
  convex combination and a dominant key stays exact. MV-5244 v10: 35 % to 0 % mismatches; worst-head error back to
  production's level.
- **Lazy rescale** with a 2^8 threshold is fine for bf16 P. With fp8 P (MV-5076) it raised rel_l2 from 0.015 to
  0.019, so use an exact rescale there.
- **Split-K partials in fp16, not fp32 or bf16** (MV-5244 session, k17, mi300-8 GPU 7, 2026-10-28). Halving the
  partial traffic paid +6.6 % at both decode trace configs cold (8K 150.3 -> 140.9 us, 100K 152.1 -> 142.5 us),
  +3.5-10 % at every split size (S = 1 unchanged) and +12 % in a sustained loop at the 750 W cap. Mean head error
  rose ~1 % (1.98e-6 -> 2.00e-6). bf16 partials, the same bytes, were 3.5 % faster with +50 % error (rejected).
  fp16 tops out at 65504: store each split's O already divided by its own l (then |O| <= max |v|). Raw sums of p * v
  over a flat 2048-key split can overflow.
- **LDS exchange between lanes of one wave** needs `fence(wavefront)` plus a wave barrier. Without them the compiler
  reused stale V^T loads (MV-5076).

## fp8 formats differ per architecture
Tags: quant, gfx942, gfx950

- **Formats.** gfx942 MFMA fp8 is FNUZ (e4m3fnuz, max 240); gfx950 is OCP (e4m3fn, max 448).
- **Converting OCP to FNUZ.** Reinterpreting the bytes halves the values. The OCP negative zero `0x80` reads as NaN
  in FNUZ, so scrub it.
- **Bugs found this way:**
  - vLLM's DSv4.1 indexer writes OCP on gfx942 while the reader expects FNUZ (2026-10-26).
  - The kforge curator found, by reading only, that SGLang's TileLang DSv4 kernel decodes OCP on gfx942 at
    08f15e76.

## Measurement traps
Tags: launch, measurement, power

- **Small kernels.** Eager back-to-back timing measures 20-25 us of host launch cost. Time decode-size kernels
  inside a CUDA graph.
- **The MV-5181 harness** (aiter perftest) sums GPU device time, cache-cold: it rotates at least 1 GiB of inputs,
  needs at least 31 iterations for the IQR filter, and refuses `AITER_LOG_MORE`. Candidate and baseline go in one
  process.
- **That harness's tolerance** (cos diff ≤ 1e-4 over the output) does not catch a 1 % scale error on the output.
  The per-(row, head) bound of about 1e-5 does.
- **Eager tuners and grid swizzles.** An eager tuner's ranking of grid-swizzle variants can invert under graph
  replay: aiter fmoe `_xcd4` rows were 1.8-4.3x slower in replay at decode sizes.
- **Shared nodes.** Gate on VRAM and busy % at launch, not minutes before. Chip-wide SQ counters include co-tenants.
- **Output buffer placement** (mi300-9, 2026-10-27): at P100k_s20, the same kernel measured 13.08-13.54 ms with
  four separate output buffers and 12.60-12.65 ms with one shared buffer. kforge's MV-5243 evaluator gives the
  candidate and the incumbent the same buffer for that reason. 8K was unaffected.
- **A/A offsets that last one job** (kforge mv5244-a, mi300-8 GPU 5, 2026-10-28). Two A/A calibrations of the same
  decode kernel, 5 runs each, showed per-case offsets that held in every run of a job and moved between jobs:
  D100k_B1 -2.1 % (all 5 runs) in the first, the D100k trace config +1.3 % (all 5 runs) in the second. One job's
  per-case noise estimate swung 0.9-4.4 % for the same case. More runs in a job do not remove such an offset. The
  geomean over target cases cancels part of it (objective medians -0.3 % and +0.4 %), so keep the bar well above it.
- **Autotune.** Autotuned Triton kernels can pick a different config per run, depending on load: aiter
  `_sparse_attn_prefill_kernel` gave 387 vs 504 us. aiter turned that autotune off by default in #5590. Pin
  configs before comparing.

## Compiler traps in hand-scheduled HIP loops
Tags: sched-barrier, compute, register-pressure, gfx942

- **sched_barrier does not pin pure MFMA intrinsics.** Instruction selection (and MachineSink) can move MFMAs and
  their softmax inputs across `__builtin_amdgcn_sched_barrier` to the end of a large basic block; MV-5243's
  pipelined loop came out with all 32 PV MFMAs after the reads. Phases stayed put only when separated by a real
  uniform branch (a block fence), with `asm volatile("" :: "v"(x))` uses to stop sinking, and with
  `__builtin_amdgcn_sched_group_barrier` patterns (whose arguments must be literal constants) inside each block.
- **Conditional refill loads break vmcnt accounting.** If an unrolled iteration's loads sit inside `if (tile < n)`,
  the waitcnt pass must assume they may not have been issued and waits for everything (`s_waitcnt vmcnt(0..3)`
  before the next store). Issue every load on every path (tiles past the end re-read a valid row) and leave the
  loop by a `goto` past its end, so no merge point inside the loop sees two load histories. MV-5243 hit it again on
  10-27: refill loads moved into compute_tile with an `else` branch issuing them past the row end produced
  vmcnt(2/1/0) at every S-phase start; the goto exit removed them.
- **Arch VGPRs cap at 256 per wave on gfx942**; past that the compiler parks values in AGPRs and pays
  `v_accvgpr` copies, which can also force early vmcnt waits on ring registers. With `.vgpr_count` already
  including the AGPRs, 290 total means 256 VGPR + 34 AGPR.

## Inspecting a build
Tags: register-pressure, occupancy, measurement

- **From the build.** `-save-temps` leaves the device `.s`. Its `.amdgpu_metadata` block gives VGPR, AGPR and SGPR
  counts, spills, LDS and scratch; `kforge ./compile` prints them.
- **From a `.so`:**
  1. `llvm-objcopy --dump-section .hip_fatbin=x lib.so /dev/null` (give `/dev/null` as the output, or it rewrites
     the `.so` in place);
  2. split the dump on `__CLANG_OFFLOAD_BUNDLE__`;
  3. `clang-offload-bundler --unbundle`;
  4. `llvm-readelf --notes`.

  aiter JIT device code lives in `module_X_0.so`.
- **Thread trace.** rocprofv3 1.3.2 with decoder 0.1.6 works on the mi300-9 pod and gives stall breakdowns per
  instruction (FlyDSL `kernel-trace-analysis` skill).
