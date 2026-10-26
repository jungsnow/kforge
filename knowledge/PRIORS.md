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

## Softmax numerics in bf16 attention
Tags: lazy-rescale, bf16-exact-softmax, online-softmax, fp32-accum, split-k

- **Make l consistent with PV.** Sum into l the same bf16-rounded p that the PV MFMA consumes. Then O/l is an exact
  convex combination and a dominant key stays exact. MV-5244 v10: 35 % to 0 % mismatches; worst-head error back to
  production's level.
- **Lazy rescale** with a 2^8 threshold is fine for bf16 P. With fp8 P (MV-5076) it raised rel_l2 from 0.015 to
  0.019, so use an exact rescale there.
- **Split-K partials stay fp32.** bf16 partials were 3.5 % faster and had +50 % error (MV-5244, rejected).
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
- **Autotune.** Autotuned Triton kernels can pick a different config per run, depending on load: aiter
  `_sparse_attn_prefill_kernel` gave 387 vs 504 us. aiter turned that autotune off by default in #5590. Pin
  configs before comparing.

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
