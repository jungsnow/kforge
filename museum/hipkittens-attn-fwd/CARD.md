+++
title = "HipKittens attention forward (8-wave ping-pong, gfx950)"
slug = "hipkittens-attn-fwd"
repo = "https://github.com/HazyResearch/HipKittens"
commit = "8cde3dd146bd1c4be78023b582c1f4375c48489f"   # main, 2026-10-15; every path:line below refers to it
paths = ["kernels/cdna4/attn/gqa/kernel.cpp", "kernels/cdna4/attn/gqa_causal/kernel.cpp", "kernels/cdna4/attn/gqa_backwards/attn_bkwd_non_causal.cpp", "include/cdna4/ops/warp/memory/tile/global_to_shared.cuh", "include/cdna4/ops/warp/memory/tile/shared_to_register.cuh", "include/cdna4/types/shared/st_shape.cuh"]
license = "MIT"
arch = ["gfx950"]
lang = "hip"
ops = ["attention", "prefill"]
bottleneck = ["compute", "lds-bandwidth", "register-pressure"]
techniques = ["ping-pong-8wave", "interleave-4wave", "sched-barrier", "direct-to-lds", "buffer-load", "lds-swizzle", "lds-double-buffer", "transpose-in-lds", "mfma-32x32x16", "online-softmax", "lazy-rescale", "fp32-accum", "xcd-remap"]
numbers = "1298 TFLOPS, bf16 GQA fwd non-causal B16 H64 HKV8 D128 N8192 (AITER 1281), MI355X, analysis/attn/fwd/benchmark/mi355x_gqa_non_causal_fwd.json"
curated = "2026-10-26, Claude (Opus 5.5) for Dung Thai"
+++

# HipKittens attention forward (8-wave ping-pong, gfx950)

## What it is
Flash-attention forward for MHA and GQA (bf16 in, fp32 softmax, bf16 out plus LSE, head dim 64 or 128, causal or not), written in HIP with the HipKittens (HK) tile library. One 512-thread workgroup per (query head, 256 query rows, batch); each of the 8 waves owns 32 query rows and streams 64-key K/V tiles through double-buffered LDS (`kernels/cdna4/attn/gqa/kernel.cpp:26-30`, `:97`, `:107-108`). Only a gfx950 build exists: neither `kernels/cdna3` nor the `cdna3` branch (5cba0d2) has attention, and HK publishes no MI300X/MI325X attention number. HK says its kernels are now an AITER and a Transformer Engine backend (`README.md:27-28`). It is here as the cleanest open example of the 8-wave ping-pong, LDS-DMA with global-side swizzles, and transposed LDS reads.

## Techniques
### 8-wave ping-pong with a conditional stagger barrier
- **Situation:** MFMA time and load time per tile are of the same order; a wave fits in 256 registers (2 waves per SIMD); all waves of the workgroup stream the same K/V tiles.
- **Action:** two groups of four waves (`stagger = warpid()/4`), one wave per SIMD in each group. Group 1 takes one extra `s_barrier` after the prologue, so the groups run one cluster apart: while one runs a compute cluster (QK or PV MFMAs plus softmax; the PV clusters raise `s_setprio(1)`), the other runs a memory cluster (LDS-DMA of the next K or V tile, LDS-to-VGPR reads, `s_waitcnt`). Every cluster ends with `sched_barrier(0); s_barrier; sched_barrier(0)`. Group 0 takes one extra barrier at the end so the counts match. The hot loop has 8 clusters per 2 KV tiles.
- **Where:** `kernels/cdna4/attn/gqa/kernel.cpp:102`, `:114-115`, `:208-211`, `:228-376`, `:265`, `:289`, `:560-563`
- **Evidence:** GQA non-causal, B16 H64 HKV8 D128, MI355X: 1298 TFLOPS vs AITER 1281 at N=8192, 1000 vs 1032 at N=1024; causal 1216 vs 1205 at N=8192 (`analysis/attn/fwd/benchmark/mi355x_gqa_non_causal_fwd.json`, `mi355x_gqa_causal_fwd.json`; harness `analysis/attn/fwd/benchmark/test_python.py:36-38`, `:61`: FLOPs = 4·B·N²·H·D, halved if causal, 500 warm-ups). Paper Tab. 3 (MI355X): 8-wave vs 4-wave = 3222 vs 3327 TFLOPS FP8 GEMM, 894 vs 1091 MHA backward.
- **Pitfalls:** 2 waves per SIMD cap a wave at 256 registers; the checked-in asm shows 238 VGPRs, 0 AGPRs, no scratch, occupancy 2 (`kernels/cdna4/attn/gqa/kernel-hip-amdgcn-amd-amdhsa-gfx950.s:5694-5707`; the dump may lag kernel.cpp). Keep the two groups' barrier counts equal. `s_barrier` does not drain loads, so every memory cluster has hand-set `vmcnt` values (4 for D=128, 2 for D=64; `kernels/cdna4/attn/gqa/kernel_d64.cpp` differs only there). The kernel asks for 160000 B of dynamic LDS (`kernels/cdna4/attn/gqa/kernel.cpp:99`, `include/cdna4/common/util.cuh:110`) but uses 64 KB; this pins one workgroup per CU.

### Cluster-scoped scheduling hints
- **Situation:** compute clusters mix MFMAs with softmax VALU and `v_exp_f32` (TRANS) work, and the compiler must interleave them instead of bunching them.
- **Action:** after the bulk tile calls, `sched_barrier_exp_pairs<6,3,G>()` and `sched_barrier_pairs<10,5,G>()` emit `sched_group_barrier` runs of "1 MFMA, 3 TRANS" ×6 and "1 MFMA, 5 VALU" ×10 (masks 0x08, 0x400, 0x02). `sched_barrier(0)` fences keep code inside its cluster. The exp2 of each 64×32 score tile is split over two clusters (rows 0-31 at `kernels/cdna4/attn/gqa/kernel.cpp:286`, rows 32-63 at `:241`).
- **Where:** `kernels/cdna4/attn/gqa/kernel.cpp:32-55`, `:246-250`, `:269`, `:285-292`
- **Evidence:** not measured separately; mechanism in paper App. D.4.
- **Pitfalls:** the pair counts fit this tile (32 MFMAs per wave per KV tile). `asm volatile` blocks are opaque to the scheduler (paper App. D.4).

### LDS-DMA with the swizzle applied to the global address
- **Situation:** gfx950; tiles go HBM to LDS without VGPRs, and the LDS tiles must still be swizzled.
- **Action:** `buffer_load_dwordx4 ... lds` writes lane i's 16 B at M0 + 16·i, so the LDS slot is fixed. HK applies the XOR swizzle to each slot's coordinates to find the global element that belongs there. It stores these per-lane byte offsets once in VGPRs (`prefill_swizzled_offsets`). Per tile only scalars change: `SOFF` = tile pointer − tensor base, and `M0` = LDS base (hoisted with `readfirstlane`, bumped with `s_add`). One buffer descriptor per tensor is built before the loop.
- **Where:** `include/cdna4/ops/warp/memory/tile/global_to_shared.cuh:114-177`, `:258-313`; `include/cdna4/ops/warp/memory/util/util.cuh:72-88`, `:117-124`; `kernels/cdna4/attn/gqa/kernel.cpp:117-140`, `:169-174`
- **Evidence:** claimed by paper §3.2.2 and App. D.5. The asm dump has 32 LDS-DMA loads and no `ds_write`.
- **Pitfalls:** 12/16-byte LDS-DMA is gfx950-only (LLVM AMDGPU DMA docs: 1/2/4 bytes, plus 12/16 on gfx950). HK's gfx942 library never uses LDS-DMA (`include/cdna3/ops/warp/memory/tile/global_to_shared.cuh:103-182` stages through VGPRs). The trick needs a self-inverse (XOR) swizzle. With a row stride, `make_srsrc` also sets the descriptor's stride and swizzle-enable bits (`include/cdna4/ops/warp/memory/util/util.cuh:77-85`, used at `kernels/cdna4/attn/gqa/kernel.cpp:123-124`). The repo does not explain these bits; test before you copy them. Buffer offsets are 32-bit.

### Swizzled K read with `ds_read_b128`; V read transposed with `ds_read_b64_tr_b16`
- **Situation:** QK needs K in row layout and PV needs V in column layout, and both arrive row-major from HBM.
- **Action:** a shared tile is a row-major array of fixed subtiles, and the swizzle acts only inside a subtile. So each lane computes one VGPR address per tile, and every other subtile is an immediate `offset:`. K (64×128 bf16, 16 KB) uses 32×32 subtiles with 64-byte rows: row bit 3 swaps the two 32-byte halves and row bit 4 swaps the 16-byte chunks inside them. Reads use `ds_read_b128`. V stays plain row-major in 8×32 subtiles. `ds_read_b64_tr_b16` reads it straight into the column layout that PV needs, so no V^T is written.
- **Where:** `include/cdna4/types/shared/st.cuh:62-85`; `include/cdna4/types/shared/st_shape.cuh:96-113` (K), `:180-206` (V); `include/cdna4/ops/warp/memory/tile/shared_to_register.cuh:60-84` (row reads), `:290-355` (transposed reads); `kernels/cdna4/attn/gqa/kernel.cpp:107-108`, `:215`, `:256`
- **Evidence:** asm dump: 128 `ds_read_b128`, 256 `ds_read_b64_tr_b16`. Paper Tab. 5 (CDNA4, from a rocprofv3 bank-conflict solver): `ds_read_b128` runs in 4 phases of 16 lanes over 64 banks, `ds_read_b64` in 2 phases, `ds_write_b64` in 4 phases over 32 banks (`analysis/paper_experiments/phases/ds_read_b128/bank_results.txt`).
- **Pitfalls:** `ds_read_b64_tr_b16` is gfx950-only (LLVM #117378; absent from `include/cdna3`). The phase table is CDNA4 data. HK's gfx942 tiles use an 8-byte XOR over 128-byte rows with `ds_read_b64` (`include/cdna3/types/shared/st.cuh:98-112`). No single swizzle serves both `ds_write_b64` and `ds_read_b128` (paper App. D.1). Immediate offsets are 16-bit.

### One LDS tile read in two register layouts (backward kernel)
- **Situation:** the same tile is an MFMA operand in both orientations (dO and Q in the backward pass; K = V in MLA).
- **Action:** in the 16×32 subtile swizzle, rows 8-15 swap the two 32-byte halves of their 64-byte row (`offset ^ ((offset%1024)>>9)<<5`). This swizzle is bank-conflict-free for row-layout `ds_read_b128` and for column-layout `ds_read_b64_tr_b16`. The backward kernel loads one `dO` tile as `dO_i` (row) and as `dO_i_col` (column), each from one per-lane address.
- **Where:** `include/cdna4/types/shared/st_shape.cuh:129-145`; `kernels/cdna4/attn/gqa_backwards/attn_bkwd_non_causal.cpp:71-72`, `:242-250`, `:259-276`
- **Evidence:** claimed by paper Fig. 4 and App. D.1; no separate number.
- **Pitfalls:** gfx950-only, because it needs `ds_read_b64_tr_b16`.

### S^T orientation with relabel-only transposes
- **Situation:** you want to chain QK and PV MFMAs without moving data across lanes.
- **Action:** each wave computes S^T = K·Q^T (64 keys × 32 queries) with `v_mfma_f32_32x32x16_bf16`. It converts the fp32 accumulator to bf16 and reinterprets it in place as the B operand of O^T += V^T·P^T. V is loaded in a stride-4 layout (`rt_16x32_4_s`) whose k-order matches. `transpose()` of a register tile only renames base tiles, and O^T becomes O by the same relabel before the store. Column max and sum combine the two lane halves of the 32×32 accumulator with `v_permlane32_swap`.
- **Where:** `kernels/cdna4/attn/gqa/kernel.cpp:87-91`, `:153-158`, `:199`, `:239-245`, `:266`, `:565-567`; `include/cdna4/ops/warp/register/tile/mma.cuh:42-56`, `:581-618`; `include/cdna4/ops/warp/register/tile/conversions.cuh:110-127`; `include/cdna4/ops/warp/register/tile/reductions.cuh:248-300`
- **Evidence:** asm dump: 256 `v_mfma_f32_32x32x16_bf16`, 192 `v_cvt_pk_bf16_f32`, and only 16 cross-lane ops (all `v_permlane32_swap_b32`).
- **Pitfalls:** `v_mfma_f32_32x32x16_bf16` and `v_permlane32_swap` are gfx950-only (LLVM added `v_permlane16/32_swap` for gfx950). The reinterpret at `kernels/cdna4/attn/gqa/kernel.cpp:245` depends on the CDNA4 32×32 accumulator layout.

### Lazy rescale with a wave-uniform vote
- **Situation:** online softmax where most KV tiles raise the running max only a little.
- **Action:** Q is pre-scaled by softmax_scale·log2(e), so scores go straight into `exp2`. After each new column max, every lane checks `new − old ≤ 8` (log2 units, a factor of 256), and one `__all` vote makes the branch wave-uniform. If all lanes pass, the old max stays and the O and l rescales are skipped. If not, O is rescaled at once and l in the next cluster (`pending_scale`).
- **Where:** `kernels/cdna4/attn/gqa/kernel.cpp:68-85`, `:145`, `:181`, `:225`, `:235-237`, `:268-281`
- **Evidence:** not measured in the repo; the threshold comes from FlashAttention's SM100 kernel (comment at `kernels/cdna4/attn/gqa/kernel.cpp:68`).
- **Pitfalls:** unnormalized P can reach 2^8 before the final divide. The causal copy's comment says "scale factor < 2^-4" but its code uses 8.0 (`kernels/cdna4/attn/gqa_causal/kernel.cpp:69`).

### XCD-aware head order for GQA
- **Situation:** several query heads share one KV head, and the grid can be ordered so that they share an L2.
- **Action:** grid.x = query heads, and `head_idx = (bx % H_KV)·GROUP + bx / H_KV`. With round-robin XCD dispatch and gridDim.x a multiple of 8, block bx runs on XCD bx mod 8. When H_KV = 8 that is its KV head, so all query heads of one KV head use one XCD's 4 MB L2.
- **Where:** `kernels/cdna4/attn/gqa/kernel.cpp:97`, `:110-112`
- **Evidence:** not measured for attention. Paper §3.4 gives the round-robin dispatch and the miss costs (L2 300 ns, LLC 500 ns).
- **Pitfalls:** for MHA it is the identity. The benchmark copy uses `(bx % GROUP)·GROUP + bx / GROUP` (`analysis/attn/fwd/benchmark/attn_fwd_non_causal.cpp:109`), which is equal only when GROUP = H_KV. It breaks when the linear block id mod 8 ≠ bx mod 8.

### 4-wave interleave with pinned registers (backward kernel)
- **Situation:** register-heavy, imbalanced kernels where one wave per SIMD needs all 512 registers and MFMA inputs must come from AGPRs.
- **Action:** 4 waves with `launch_bounds(256, 1)`. Every tile is pinned to explicit VGPR/AGPR ranges (`art<...>`, `clobber`), so HIPCC cannot insert `v_accvgpr_read` copies. The hot loop interleaves single MFMAs by hand with 1-2 `ds_read`s, VALU ops and `s_waitcnt lgkmcnt(N)`.
- **Where:** `kernels/cdna4/attn/gqa_backwards/attn_bkwd_non_causal.cpp:30`, `:48`, `:78-121`, `:204-285`
- **Evidence:** paper Tab. 1, MHA non-causal backward B16 H16 D128, N=8192 (GPU not stated; the paper's main GPU is MI355X): 909 TFLOPS → 1091 with pinned registers, AITER assembly 1169.
- **Pitfalls:** the hot loop is 989 lines vs 331 for the 8-wave version (Tab. 3).

### Causal: diagonal-only masking and a per-workgroup trip count
- **Situation:** causal or ragged key ranges where only a few tiles need a mask.
- **Action:** each workgroup stops at the KV tile that covers its last query row. Masking runs only on tiles that cross the diagonal (a `__builtin_expect` branch). The mask uses one relative-position VGPR per lane and `v_cmp_lt_i32` + `v_cndmask` against immediates {0,1,2,3,8,9,10,11,16,...}, which encode the row order of the 32×32 accumulator.
- **Where:** `kernels/cdna4/attn/gqa_causal/kernel.cpp:94-168`, `:223-228`, `:286-292`
- **Evidence:** causal GQA N=8192 on MI355X: 1216 TFLOPS vs AITER 1205 (`mi355x_gqa_causal_fwd.json`).
- **Pitfalls:** the immediates are tied to the CDNA4 32×32 C layout. Work per workgroup is unequal and the grid is not reordered.

## Transfer to CDNA3 / CDNA4
**Carries to gfx942 (MI300X: 64 KB LDS, 38 CUs per XCD, `include/cdna3/common/util.cuh:128-132`):** the 8-wave ping-pong, cluster fences, `s_setprio`, `sched_group_barrier` pairs (retune the counts to gfx942 MFMA latencies), the vote-based lazy rescale, relabel transposes, XCD ordering and diagonal-only masks. HK itself runs the 8-wave schedule on gfx942 in its MI325X GEMM, with one LDS stage and VGPR staging (card `hipkittens-gemm`). HK's gfx942 library wraps only `v_mfma_f32_16x16x16bf16_1k` (`include/cdna3/ops/warp/register/tile/mma.cuh:28-40`).

**Needs gfx950:** `ds_read_b64_tr_b16`, 16-byte LDS-DMA, `v_mfma_f32_32x32x16_bf16`, `v_permlane32_swap`, and the 160 KB LDS.

**MV-5243 (GLM-5.3-Flash sparse MLA prefill, gfx942).** The op does 64 heads × 2 FLOP × 2 products per gathered bf16 element = 128 FLOP/byte. MI300X's ridge is about 1307 TFLOPS (AMD spec) / 4.06 TB/s (kforge measurement) ≈ 320 FLOP/byte, so at full HBM speed the MFMA pipe is less than 40 % busy. In HK's terms (paper §3.3.2) the workload is imbalanced and memory-leaning: the current 4-wave design is the pattern HK recommends for that case. The 8-wave pays only if the second wave hides gather latency (index load, then row load). Derived numbers below are arithmetic from the stated shapes, not HK measurements. Candidates, most likely first:
1. **Per-row scalar offsets for the gather** (adapts `include/cdna4/ops/warp/memory/tile/global_to_shared.cuh:258-313`). One 512-dim bf16 row is 1 KB = 64 lanes × 16 B, so one `buffer_load_dwordx4` per wave loads one row. Use a constant per-lane `voffset` and a precomputed swizzled LDS address. Set `soffset` = row id × 1024, taken from an `s_load` of the index list. This needs no per-load VALU and works on gfx942 through the VGPR path. Pools above 4 GB need a descriptor rebase.
2. **32 heads per wave with `v_mfma_f32_32x32x8bf16_1k`**, the analog of HK's 32 query rows per wave. It halves the LDS bytes per MFMA FLOP: HK reads 32 KB of K+V per 1.05 MFLOP per wave per tile; MV-5243 now reads 32 KB per 0.52 MFLOP. That counts under the power cap seen in MV-5244. A 32×32 MFMA needs 32-key tiles, and K + V^T for 32 keys fill all 64 KB of gfx942 LDS. So double buffering moves to VGPRs, as in HK's MI325X GEMM. In S^T orientation, register group j of the 32×32 accumulator (rows 8j + 4·(lane/32) + 0..3) is already the B operand of the PV MFMA for keys 8j..8j+7, so no shuffle is needed. This is derived from the MFMA layouts, not taken from HK code.
3. **8-wave ping-pong** (`kernels/cdna4/attn/gqa/kernel.cpp:114-115`, `:208-211`, `:560-563`). 256 registers per wave cannot hold O^T for 16 heads × 512 dims (128 fp32) plus Q^T (64) plus operands with margin. The "8 waves × 16 heads × 256 dims" split fits, but it must either split the QK contraction across two waves (exchange 1 KB of partial S^T per 16-key tile through LDS) or compute QK twice.
4. **Cluster-scoped `sched_group_barrier` pairs** (`kernels/cdna4/attn/gqa/kernel.cpp:41-55`, `:246-247`) keep softmax VALU and exp work under the MFMAs. They are cheap to try on the current kernel.
5. **XCD chunk tuning** (`kernels/cdna4/attn/gqa/kernel.cpp:110`; Tab. 4 numbers in `hipkittens-gemm`). At 8K context the pool is about 8 MB per sequence (8192 rows × 1 KB), far below the 256 MB MALL (AMD spec). So the paper's model, bandwidth = LLC BW × LLC hit + L2 BW × L2 hit, applies. Sweep the number of consecutive query rows per XCD instead of maximizing L2 hits alone.

For a gfx950 port: store K = V once. Read it with `ds_read_b128` for QK and `ds_read_b64_tr_b16` for PV (the backward pattern above). This halves the LDS writes (now K + V^T = 32 KB per 16-key tile). LDS-DMA fits a row gather naturally: the LDS slot is fixed per lane, and the per-lane global offset is free. gfx942 also has 4-byte LDS-DMA (LLVM DMA docs), but HK does not use it, and a 1 KB row would take 4 instructions. HK reports no power or clock data. Its numbers are mean TFLOPS over 100 runs after 500 warm-ups.

## Excerpt
`kernels/cdna4/attn/gqa/kernel.cpp:208-211` and `:228-261` (MIT License, Copyright (c) 2024 HazyResearch). Compute cluster 0, then memory cluster 1.
```cpp
    if (stagger) {
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_s_barrier();
    }
    // ... (lines 212-227: K1 to registers, K2/V1 LDS-DMA, waits) ...
    // hot loop
    #pragma unroll 2
    for (int j = 3; j < num_tiles - 1; j += 2) {
        // Cluster 0:
        //      QK1
        zero(att_block[1]);
        transpose(k_reg_transposed, k_reg);
        if (pending_scale) {
            mul(norm_vec, norm_vec, scale_vec);
        }
        mma_AtB(att_block[1], k_reg_transposed, q_reg_transposed, att_block[1]);
        copy(subtile_inplace<32>(att_block_bf16, 0), subtile_inplace<32>(att_block[0], 0));
        //      Finish softmax for QK0
        exp2(att_block[0].tiles[1][0], att_block[0].tiles[1][0]);
        col_sum(norm_vec, att_block[0], norm_vec);
        // copy(att_block_bf16, att_block[0]);
        copy(subtile_inplace<32>(att_block_bf16, 1), subtile_inplace<32>(att_block[0], 1));
        att_block_bf16_in = *reinterpret_cast<attn_tile<D, bf16, col_l, rt_16x32_4_s>*>(&att_block_bf16);
        sched_barrier_exp_pairs<6, 3, 1>();
        sched_barrier_pairs<10, 5, 1>();
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_sched_barrier(0);

        // Cluster 1:
        //      Load K3 into shared
        G::load<1, false>(k_smem[1], g.Kg, {batch_idx, j, head_idx_kv, 0}, swizzled_offsets_K, k_srsrc_base, k_base, k_lds_base_1);
        //      Load V0 into registers
        load(v_reg, v_smem[0]);
        asm volatile("s_waitcnt lgkmcnt(0)");
        asm volatile("s_waitcnt vmcnt(4)");
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_sched_barrier(0);
```
