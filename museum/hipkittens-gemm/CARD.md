+++
title = "HipKittens BF16/FP8 GEMMs (8-wave on gfx942 and gfx950, 4-wave interleave, chiplet swizzle)"
slug = "hipkittens-gemm"
repo = "https://github.com/HazyResearch/HipKittens"
commit = "8cde3dd146bd1c4be78023b582c1f4375c48489f"   # main, 2026-10-15; every path:line below refers to it
paths = ["analysis/bf16_gemm/mi325x/kernel_8192.cpp", "kernels/cdna4/gemm/bf16fp32/256_256_64_32_with16x32.cpp", "kernels/cdna4/gemm/fp8fp32/FP8_4wave/4_wave.cu", "include/cdna4/common/util.cuh", "include/cdna3/ops/warp/memory/tile/global_to_shared.cuh"]
license = "MIT"
arch = ["gfx942", "gfx950"]
lang = "hip"
ops = ["gemm"]
bottleneck = ["compute", "memory", "register-pressure"]
techniques = ["ping-pong-8wave", "interleave-4wave", "xcd-remap", "register-ring-prefetch", "direct-to-lds", "buffer-load", "lds-swizzle", "lds-double-buffer", "sched-barrier", "wave-specialization", "mfma-16x16x16", "mfma-16x16x32"]
numbers = "749 TFLOPS bf16 8192^3 on MI325X (torch 785), analysis/bf16_gemm/mi325x/mi325x_bf16_gemm.json; 1610 on MI355X (AITER 1591), analysis/bf16_gemm/mi350x/mi355x_bf16_gemm.json"
curated = "2026-10-26, Claude (Opus 5.5) for Dung Thai"
+++

# HipKittens BF16/FP8 GEMMs (8-wave on gfx942 and gfx950, 4-wave interleave, chiplet swizzle)

## What it is
Square GEMMs (C = A·Bᵀ, bf16 or fp8 in, fp32 accumulate), one 256×256 output tile per workgroup (8 waves; 4 in the FP8 4-wave kernel), written with the HipKittens tile library. Two builds matter: a gfx942 (MI325X) kernel that keeps the 8-wave ping-pong with a single 64 KB LDS stage and VGPR staging, and a gfx950 (MI355X) kernel with LDS-DMA. The card exists for the parts that carry over to attention-like gather kernels: the gfx942 form of the 8-wave schedule, the measured chiplet (XCD) grid swizzle, the 4-wave interleave, and the measured case against producer/consumer waves on AMD. The attention kernel itself is card `hipkittens-attn-fwd`.

## Techniques
### 8-wave ping-pong on gfx942: one LDS stage plus VGPR staging
- **Situation:** gfx942 (64 KB LDS, no 16-byte LDS-DMA) and a tile whose two LDS stages do not fit (one stage of A and B, 2 × 256×64 bf16, is already 64 KB).
- **Action:** 8 waves, 2 per SIMD. Waves 4-7 take one extra `s_barrier` after the prologue, and waves 0-3 take one at the end. Memory clusters 0 and 4 fetch the next K-step of A and B with `buffer_load_dwordx4` into per-thread `float4` buffers. MFMA clusters run at `s_setprio(1)`. Cluster 6 writes the buffers into the single LDS stage (`ds_write_b64` pairs), but only after the last LDS read of the current stage.
- **Where:** `analysis/bf16_gemm/mi325x/kernel_8192.cpp:31`, `:34`, `:38-39`, `:73-77`, `:84-89`, `:96-101`, `:124`, `:140-145`, `:219-221`; `include/cdna3/ops/warp/memory/tile/global_to_shared.cuh:97-139`, `:149-182`; `include/cdna3/ops/warp/memory/util/util.cuh:33-40`; gfx942 build `analysis/bf16_gemm/mi325x/Makefile:2`, `:17-18`. The same form in fp8: `kernels/cdna3/gemm/fp8fp32/mi300x/8192_256_256_64_32/data_logs/0613_003858_outputs/256_256_64_32.cpp:31`, `:46`, `:64-65`, `:75`, `:110`, `:128-129`.
- **Evidence:** bf16 on MI325X: 749.4 TFLOPS vs torch.matmul 785.3 at 8192³, and 713.7 vs 752.5 at 4096³ (`analysis/bf16_gemm/mi325x/mi325x_bf16_gemm.json`; `analysis/bf16_gemm/mi325x/test_python.py:21-22`: 500 warm-ups, 100 runs). fp8 8192³: 912 TFLOPS (`kernels/cdna3/gemm/fp8fp32/mi300x/8192_256_256_64_32/data_logs/0613_003858_outputs/data_to_log.json`; an early 06-13 log, GPU known only from the directory name `mi300x`). Paper App. E.1 describes this variant ("we double buffer using the register file").
- **Pitfalls:** the staging buffer costs VGPRs at 2 waves per SIMD (4 × 16 B per thread per operand here). `s_barrier` does not wait for outstanding LDS reads, so the write cluster starts with `s_waitcnt lgkmcnt(0)` (`analysis/bf16_gemm/mi325x/kernel_8192.cpp:141`). Cluster 6 is the only LDS write in the hot loop, so the reads of both wave groups must finish before it.

### 8-wave ping-pong on gfx950: LDS-DMA into half-tile stages
- **Situation:** gfx950, with 160 KB LDS and 16-byte LDS-DMA.
- **Action:** A and B each have two stages of two 128×64 halves (`As[2][2]`, `Bs[2][2]`: 128 KB in `st_16x32` swizzled subtiles). LDS-DMA refills each half as soon as its last reader is done, so the prefetch depth is per half-tile. Descriptors, LDS bases (`readfirstlane`) and per-lane swizzled offsets are computed once, before the loop. The MFMA is 16x16x32 bf16 into 16×16 accumulators.
- **Where:** `kernels/cdna4/gemm/bf16fp32/256_256_64_32_with16x32.cpp:35-50`, `:83-114`, `:116-133`, `:136-200` (identical copy: `analysis/bf16_gemm/mi350x/kernel.cpp`)
- **Evidence:** bf16 on MI355X: 1610.5 TFLOPS vs AITER 1590.8 and torch 1521.3 at 8192³; 139.5 vs AITER 53.1 at 1024³ (`analysis/bf16_gemm/mi350x/mi355x_bf16_gemm.json`). Paper Tab. 2 also lists 1610 TFLOPS for the 0-producer 256×256 kernel (MI355X).
- **Pitfalls:** gfx950-only as written: it needs 16-byte LDS-DMA and 128 KB of LDS stages.

### Chiplet-aware grid remap: XCD chunks plus a row window
- **Situation:** many workgroups read overlapping inputs. Each XCD has a private 4 MB L2, all XCDs share the LLC, and the dispatcher assigns workgroups to XCDs round-robin.
- **Action:** `chiplet_transform_chunked` renumbers the linear workgroup id so that each chunk of C consecutive logical ids lands on one XCD. A GROUP_M-style window of height W then walks down W tile rows before it moves right. The resident blocks of one XCD then cover a compact rectangle (an "L2 tile"), and all XCDs together stay on nearby rows (an "LLC tile").
- **Where:** `include/cdna4/common/util.cuh:84-107`, `include/cdna3/common/util.cuh:101-124`; used on gfx950 at `kernels/cdna4/gemm/bf16fp32/256_256_64_32_with16x32.cpp:56-73` (C=64, W=8) and on gfx942 at `analysis/bf16_gemm/mi325x/kernel_8192.cpp:45-61` (C=16, W=4)
- **Evidence:** paper Tab. 4, bf16 GEMM, MI355X, 192×256×64 tiles. At 9216³: row-major 55 % L2 / 95 % LLC / 1113 TFLOPS; W7/C216 79 % / 24 % / 991; W5/C25 75 % / 93 % / 1145. At 14592³: row-major 900, W8/C542 980, W8/C64 1068 TFLOPS. Grid micro, bf16 8192³ (GPU not recorded; the kernels assume 8 XCDs × 32 CUs): no remap 1017 TFLOPS; full XCD remap with W = 2/4/8/32 gives 1083/1109/1114/875 (`analysis/paper_experiments/grid_micro/data_to_log.json`, remap at `analysis/paper_experiments/grid_micro/kernel_8192_w8.cpp:49-68`).
- **Pitfalls:** maximizing L2 hits alone can wreck LLC hits (Tab. 4 row 2: −11 %), and a too-tall window loses (W=32). Ids past the last full 8·C block keep their order (`include/cdna4/common/util.cuh:98`). The remap assumes round-robin dispatch. CUs per XCD differ: 32 on gfx950, 38 on gfx942 (`include/cdna3/common/util.cuh:131`).

### 4-wave interleave (FP8 GEMM)
- **Situation:** imbalanced work where one wave per SIMD with a large output tile beats two waves with half the registers each.
- **Action:** 4 waves (`launch_bounds(256, 1)`), each owning a 128×128 fp32 output. `do_interleaved_cluster` issues one or two MFMAs, then one global-to-LDS load and one LDS-to-VGPR load for the next cluster, and `sched_barrier(0)` fences pin that order. There are four such clusters per K-step.
- **Where:** `kernels/cdna4/gemm/fp8fp32/FP8_4wave/4_wave.cu:17-83`, `:86`, `:105-112`, `:186-215`
- **Evidence:** paper Tab. 3 (MI355X): FP8 GEMM 4-wave 3327 vs 8-wave 3222 TFLOPS with a hot loop of 183 vs 48 lines; MHA backward 1091 vs 894.
- **Pitfalls:** about 4x the code for about 3 % on FP8 GEMM, because every load and MFMA position is placed by hand.

### Producer/consumer waves lose on AMD (negative result)
- **Situation:** it is tempting when loads need address work (for example a gather) to give loads to producer waves and MFMAs to consumer waves.
- **Action:** HK's micro-kernels give one 4-wave group the loads (`is_producer`) and give 8 or 12 waves the MFMAs.
- **Where:** `kernels/cdna4/gemm/bf16fp32/micros/producer_consumer/32x16/micro_02_2stage_8c4p.cpp:13-16`, `:68-69`, `:84`, `:103`; `kernels/cdna4/gemm/bf16fp32/micros/producer_consumer/32x16/micro_04_2stage_12c4p.cpp`
- **Evidence:** paper Tab. 2 (MI355X, bf16 8192³): 4P/8C with a 128×256 tile 893 TFLOPS; 4P/12C 192×256 1278; 0P/8C 192×256 1281; 0P/8C 256×256 1610. Producers hold registers without computing (the VGPR split is static), which caps the output tile per workgroup.
- **Pitfalls:** the cause is register allocation, not synchronization. Per the paper, the shared-memory atomics that replace mbarriers cost close to nothing.

## Transfer to CDNA3 / CDNA4
- **gfx942 (MI300X/MI325X):** the MI325X kernel is HK's only gfx942 example of the 8-wave ping-pong. It has one LDS stage plus a VGPR stage, LDS writes in their own cluster after the last read, and `s_setprio(1)` on MFMA clusters. MFMA is `v_mfma_f32_16x16x16bf16_1k` with `ds_read_b64` operand reads (`include/cdna3/ops/warp/memory/tile/shared_to_register.cuh:77-82`). The chiplet remap ports as is, with 38 CUs per XCD.
- **gfx950-only as written:** 16-byte LDS-DMA, 128 KB of LDS stages, `st_16x32` swizzles tuned for `ds_read_b128`, and 16x16x32 / FP8 MFMAs.
- **MV-5243 (sparse MLA prefill, gfx942).** The 8-wave form above is the template if the kernel moves to 2 waves per SIMD. MV-5243 already has a VGPR ring and two LDS stages. Moving to this pattern frees half of the 64 KB LDS, for example for the 32-key K + V^T tiles that a 32x32x8 MFMA needs. For MV-5243's rows-per-XCD grouping, Tab. 4 says to tune the chunk (consecutive rows per XCD) against both L2 and LLC (MALL) hit rates, not L2 alone. In HK's data the hand-tuned 4-wave beats the 8-wave by 3 % (FP8 GEMM) and 22 % (MHA backward) at 3-4x the code (Tab. 3), while the 8-wave already matches AITER on GEMM and attention forward. So keep the 4-wave baseline and A/B the 8-wave. Do not move the gather into producer waves: Tab. 2 shows that the register cost outweighs the gain.

## Excerpt
`analysis/bf16_gemm/mi325x/kernel_8192.cpp:75-77` and `:123-153` (MIT License, Copyright (c) 2024 HazyResearch). gfx942 8-wave: VGPR-staged loads, MFMA at raised priority, LDS write in its own cluster.
```cpp
    if (warp_row == 1) {
        __builtin_amdgcn_s_barrier();
    }
    // ... (hot loop start, clusters 0-3 at lines 79-121) ...
        // Cluster 4
        load_global_to_register_buffer<2, false, NUM_THREADS>(b_buffer_next, BUFFER_SIZE, g.b, {0, 0, col, tile + 1}, Bs);
        load(tiles[2], subtile_inplace<REG_BLOCK, DOT_SLICE>(As, {warp_row + 2, 2}));
        load(tiles[6], subtile_inplace<REG_BLOCK, DOT_SLICE>(Bs, {warp_col, 3}));
        load(tiles[7], subtile_inplace<REG_BLOCK, DOT_SLICE>(As, {warp_row, 3}));
        load(tiles[5], subtile_inplace<REG_BLOCK, DOT_SLICE>(As, {warp_row + 2, 3}));
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_sched_barrier(0);

        // Cluster 5
        __builtin_amdgcn_s_setprio(1);
        mma_ABt(C_accum[0], tiles[1], tiles[0], C_accum[0]);
        mma_ABt(C_accum[1], tiles[2], tiles[0], C_accum[1]);
        __builtin_amdgcn_s_setprio(0);
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_sched_barrier(0);

        // Cluster 6
        asm volatile("s_waitcnt lgkmcnt(0)");
        store_register_buffer_to_shared<NUM_THREADS>(As, a_buffer_next);
        store_register_buffer_to_shared<NUM_THREADS>(Bs, b_buffer_next);
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_sched_barrier(0);

        // Cluster 7
        __builtin_amdgcn_s_setprio(1);
        mma_ABt(C_accum[0], tiles[7], tiles[6], C_accum[0]);
        mma_ABt(C_accum[1], tiles[5], tiles[6], C_accum[1]);
        __builtin_amdgcn_s_setprio(0);
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_sched_barrier(0);
```
