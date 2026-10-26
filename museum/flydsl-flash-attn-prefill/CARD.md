+++
title = "FlyDSL flash-attention prefill: generic gfx942 bf16 path and gfx950 dual-wave"
slug = "flydsl-flash-attn-prefill"
repo = "https://github.com/ROCm/FlyDSL"
commit = "4c23ffcc180a424483901d0d55f0e1716cee3963"
paths = [
  "kernels/attention/flash_attn_generic.py",
  "kernels/attention/flash_attn_utils.py",
  "kernels/attention/flash_attn_gfx950.py",
  "kernels/attention/flash_attn_interface.py",
]
license = "Apache-2.0"
arch = ["gfx942", "gfx950"]
lang = "flydsl"
ops = ["attention", "prefill"]
bottleneck = ["compute", "lds-bandwidth"]
techniques = ["mfma-32x32x8", "mfma-32x32x16", "online-softmax", "lazy-rescale", "transpose-in-lds", "lds-swizzle", "register-ring-prefetch", "direct-to-lds", "sched-barrier", "ping-pong-8wave"]
numbers = "none published"
curated = "2026-10-26, Claude curator agent"
+++

# FlyDSL flash-attention prefill: generic gfx942 bf16 path and gfx950 dual-wave

## What it is
Dense bf16 flash attention (D 64/128) in two kernels. The generic kernel's gfx942 path uses 32x32x8 MFMA, a
`v_perm` V^T and register K prefetch. The gfx950 kernel is a dual-wave ping-pong. It is here for the gfx942 bf16
choices and the stagger skeleton.

`G` = `kernels/attention/flash_attn_generic.py`, `U` = `kernels/attention/flash_attn_utils.py`,
`W` = `kernels/attention/flash_attn_gfx950.py`, `I` = `kernels/attention/flash_attn_interface.py`.

`flydsl_flash_attn_func` routes MHA/GQA to the two kernels (`I:4-20`). The generic kernel also runs on gfx942:
one CTA per (Q tile, head), 4 or 8 waves x 32 Q rows, `waves_per_eu = 2` (`G:11-14`, `G:49`, `G:168`, `G:526`).
The DUALWAVE_SWP kernel is gfx950 only: two 4-wave groups in a software ping-pong (`W:4-13`, `W:104-105`).
Neither does MLA or a gather. MV-5243 has to make the same gfx942 bf16 choices: 32x32x8 layout, V^T built with
`v_perm`, K register prefetch.

## Techniques

### 32 rows per wave on 32x32x8 bf16, Q resident in registers
- **Situation:** gfx942 bf16 attention with many query rows (or heads) sharing each K/V tile.
- **Action:** `S^T = K Q^T` with `mfma_f32_32x32x8bf16_1k`: A = K (32 keys), B = Q^T (32 rows), and a 64-key
  tile as two 32-key halves. Q packs are loaded once (D/8 packs of 4 bf16). O is D/32 chunks of `v16f32`, so
  D = 128 takes 64 accumulator VGPRs. BLOCK_M is 128 (256 threads) or 256 (512 threads). With 32 or more heads,
  the auto launcher picks 256 once batch x seq_len reaches 2048 tokens on gfx942 (4096 on other arches).
- **Where:** `U:1256-1265`, `U:1307-1316` (k8 on gfx942, k16 on gfx950), `U:3020-3029`, `U:2996-3010`, `G:289-291`,
  `G:81`, `G:128-139`.
- **Evidence:** not measured.
- **Pitfalls:** O costs 16 VGPRs per 32 dims and Q costs 2 per 8 dims. At 32 rows x 512 dims that is 256 + 128
  registers, so a D = 512 design must split dims across waves.

### P straight from the S^T fragment; one cross-lane step per row reduction
- **Situation:** Online softmax on 32x32 MFMA output.
- **Action:** In the 32x32 C layout one row's values sit in lanes `l` and `l ^ 32`, so the max and the sum each
  need one `xor 32` shuffle (or `ds_bpermute`). The key order in each lane (`8j + 4*(lane/32) + i`) is exactly the
  B-operand order of the next 32x32x8 PV MFMA, so P is packed 4 values at a time with no LDS round trip.
  `scale * log2e` is folded into one FMA before a native `v_exp_f32`.
- **Where:** `U:3076-3096`, `U:3147-3171`, `U:3141-3145`, `U:3206-3218`.
- **Evidence:** not measured.
- **Pitfalls:** 16x16 shapes need two shuffle steps per reduction (compare `flydsl-mla-fwd-decode`). The causal
  path floors the max at -3e38 to avoid `inf - inf` (`U:3165-3166`).

### V^T built with `v_perm` row pairs (gfx942 bf16)
- **Situation:** gfx942 has no transpose-on-read LDS instruction, but PV needs V with keys contiguous.
- **Action:** Each thread loads 2 consecutive KV rows x 16 bf16. For each dword column, one `v_perm_b32` (selector
  `0x05040100`) merges the low halves (dim d, rows r and r+1) and one (`0x07060302`) merges the high halves (dim
  d+1). Each result is stored as 4 B into `V^T[d][r:r+2]`. The V^T row stride is BLOCK_N + 2 elements.
- **Where:** `U:1365-1377` (enable conditions), `U:2294-2303`, `U:2702-2744`, `U:1331-1336`, `U:2983-2989` (reads).
- **Evidence:** not measured. The env switch defaults to on (`U:1365`). The fallback stores one 2 B element at a
  time (`U:2609-2620`).
- **Pitfalls:** It turns off with LDS-DMA, the 3-buffer prefetch, f16, `VEC_WIDTH != 16`, a guarded load, or more
  than one KV load batch (`U:1366-1377`, batch arithmetic `U:1352-1363`). That leaves it on only for D = 64 at 256
  threads and D = 128 at 512 threads.

### Next-tile K carried in registers; V requested at the first QK MFMA
- **Situation:** gfx942 without LDS-DMA, where global-load latency must hide behind compute.
- **Action:** After K of tile i is written to LDS, the K loads for tile i+1 are issued into VGPRs and carried in
  the `scf.for` state. V loads for tile i are issued at QK step 0, then transposed into LDS after the softmax.
- **Where:** `U:1284-1289` (on by default on gfx942), `G:299-315`, `G:372-377`, `G:401-409`, `G:460-469`,
  `G:499-501`.
- **Evidence:** not measured.
- **Pitfalls:** There is one LDS K slot (`k_slot = 0`) and a barrier per tile (`G:371-387`). The VGPR ring depth is
  1 tile. Carrying K needs `N_SUBTILES == 1` (`G:303`). The causal D = 128 "N128" path loads the current tile's K
  instead (`G:378-381`).

### Shallow LDS-to-VGPR K prefetch pinned by `sched_group_barrier`
- **Situation:** QK MFMAs waiting on `ds_read` latency.
- **Action:** Issue `QK_PREFETCH_DEPTH` K packs (3 by default on this gfx942 path, 4 with VEC_K) before the first
  MFMA. After each MFMA pair, load pack `ks + depth`. A `sched_group_barrier(mask_dsrd, ...)` stops the scheduler
  from moving those reads.
- **Where:** `U:1381-1384`, `U:2929-2945`, `G:404-415`, `U:3048-3049`.
- **Evidence:** not measured. The depth is env-tunable (`U:1382`).
- **Pitfalls:** Each extra depth level holds 2 more packs in VGPRs.

### K row pad plus XOR swizzle; with DMA, swizzle the global fetch instead
- **Situation:** Bank conflicts on K rows read in MFMA order. Note that LDS-DMA can only write lane-contiguous
  bytes.
- **Action:** On gfx942 without DMA the K stride is D + 4 elements, with column XOR `(row & (D/16 - 1)) << 4` on
  both the store and the load. On the DMA path each lane fetches a swizzled global column, so the contiguous LDS
  write lands swizzled.
- **Where:** `U:1327-1330`, `U:2428-2434`, `U:2567-2576`, `U:2926-2927`, `U:2816-2839`, `U:2841-2895`.
- **Evidence:** not measured.
- **Pitfalls:** The DMA path on gfx942 is dword-only and opt-in (`U:1277-1283`, `U:2792`).

### Exp fused into the PV loop, interleaved O rescale, bf16 P by truncation
- **Situation:** Softmax VALU and P registers compete with the PV MFMAs.
- **Action:** First compute only the max and the correction factor. Then, per PV K-step: exp2 of 2 x 4 scores, a
  bf16 pack, the V^T reads for all D chunks, then the MFMAs. P exists for one K-step at a time. Rescale of O
  chunks 1 and up is either done in one block or slotted after the chunk-0 MFMAs.
- **Where:** `G:427-434`, `G:472-484`, `U:3255-3298`, `U:3052-3069`, `U:3195-3204`.
- **Evidence:** not measured.
- **Pitfalls:** `_pack_bf16_pair` truncates (takes the high 16 bits with `v_perm`, `U:3231-3236`). It does not
  round to nearest, so check against an fp32-softmax reference.

### gfx950 dual-wave stagger: two 4-wave groups one barrier apart
- **Situation:** 8 waves per CU (2 per SIMD) where one group's MFMA phase should overlap the other's memory and
  softmax phase.
- **Action:** `stagger = wave // 4`. Group B runs one extra `s_barrier` at the start, and group A runs one at the
  end. Each loop iteration covers 2 KV tiles in 8 clusters (memory, QK + exp, memory, PV + rescale, then mirrored).
  Each cluster ends in `sched_barrier; s_barrier; sched_barrier`. Clusters set `s_setprio(1)` around PV and use
  `sched_group_barrier` pairs of {1 MFMA + N VALU/EXP}. The lazy rescale skips O scaling when the
  ballot shows every lane's max grew by at most 8.0.
- **Where:** `U:1036`, `W:430-433`, `W:872`, `U:59-62`, `W:489-650`, `W:545`, `W:572`, `U:6383-6396`,
  `U:4021-4045`, `U:1753`.
- **Evidence:** not measured. The comment says the lazy threshold bounds `exp2 <= 2**THRESHOLD` (`U:5904-5906`).
- **Pitfalls:** gfx950 only (`ds_read_tr16_b64`, `W:104-105`; MFMA 32x32x16, `U:3694`). The extra barriers must
  pair up, or the groups deadlock.

## Transfer to CDNA3 / CDNA4
- **For MV-5243 "32 heads x 256 dims per wave, 32x32x8".** The generic gfx942 path is the template: heads take
  the place of the 32 query rows (`U:3020-3029`). A row reduction is one `xor 32` step (`U:3163`, `U:3191`), and P
  feeds PV from registers (`U:3206-3218`). O for 256 dims is 128 VGPRs (`U:1312-1313`). Q for 32 heads x 512
  bf16 would be 128 more, so split QK over dim halves and add the two S^T partials through LDS
  (`flydsl-glm5-monokernel`, `kernels/monokernel/glm/kernel.py:1554-1577`).
- **For MV-5243 V^T:** use the `v_perm` row-pair store (`U:2728-2744`) instead of 2-byte scattered writes, with an
  odd-dword V^T stride. Or drop V^T and read V from the K tile (`flydsl-glm5-monokernel`).
- **For the "2 waves per SIMD" idea:** the stagger skeleton (`W:430-433`, `W:872`, `U:59-62`) uses only
  `s_barrier`, `s_setprio` and `sched_group_barrier`, which gfx942 also has. The clusters' transpose reads do not
  port.
- **Swizzle under LDS-DMA:** if MV-5243 moves to dword DMA, swizzle the per-lane global column (`U:2816-2839`).
  The LDS write cannot be permuted.
- **Does not transfer:** D = 64/128 tile sizes, dense causal masking, one CTA per head (MV-5243 shares one KV row
  across 64 heads), and every gfx950 instruction (`ds_read_tr16_b64`, `permlane32_swap` stores `U:3378-3413`,
  128-bit LDS-DMA).

## Excerpt
Apache-2.0, Copyright (c) 2025 FlyDSL Project Contributors. `U:2728-2744` (V^T row-pair `v_perm` store) and
`U:3274-3295` (exp fused into the PV K-steps):

```python
    def _coop_store_v_lds_perm_body(self, vecs, buf_id):
        ctx = self.ctx
        traits = ctx.traits
        v_base = self.v_buf_base(buf_id)
        dwords = [Vec(vecs[r]).bitcast(fx.Int32) for r in range_constexpr(ctx.vp_rows_per_thread)]
        ndw = traits.VEC_WIDTH // 2
        for w in range_constexpr(ndw):
            a = dwords[0][w]
            b = dwords[1][w]
            dl = ctx.vp_col_base + fx.Index(2 * w)
            dh = dl + fx.Index(1)
            lo_01 = rocdl.perm_b32(b, a, ctx.vp_sel_lo)
            v_lo = Vec.from_elements([lo_01], fx.Int32).bitcast(ctx.elem_dtype)
            fx.ptr_store(v_lo, ctx.lds_kv + fx.Int64(v_base + dl * fx.Index(traits.VT_STRIDE) + ctx.vp_row_base))
            hi_01 = rocdl.perm_b32(b, a, ctx.vp_sel_hi)
            v_hi = Vec.from_elements([hi_01], fx.Int32).bitcast(ctx.elem_dtype)
            fx.ptr_store(v_hi, ctx.lds_kv + fx.Int64(v_base + dh * fx.Index(traits.VT_STRIDE) + ctx.vp_row_base))
```

```python
        for pks in range_constexpr(traits.PV_K_STEPS):
            p_base = pks * traits.MFMA_LANE_K
            p_exp_lo = []
            p_exp_hi = []
            for j in range_constexpr(traits.MFMA_LANE_K):
                diff_lo = fx.fma(s_raw_lo[p_base + j], ctx.c_sm_scale_log2e, neg_scaled_max, fastmath=ctx.fm_fast)
                p_exp_lo.append(self._exp2(diff_lo))
                diff_hi = fx.fma(s_raw_hi[p_base + j], ctx.c_sm_scale_log2e, neg_scaled_max, fastmath=ctx.fm_fast)
                p_exp_hi.append(self._exp2(diff_hi))
            for j in range_constexpr(traits.MFMA_LANE_K):
                local_sum = local_sum + p_exp_lo[j]
                local_sum = local_sum + p_exp_hi[j]
            p_lo = self.bf16_trunc_pack_v4(p_exp_lo)
            p_hi = self.bf16_trunc_pack_v4(p_exp_hi)
            v_lo = [None] * traits.D_CHUNKS
            v_hi = [None] * traits.D_CHUNKS
            for dc in range_constexpr(traits.D_CHUNKS):
                v_lo[dc], v_hi[dc] = kv_lds_to_vgpr.read_v_pack(dc * traits.PV_K_STEPS + pks, v_base)
            for dc in range_constexpr(traits.D_CHUNKS):
                o_accs[dc] = gemm_helper.mfma_acc(v_lo[dc], p_lo, o_accs[dc])
            for dc in range_constexpr(traits.D_CHUNKS):
                o_accs[dc] = gemm_helper.mfma_acc(v_hi[dc], p_hi, o_accs[dc])
```
