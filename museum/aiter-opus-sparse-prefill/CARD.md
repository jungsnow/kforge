+++
title = "aiter OPUS sparse prefill (gfx950 HIP, 8-wave 16mx8_32nx1 kernel)"
slug = "aiter-opus-sparse-prefill"
repo = "https://github.com/ROCm/aiter"
commit = "90596736129ccc0bcf720686cf202067a11f110d"   # main on 2026-10-26; every path:line below refers to it
paths = [
  "aiter/ops/pa_sparse_prefill_opus.py",
  "csrc/py_itfs_cu/mla_v4_prefill_opus_kernels.cu",
  "csrc/include/mla_v4_prefill_opus.h",
]
license = "MIT"
arch = ["gfx950"]
lang = "opus"
ops = ["sparse-mla", "prefill"]
bottleneck = ["memory", "compute", "lds-bandwidth"]
techniques = ["head-packing", "kv-reuse-across-heads", "k-equals-v", "direct-to-lds", "lds-double-buffer", "lds-padding", "ping-pong-8wave", "sched-barrier", "lazy-rescale", "online-softmax", "index-prefetch", "transpose-in-lds", "mfma-16x16x32", "split-k", "fp32-accum"]
numbers = "no timings measured on our side (gfx950 / gfx1250 only, so unavailable on MI300X per the MV-5181 catalog); the only figure in the source is a split rule: 4 splits best up to 120 blocks on MI355X, 640 keys per token, H 16"
curated = "2026-10-26, Claude (Opus 5.5) for Dung Thai"
+++

# aiter OPUS sparse prefill (gfx950 HIP, 8-wave 16mx8_32nx1 kernel)

## What it is
`pa_sparse_prefill_opus` is aiter's HIP (OPUS template library) sparse prefill for DeepSeek-V4. One workgroup per
(query token, head block) walks two CSR key lists (a paged prefix pool and the current forward's extend pool) into
one online softmax with a per-head sink; D is 512, bf16 or fp16, and K = V. gfx950 compiles it from source, gfx1250
loads prebuilt code objects, and gfx942 has no implementation. Its H > 32 variant is the most hand-scheduled of
the aiter kernels for MV-5243's op: 8 waves, each with 16 heads and the full 512-wide output, share one gathered
32-key tile through a direct-to-LDS, four-buffer pipeline.

In this card, `.h` is `csrc/include/mla_v4_prefill_opus.h`, `.cu` is `csrc/py_itfs_cu/mla_v4_prefill_opus_kernels.cu`
and `.py` is `aiter/ops/pa_sparse_prefill_opus.py`.

## Techniques

### 16 heads per wave, one shared K/V tile per workgroup
- **Situation:** many heads per KV row (MLA latent), K = V.
- **Action:** the H > 32 variant puts 8 waves along M (T_M = 8), 16 heads each. Each wave keeps Q `[16, 512]` bf16
  and O `[16, 512]` fp32 in registers. The workgroup gathers a 32-key tile cooperatively, and every wave reads it
  from LDS for both QK and PV.
- **Where:** `.h:201-263` (traits), `.h:1647-1681` (one token per workgroup, Q loaded once per wave), `.cu:150-156`
  (H > 32 runs 16mx8_32nx1 with KV tile 32 and 8 warps; H <= 32 runs 16mx1_16nx4 with KV tile 64 and 4 warps).
- **Evidence:** not measured on our side.
- **Pitfalls:** a workgroup covers 16 x 8 = 128 heads. At H 64, grid.y is 1, and waves 4-7 read Q rows past H. The
  size-bounded buffer returns zeros for them, so they do full MFMA work with no output (`.h:1661-1667`, `.h:1731`;
  inferred from the code). DeepSeek-V4 at 128 heads per rank uses all 8 waves.

### Direct-to-LDS gather with global_load_lds_dwordx4
- **Situation:** the gathered tile only goes to LDS, so staging it through VGPRs costs registers and ds_write issue
  slots.
- **Action:** each lane issues 16 B global loads whose data lands in LDS at M0 plus the lane's offset. M0 comes from
  `readfirstlane` because it must be wave-uniform. A `static_assert` checks that M0 absorbs the immediate offset,
  which shifts the global and the LDS address together.
- **Where:** `.h:555-596`; gather and store layouts `.h:699-737`.
- **Evidence:** not measured on our side.
- **Pitfalls:** the dwordx3 / dwordx4 forms are gfx950-only. gfx942 has only the byte, short and dword forms (CDNA3
  ISA), so this 16 B per lane design needs 4x the instructions there. Completion is tracked only by vmcnt.

### Four tile buffers, two tiles per trip, partial vmcnt waits
- **Situation:** hide the gather latency behind two tiles of MFMA work.
- **Action:** two LDS slots hold two 32-key tiles each (4 x 33,792 B = 132 KB). Each 1 KB wave store gets a 32 B
  pad. Each loop trip issues the gather for a tile two ahead, reads K slices of the current tile, and waits with
  `vmcnt(kv_buffer_load_insts + 1)`, not 0, before the barrier.
- **Where:** `.h:246-262` (LDS chunking, `smem_size_bytes` = 4 tiles), `.h:1106-1111`, `.h:1195-1352`.
- **Evidence:** not measured on our side.
- **Pitfalls:** 132 KB of LDS does not exist on gfx942 (64 KB). The two-tile body needs an odd-tail epilogue
  (`.h:1354-1642`) and a separate path for two tiles or fewer (`.h:959-1080`, `.h:1690-1698`).

### 8-wave ping-pong: stagger by barrier count, s_setprio around MFMA clusters
- **Situation:** one workgroup of 8 waves per CU. You want one half's MFMA to overlap the other half's gathers, LDS
  reads and softmax.
- **Action:** `stagger = warp_id / 4`. Waves 4-7 take one extra `s_barrier` in the prologue and skip one at the end,
  so the two 4-wave halves run half a phase apart. Every cluster ends in `sched_barrier(0)` plus `s_barrier`, and
  the MFMA clusters run at `s_setprio(1)`.
- **Where:** `.h:1100`, `.h:1213-1216`, `.h:1638-1640`; clusters `.h:1237-1349`, with setprio at `.h:1251`,
  `.h:1273`, `.h:1308` and `.h:1330`.
- **Evidence:** not measured on our side.
- **Pitfalls:** correctness depends on every wave executing the same number of barriers per phase. A conditional
  barrier or an early exit desynchronizes or deadlocks the two halves.

### sched_group_barrier interleave in the QK cluster
- **Situation:** QK MFMAs, LDS reads of the next K slice, exp2 of the previous tile and VALU bookkeeping share one
  basic block.
- **Action:** an explicit issue pattern: 4 x (MFMA, DS_READ, TRANS, MFMA, DS_READ, SALU), then 10 x (MFMA, DS_READ,
  MFMA, DS_READ, VALU, SALU), then 4 x (MFMA, 2 VALU). The masks are 0x08 MFMA, 0x100 DS read, 0x400 TRANS, 0x02
  VALU and 0x04 SALU.
- **Where:** `.h:626-654`, used at `.h:1257` and `.h:1314`.
- **Evidence:** not measured on our side.
- **Pitfalls:** the counts fit this tile shape (16 D slices x 2 MFMAs). Derive them again for a new shape.

### K / V slices double-buffered in registers; V through a transposing LDS read
- **Situation:** D 512 is contracted in 16 slices of 32.
- **Action:** QK reads slice i + 2 from LDS while the MFMA runs on slice i, and waits with
  `lgkmcnt(k_ds_read_insts)`. PV reads V with `tr_load<4>`, an LDS read that returns the transposed fragment, so V^T
  is never stored.
- **Where:** `.h:1158-1171`, `.h:1173-1190`, `.h:765-801` (V read layout).
- **Evidence:** not measured on our side.
- **Pitfalls:** `tr_load` (ds_read_b64_tr_b16) is gfx950-only. On gfx942, V^T needs a transposed store (MV-5244
  stores 4-key quads with v_perm) or extra permutes.

### Lazy rescale decided per wave with a ballot; exp2 split across clusters
- **Situation:** each online-softmax rescale of O (16 x 512 fp32 per wave) costs 128 VALU operations per lane.
- **Action:** the scale folds into one FMA after the row max (`fmaf(s, scale, -max)`). If the new max of every lane
  is within 8 log2 units (a factor of 256) of the running max (`ballot == exec`), the wave keeps the old max and
  skips the O / l rescale. exp2 runs on one half of S in one cluster and on the other half in the next, under the
  next tile's QK MFMAs. Row max and sum within a wave use `permlane32_swap` and `permlane16_swap`.
- **Where:** `.h:1146`, `.h:1218-1231`, `.h:1275-1288`, `.h:1332-1345`, `.h:837-851`, `.h:1253-1255`,
  `.h:821-867`.
- **Evidence:** not measured on our side.
- **Pitfalls:** l adds the fp32 p (`.h:1254`, `.h:1311`) while PV uses the bf16-cast p (`.h:1255`, `.h:1312`).
  With a lazy max the dominant p is no longer exactly 1. MV-5244 measured this mismatch as 2x prod's worst-head
  error and fixed it by summing the bf16-rounded p. `permlane*_swap` is gfx950-only (use DPP or `ds_swizzle` on
  gfx942).

### Slot ids two tiles ahead, one per gathering lane; mask only the last tile
- **Situation:** three dependent loads per tile (indptr, index, row).
- **Action:** slot ids load as vector loads two tiles ahead, through a layout that gives each lane the id of the row
  it gathers. Only the last tile is masked: inline-asm `v_cmp` / `v_cndmask` pairs set out-of-range scores to -inf,
  and V lanes past the end are zeroed before PV.
- **Where:** `.h:803-819`, `.h:1150`, `.h:1205`, `.h:1241`, `.h:1298`; masks `.h:875-957`.
- **Evidence:** not measured on our side.
- **Pitfalls:** every index must be a valid row; there is no -1 handling (`.py:24-26`).

### Split-K for few tokens (H <= 32 variant only, main only)
- **Situation:** few query tokens leave CUs idle during each token's serial key loop.
- **Action:** grid.z splits each token's keys (prefix, then extend) in whole tiles. Split 0 folds in the sink, each
  split writes its normalized O with its max and sum, and `pa_decode_ps_reduce_hip_kernel` merges them. The auto
  rule picks 4 splits up to 120 blocks, else 1.
- **Where:** `.py:106-119`, `.py:213-249`; `.cu:161-234`; `.h:2186-2255`.
- **Evidence:** claimed by `.py:106-110` and the aiter 9aee44a (#6334) message: 4 splits best up to 120 blocks on
  MI355X (256 CUs), 640 keys per token, H 16.
- **Pitfalls:** H > 32 (GLM's 64) has no split path.

## Transfer to CDNA3 / CDNA4
- **gfx942: unavailable, both at aiter 2e38b240 and at main.** The wrapper accepts only gfx950 / gfx1250
  (`.py:39`, `.py:42-54`). On other device passes the kernels compile to empty stubs (`.h:525-542`), so bypassing
  the Python gate would launch kernels that write nothing.
- **Ports to gfx942 unchanged** (each is a compiler builtin or plain ISA there):
  - the 8-wave ping-pong (stagger, `s_setprio`, phase barriers);
  - the `sched_group_barrier` interleave;
  - slot ids as VMEM loads two tiles ahead;
  - last-tile-only masking;
  - the ballot-uniform lazy-rescale decision;
  - the FMA-folded scale, with exp2 split across clusters.
- **Needs a gfx942 substitute:**

  | gfx950 feature | gfx942 substitute |
  |---|---|
  | `global_load_lds_dwordx4` | the dword form (4x the instructions), or register staging |
  | `tr_load` | a stored V^T, or permutes |
  | `permlane16/32_swap` | DPP or `ds_swizzle` |
  | 16x16x32 bf16 MFMA | 16x16x16 (twice the MFMA instructions per tile) |
  | 132 KB of LDS | 64 KB: one padded 32-key tile is 33 KB, so a second buffer does not fit |
- **MV-5243:** the H > 32 shape is already MV-5243's design: waves own 16 heads and the full 512-wide O, and all
  waves share one gathered tile (MV-5243 uses 4 waves x 16 heads). What is new here is the schedule. If MV-5243 moves
  to 8 waves per workgroup (its "2 waves per SIMD" redesign candidate), this file is the template: two halves of 4
  waves, half a phase apart, MFMA clusters at higher priority, gathers issued two tiles ahead. With 64 heads,
  8 waves x 16 heads covers 128 heads, so on gfx942 there are two options. Either the two halves split each tile's
  keys (each half keeps its own m, l and O, merged once at the end), or a workgroup takes two query rows. Both are
  design inferences, not measured.
- **Versions:** the H > 32 bf16 kernel at main is the 2e38b240 kernel with only renames. The header was
  `csrc/include/pa_sparse_prefill_opus.h` until a0f1561 (#5228), and the kernel was `pa_prefill_16mx8_32nx1_kernel`.
  After the pin, a0f1561 (#5228) added gfx1250 narrow-head kernels and 9aee44a (#6334) added split-K for H <= 32
  on gfx950. Neither helps gfx942 or H 64.

## Excerpt
`.h:1236-1288` at the pinned commit: main-loop clusters 0-3, two tiles per trip. Comment, blank and
`__builtin_amdgcn_sched_barrier(0);` lines are removed. MIT license, Copyright (C) Advanced Micro Devices, Inc.

```cpp
    for (int j = 1; j < num_kv_tiles - 3; j += 2) {
        s_waitcnt_vmcnt(0_I);
        global_load<T::VEC_KV>(p_kv + kv_token_offset(kv_page[0]), s_kv[1].ptr, u_gkv, u_skv);
        kv_page[1] = load_kv_page(j + 2);
        v_k[0] = load<T::VEC_KV>(s_kv[0], u_rk + kv_slot_offset);
        v_k[1] = load<T::VEC_KV>(s_kv[0], u_rk + kv_slot_offset + skv_slice(1_I));
        s_waitcnt_lgkmcnt(number<T::k_ds_read_insts>{});
        s_waitcnt_vmcnt(number<T::kv_buffer_load_insts + 1>{});
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_s_setprio(1);
        compute_qk(v_s[1], v_q_slices, v_k, s_kv[0], kv_slot_offset);
        attn_exp2_slice<T, s_half_len, s_half_len>(v_s[0]);
        l_row += attn_row_sum<T>(v_s[0]);
        v_p = cast<D_ATTN>(v_s[0]);
        asm volatile("" : "+v"(v_p) ::);
        sched_compute_qk<0>();
        __builtin_amdgcn_s_setprio(0);
        __builtin_amdgcn_s_barrier();
        v_v[0] = tr_load<T::VEC_TR_V>(s_kv[0], u_rv);
        v_v[1] = tr_load<T::VEC_TR_V>(s_kv[0], u_rv + skv_slice(1_I));
        s_waitcnt_lgkmcnt(number<T::v_ds_read_insts>{});
        s_waitcnt_vmcnt(1_I);
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_s_setprio(1);
        compute_pv(v_p, v_v, v_o_slices, s_kv[0], 0_I, false_type{});
        row_max = attn_row_max<T>(v_s[1]) * temperature_scale;
        below_thresh = ((row_max - m_row) <= RESCALE_THRESHOLD);
        all_below = (__builtin_amdgcn_ballot_w64(below_thresh) == __builtin_amdgcn_read_exec());
        row_max = all_below ? m_row : max(m_row, row_max);
        attn_row_scale_sub<T>(v_s[1], temperature_scale, row_max);
        attn_exp2_slice<T, 0, s_half_len>(v_s[1]);
        asm volatile("" : "+v"(v_s[1]) ::);
        if (!all_below) {
            rescale_m = __builtin_amdgcn_exp2f(m_row - row_max);
            l_row *= rescale_m;
            m_row = row_max;
            scale_output_tile<T>(v_o, rescale_m);
        }
```
