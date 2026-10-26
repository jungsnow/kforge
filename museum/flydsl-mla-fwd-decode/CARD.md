+++
title = "FlyDSL MLA decode, 128 heads, fp8 Q/KV (aiter HK transplant)"
slug = "flydsl-mla-fwd-decode"
repo = "https://github.com/ROCm/FlyDSL"
commit = "4c23ffcc180a424483901d0d55f0e1716cee3963"
paths = [
  "kernels/attention/mla_fwd_decode.py",
  "kernels/attention/mla_fwd_decode_m16x8_fp8_fp8.py",
]
license = "MIT"
arch = ["gfx942", "gfx950"]
lang = "flydsl"
ops = ["mla", "attention", "decode"]
bottleneck = ["memory", "compute"]
techniques = ["persistent-kernel", "direct-to-lds", "buffer-load", "gather", "lds-double-buffer", "kv-reuse-across-heads", "head-packing", "transpose-in-lds", "online-softmax", "split-softmax", "sched-barrier", "fused-epilogue", "mfma-16x16x32"]
numbers = "none published"
curated = "2026-10-26, Claude curator agent"
+++

# FlyDSL MLA decode, 128 heads, fp8 Q/KV (aiter HK transplant)

## What it is
This is MLA decode with 128 query heads on one latent KV head. Rows are 576 wide (latent 512 + rope 64), K = V
latent, the page size is 1, Q and KV are fp8, and the outputs are f32 split partials plus LSE. The kernel is a
FlyDSL transplant of aiter's HipKittens kernels: the gfx942 path from `mi3xx_v32_fwd_decode_h128_fp8_fp8.cuh` and
the gfx950 path from `mi35x_v32_fwd_decode_m16x8_fp8_fp8.cuh` (`D:4-16`). `kernels/attention/mla_fwd_decode.py`
is only the launcher. It dispatches on 128 heads with fp8 Q and KV (`:72`) and reads the per-CU LDS size from
`rocminfo` (`:19-49`, `:148`). It is in the museum as a two-arch MLA kernel: 8 waves x 16 heads share each KV tile,
the KV gather goes straight to LDS, and waits and priorities are set by hand.

`D` below means `kernels/attention/mla_fwd_decode_m16x8_fp8_fp8.py`.

## Techniques

### Persistent workers over a host-built work list; split partials, reduce elsewhere
- **Situation:** Decode with mixed KV lengths and few sequences, where a fixed grid leaves CUs idle or unbalanced.
- **Action:** grid = number of CUs. `work_indptr` gives each CTA a range of work items. Each item (8 dwords) names
  `partial_qo_loc`, `qo_start`, `kv_start` and `kv_end`. Every item writes an f32 partial O (already divided by
  its own l) plus `lse = log2(l)/log2e + m`.
- **Where:** `D:343-348`, `D:1548-1568`, `D:1764-1770`, `D:1788-1814`, `D:2035`.
- **Evidence:** none published. The test runs `(batch, ctx)` configs from (1, 63) to (32, 8192) and prints us and
  TB/s, but the repo stores no results (`tests/kernels/test_mla_decode.py:66-73`, `:373-375`).
- **Pitfalls:** It needs aiter's `get_mla_metadata_v1` and `mla_reduce_v1` (`tests/kernels/test_mla_decode.py:35-41`).
  The bf16 direct-store path (`D:1213-1257`) is dead code, because `is_split` is always True (`D:1810`).

### 8 waves x 16 heads: one KV tile in LDS serves all 128 heads
- **Situation:** Many query heads share one KV head, so the KV bytes dominate and must be read once.
- **Action:** BLOCK_M = 128 heads = 8 waves x 16 (`TILE_M`). Each wave keeps the Q of its 16 heads in registers
  (18 i64 packs = 36 VGPRs) and its O in registers (32 x f32x4 = 128). All waves read the same K tile and V^T
  from LDS. With 512 threads and `OCCUPANCY = 1`, that is 2 waves per SIMD.
- **Where:** `D:40-56`, `D:748-810` (Q packs), `D:1192` (O accumulators), `D:1446-1452` (per-wave LDS base).
- **Evidence:** not measured.
- **Pitfalls:** At 2 waves per SIMD each wave gets at most 256 of the 512 unified VGPR/AGPR slots. LDS read
  traffic is 8x the tile bytes, because every wave reads the whole tile.

### Q to registers through a per-wave LDS bounce, 3 loads in flight
- **Situation:** Q arrives row-major, but the MFMA B operand needs a different lane layout.
- **Action:** 9 passes of 16 rows x 64 columns. Each pass does one 16 B `buffer_load`, one 16 B `ds_write`, then
  two `ds_read_b64` in MFMA order. Two loads stay in flight (`vmcnt(1)`), and the s_offset is folded into voffset
  so LLVM can use immediate offsets.
- **Where:** `D:713-810` (pipeline `D:783-802`, offset fold `D:750-754`).
- **Evidence:** not measured.
- **Pitfalls:** Q is loaded once per work item, so this sits on each item's start-up path.

### Direct-to-LDS gather with `buffer_load_dword ... lds`, hidden from LLVM's waitcnt pass
- **Situation:** Gathered rows (page size 1 means one index per row) fill an LDS tile. A VGPR staging ring costs
  registers, and LLVM adds conservative `vmcnt(0)` waits.
- **Action:** Each lane loads its row's physical id from `kv_page_indices`. One `buffer_load_dword ... lds` per
  64-column block (9 per wave per tile on gfx942, 18 on gfx950) writes 256 B per wave to LDS at M0. The prefetch
  copy is inline asm (`s_mov_b32 m0` + `buffer_load_dword ... lds`), so LLVM sees no LDS write. The consumer
  waits with an explicit `s_waitcnt vmcnt(0)` + `s_barrier` before each tile. Rows past `kv_end` get id -1, issue
  no index load, and write zeros with `ds_write_b32`.
- **Where:** `D:363-378`, `D:381-455`, `D:458-509`, `D:1675`, `D:1881`, `D:1945` (barrier before use).
- **Evidence:** not measured. The docstring claims the asm form stops "spurious `s_waitcnt vmcnt(0)`" before later
  `ds_read`s (`D:468-471`). In contrast, FlyDSL's dense flash attention keeps gfx942 LDS-DMA opt-in, default off
  (`kernels/attention/flash_attn_utils.py:1277-1280`).
- **Pitfalls:** The immediate offset moves both the global address and the LDS destination, so M0 is pre-biased
  by `-offset` (`D:393-404`, `D:478-486`). It is only a dword per lane: gfx942 has no 128-bit LDS DMA
  (`kernels/attention/flash_attn_utils.py:1277`), so this costs 4x the VMEM instructions of dwordx4. All wait
  accounting is manual.

### LDS layout set by the DMA: per-wave 4-row sub-blocks + 2-dword pad
- **Situation:** LDS DMA writes 64 lanes x 4 B contiguously, so the lane-to-(row, column) map fixes the layout.
- **Action:** The gfx942 tile is 9 column blocks of 64 B. Each block holds 8 per-wave sub-blocks of 4 rows x
  64 B + 8 B pad (264 B). The gfx950 V3 tile holds 16 slots of 2 x (4 rows x 32 B) + 8 B per block. K operands
  are read with `ds_read_b64` at a per-lane base plus a compile-time offset. Volatile loads stop LLVM from merging
  them into `ds_read2`, whose offset field is too small.
- **Where:** `D:60-73`, `D:143-161`, `D:351-360` (lane map), `D:511-570`, `D:215-218`.
- **Evidence:** LDS totals in code: 63,616 B on gfx942 (`D:116-126`) and 84,736 B on gfx950 (`D:162-166`).
- **Pitfalls:** The gfx950 layout does not fit in 64 KB. A K read must undo the physical row permutation
  (`row_phy`, `D:524-529`).

### Next-tile prefetch sliced into the QK MFMA loop, plus 2-ahead row ids
- **Situation:** A double-buffered KV tile where one burst of loads would stall MFMA issue or leave gaps.
- **Action:** Block 0 of tile i+1 is issued before QK, then one block per NoPE iteration (8 iterations, 9 blocks).
  The row ids for tile i+2 are loaded right after QK of tile i and carried in the loop state, so the dependent
  index-to-row load is hidden.
- **Where:** `D:954-996`, `D:1050-1067`, `D:1835-1868`.
- **Evidence:** not measured.
- **Pitfalls:** Boundary checks are compile-time variants, so the first and middle tiles are each emitted twice
  (`D:1670-1755`, `D:1879-1922`). Code size grows.

### V^T: cooperative `v_perm` transpose on gfx942, transpose-on-read on gfx950
- **Situation:** O = P V needs V with keys along the MFMA K dimension. Here V is the first 512 columns of the K
  tile.
- **Action:** On gfx942 each wave reads a 16x128 slice with 4 `ds_read_b64`. It transposes a 4x8 fp8 block with
  16 `v_perm_b32` and writes it to a Vt region of 4x8 blocks with padded rows (66 blocks). PV then reads two
  `ds_read_b32` per operand. On gfx950, `ds_read_b64_tr_b8` reads V transposed from the KV tile, and a dword swap
  builds two operands, so the 16,896 B Vt region is dropped.
- **Where:** `D:75-84`, `D:573-685`, `D:1044-1048`, `D:1098-1101` (gfx942); `D:1464-1543`, `D:162` (gfx950).
- **Evidence:** not measured. The `_transpose_v` docstring says 12 perms, but the code issues 16 (`D:615-644`).
- **Pitfalls:** PV starts behind a second workgroup barrier per tile (`D:1190`, `D:1201`). On gfx942 the Vt
  hand-off between waves needs it. On gfx950 the swap must follow the `lgkmcnt` wait, or LLVM may hoist it onto
  stale registers (`D:1527-1533`).

### P stays in registers: the S^T fragment is the PV operand
- **Situation:** Avoid an LDS round trip for P between the two GEMMs.
- **Action:** QK computes `S^T = K Q^T` (keys on M, heads on N). Softmax runs on the C fragment (8 or 16 values
  per lane, key order `D:828`). P is packed to fp8 with `cvt_pk_fp8_f32` and fed straight into `O^T = V^T P^T`.
- **Where:** `D:985-1015`, `D:812-834`, `D:895-907`, `D:1171-1174`.
- **Evidence:** not measured.
- **Pitfalls:** P is fp8 here. The V^T key order must match the C-fragment key order.

### Online softmax with exp2, 16-lane-group reductions and a prioritized rescale
- **Situation:** Per-tile softmax on MFMA fragments where each head's values span 4 lane groups.
- **Action:** Scale and mask, take the max over own values, then xor-shuffle at 32 and 16 (same head). Then
  `v_exp_f32` on `(s - m) * log2e` and a sum. O is rescaled in 4 groups of 8 `f32x4` multiplies under
  `s_setprio` 3, 2, 1, 0.
- **Where:** `D:837-892`, `D:688-708`, `D:234-236`, `D:909-920`.
- **Evidence:** not measured.
- **Pitfalls:** The max is pinned to `contract` fast-math, because widening it aborted the test (`D:697-700`).
  `v_exp_f32` has no range reduction (`D:234-236`).

### Wait and priority choreography around the MFMAs
- **Situation:** Two waves per SIMD share the MFMA pipe, and LLVM's default waits are too coarse.
- **Action:** `sched_barrier(0)` fences plus explicit `s_waitcnt lgkmcnt(N)` drain LDS reads in MFMA order. PV
  issues all V reads of a step first, then waits `lgkmcnt` 6, 4, 2, 0 (gfx950) or 4, 0 (gfx942). `s_setprio(15)`
  is set after the first QK MFMA, 14 after QK, 15 during PV and 0 after.
- **Where:** `D:998-1015`, `D:1035`, `D:1116-1182` (waits `D:1139`, `D:1158`), `D:183-202`.
- **Evidence:** not measured.
- **Pitfalls:** `_encode_waitcnt` uses the CDNA3 bit layout (`D:183-187`). Every count is hand-maintained, so
  changing the number of reads in flight means editing the counts.

### Keep 128 accumulators out of phi nodes; peel the first and last tiles
- **Situation:** A large register-resident O crossing runtime branches makes LLVM insert copies or spills.
- **Action:** Branches return only scalars and packed P. PV runs after the merge (`D:944-949`). The first tile
  uses a literal C = 0. Middle tiles run in one `scf.for` that carries O. The last tile fuses rescale, PV, 1/l and
  an LDS reshape into coalesced `dwordx4` stores. On gfx950 the output goes through the other KV buffer, so V reads
  are not overwritten.
- **Where:** `D:1184-1203`, `D:1817-1973`, `D:1317-1435`, `D:1259-1315`, `D:1941-1943`.
- **Evidence:** claimed by comments (`D:946-947`, `D:1187-1188`).
- **Pitfalls:** The output reshape reuses the KV buffer-0 region (`D:121`, `D:1773`). It is safe only after the
  last read of that buffer.

## Transfer to CDNA3 / CDNA4
- **This is the closest FlyDSL relative of MV-5243** (gfx942, gathered rows of one latent KV head, K = V, many
  heads per row). The differences: MV-5243 is bf16 with fp32 softmax and 64 heads, so 16x16x16 bf16 MFMA, 4 waves
  x 16 heads, and 16 KB per 16-key tile.
- **Carries to gfx942:**
  - *LDS-DMA gather + inline-asm issue* (`D:458-509`). This can replace MV-5243's VGPR register ring and decouple
    prefetch depth from VGPRs. Budget: 16 KB / 256 B = 64 dword-DMA wave instructions per 16-key tile (16 per
    wave), against 4 dwordx4 loads per thread today. The LDS layout must follow the 256 B lane-contiguous chunks.
  - *Slice next-tile loads between MFMAs* (`D:981-996`) and *resolve row ids 2 tiles ahead* (`D:1050-1067`).
    MV-5243's int32 global row ids play the role of `kv_page_indices` with page size 1.
  - *Register budget at 2 waves per SIMD* (`D:748-810`, `D:1192`). 128 O registers + Q fit with fp8. For bf16, Q
    for 16 heads x 512 is 64 VGPRs, about 200 per wave in total, so 8 waves can work if no register ring is
    needed. For 64 heads, use two 4-wave groups on alternate KV tiles, merged at row end, or split dims (see
    `flydsl-glm5-monokernel`).
  - *Priorities, explicit waits, O out of phi nodes, peeled last tile with an LDS-reshaped coalesced store*
    (`D:909-920`, `D:1116-1203`, `D:1213-1315`). MV-5243 writes 64 KB of bf16 output per query row.
- **Does not transfer:** fp8 Q, KV and P (MV-5243 keeps bf16 and fp32 softmax); `ds_read_b64_tr_b8` and the V3
  layout (gfx950 only, 84,736 B); split partials + LSE + a reduce kernel (a 16384-row prefill chunk needs no KV
  split). For a bf16 V^T on gfx942, the analog of `D:615-644` is the 2-row `v_perm` pack in
  `kernels/attention/flash_attn_utils.py:2728-2744`.
- **gfx950:** BLOCK_N = 64 and transpose-on-read remove the Vt region and the transpose work. 160 KB of LDS holds
  the 84.7 KB layout at occupancy 1.

## Excerpt
MIT, Copyright (C) 2025-2026 Advanced Micro Devices, Inc. `D:488-493` (inline-asm LDS-DMA issue) and `D:988-1015`
(QK loop with one next-tile block prefetched per iteration):

```python
        def _emit_normal_load():
            voff = _i32(fx.Int32(row_i32) * QK_HEAD_DIM + col_base_i32)
            col_off_imm = block_idx_const * KV_NUM_COLS
            lds_base_sgpr = _uniform_i32(lds_base_i32)
            asm_str = "s_mov_b32 m0, $0\n" "s_nop 0\n" f"buffer_load_dword $1, $2, 0 offen offset:{col_off_imm} lds"
            _inline_asm_void([lds_base_sgpr, voff, _raw(kv_rsrc)], asm_str, "s,v,s")
```

```python
        for nope_pair in range_constexpr(NUM_NOPE_ITERS):
            tile_0 = nope_pair * 2
            tile_1 = nope_pair * 2 + 1

            k0 = [_load_k_from_lds(k_base_i32, 16 * h, tile_0 * BLOCK_K) for h in range_constexpr(P_COMP_SUBS)]
            k1 = [_load_k_from_lds(k_base_i32, 16 * h, tile_1 * BLOCK_K) for h in range_constexpr(P_COMP_SUBS)]

            # Prefetch block nope_pair+1 of next tile (inline asm)
            _maybe_prefetch(nope_pair + 1)

            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(_encode_waitcnt(lgkmcnt=P_COMP_SUBS))

            q_0 = q_nope[tile_0]
            q_1 = q_nope[tile_1]

            if const_expr(nope_pair == 0):
                for h in range_constexpr(P_COMP_SUBS):
                    p_comp[h] = _mfma_fp8(T.f32x4, [k0[h], q_0, c_zero_v4f32, 0, 0, 0])
                rocdl.s_setprio(15)
            else:
                for h in range_constexpr(P_COMP_SUBS):
                    p_comp[h] = _mfma_fp8(T.f32x4, [k0[h], q_0, p_comp[h], 0, 0, 0])

            rocdl.s_waitcnt(_encode_waitcnt(lgkmcnt=0))

            for h in range_constexpr(P_COMP_SUBS):
                p_comp[h] = _mfma_fp8(T.f32x4, [k1[h], q_1, p_comp[h], 0, 0, 0])
```
