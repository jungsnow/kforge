+++
title = "aiter Triton sparse-attention prefill (_sparse_attn_prefill_kernel, gfx942 branch)"
slug = "aiter-sparse-attn-prefill-triton"
repo = "https://github.com/ROCm/aiter"
commit = "90596736129ccc0bcf720686cf202067a11f110d"   # main on 2026-10-26; every path:line below refers to it
paths = [
  "aiter/ops/triton/_triton_kernels/attention/sparse_attention_dsv4.py",
  "aiter/ops/triton/attention/pa_prefill_sparse.py",
  "aiter/ops/triton/configs/gfx942/triton/attention/sparse_attention_dsv4/DEFAULT.json",
  "aiter/ops/triton/utils/tuned_config_utils.py",
]
license = "MIT"
arch = ["gfx942"]
lang = "triton"
ops = ["sparse-mla", "prefill", "decode"]
bottleneck = ["memory", "latency"]
techniques = ["gather", "index-prefetch", "k-equals-v", "head-packing", "kv-reuse-across-heads", "online-softmax", "fp32-accum", "autotune", "mfma-16x16x16", "mfma-32x32x8"]
numbers = "MI300X, GLM-5.3-Flash H64 D512 top-2048, kernel as at aiter 2e38b240 (autotuned): 8K decode trace config 387.5 us = 1.90x vLLM prod (MV-5244 harness, mi300-9, 2026-10-26); 16384-token prefill chunk 32.6 / 38.8 ms at 8K / 100K = 1.38x / 1.43x prod (MV-5181 Jira comments 97204 / 97208, tw031)"
curated = "2026-10-26, Claude (Opus 5.5) for Dung Thai"
+++

# aiter Triton sparse-attention prefill (_sparse_attn_prefill_kernel, gfx942 branch)

## What it is
One Triton program per (query row, block of BLOCK_H heads) walks the row's ragged list of global int32 row ids
into a flat `[rows, D]` pool where K = V, with an fp32 online softmax and no split-K. `pa_prefill_sparse` launches
it on every arch except gfx950 and gfx1250 (DeepSeek-V4 prefill). On MI300X at the GLM-5.3-Flash shape it is the
best vendor kernel at decode batches 96-128 (1.90x vLLM prod at the 8K trace config), but only 1.38-1.43x prod on
16384-token prefill chunks. Both files changed after the vllm-moreh pin (aiter 2e38b240); see "Versions" below.

"vLLM prod" in this card is vLLM ced6857a `_sparse_attn_prefill_ragged_kernel`: grid (T, 4), BLOCK_H 16, BLOCK_K 16,
4 warps.

## Techniques

### Head block shares each gathered tile; K = V feeds both dots
- **Situation:** many query heads read the same KV rows (MLA latent, 64 heads per rank) and K = V, so the gather
  dominates.
- **Action:** a program loads Q for BLOCK_H heads once and walks the row's keys. Each gathered `[BLOCK_K, D]` tile
  feeds `tl.dot(q, kv^T)` and `tl.dot(p, kv)`. At BLOCK_H 64 one program serves all 64 GLM heads and reads each
  row once; BLOCK_H 32 reads it twice; vLLM prod (BLOCK_H 16) reads it four times.
- **Where:** `sparse_attention_dsv4.py:328-348` (program ids, Q load), `:378-388` (gather), `:398` and `:412`
  (both dots use the same `kv`), `:263` (BLOCK_H in {32, 64}); grid at `pa_prefill_sparse.py:313-321`.
- **Evidence:** MV-5244 counters (mi300-9, 2026-10-26, decode trace configs): this kernel read 0.81x / 0.94x of
  the model bytes at 8K / 100K, prod 2.23x / 1.91x. The low ratio includes 53-59 % L2 hits from the harness's
  shared prompts. The MV-5181 candidate catalog records that its autotune run picked BLOCK_H 32, BLOCK_K 32.
- **Pitfalls:** BLOCK_H 64 keeps a `[64, 512]` fp32 accumulator per program (128 KB, 128 VGPRs per lane at
  4 warps). Which tile wins is not stable (see the autotune technique).

### Slot ids one tile ahead
- **Situation:** the row address depends on an index load (indptr, then indices, then the row). An index load that
  is not hidden serializes every gather.
- **Action:** the first tile's slot ids load before the loop. In the loop, the gather for tile k issues, then
  tile k+1's slot ids load before the QK dot.
- **Where:** `sparse_attention_dsv4.py:360-365`, `:390-396`.
- **Evidence:** not measured separately. The aiter 0dd129e (#6002) message claims int64 index buffers are ~1.5x
  slower (MI325X, DSv4.1 TP4 shape) because "the scheduler leaves gathers outstanding into the next iteration".
- **Pitfalls:** keep the index buffer int32. On main the Triton branch passes int64 through unchanged
  (`pa_prefill_sparse.py:254-263`).

### Gather masked by row validity, offsets in 64 bits
- **Situation:** ragged lists with -1 or out-of-pool entries; pools over 2 GB.
- **Action:** `valid = in_range & (slot >= 0) & (slot < num_kv)`. The load is masked by row, so an invalid row is
  never read (a zero weight does not cancel a NaN row: 0 * NaN = NaN). Invalid columns get -inf scores and p = 0.
  Slot and query indices widen to int64 before the multiply.
- **Where:** `sparse_attention_dsv4.py:367-388`, `:399`, `:409`, `:323-328`.
- **Evidence:** claimed by the code comments: `slot * kv_stride_n` wraps silently near 150M rows, and the q offset
  page-faults past 32K queries.
- **Pitfalls:** the MV-5244 harness pool is ~9.4 GB. A port that computes `slot * 1024 B` in 32 bits wraps silently
  past ~2M rows.

### fp32 online softmax with -inf guards, optional exp2, sink after the loop
- **Situation:** any flash-style sparse attention.
- **Action:** m, l and acc are fp32. alpha and p are guarded against all -inf rows. On main, `USE_EXP2` multiplies
  the scale by log2(e) once and uses exp2. A per-head sink joins the denominator once, after the loop. The output is
  `acc / max(l, 1e-30)`, with an l > 0 guard.
- **Where:** `sparse_attention_dsv4.py:230-234`, `:350-354`, `:398-414`, `:416-434`.
- **Evidence:** not measured.
- **Pitfalls:** l adds the fp32 p (`sparse_attention_dsv4.py:410`) while PV uses the bf16 p (`:412`). With this
  exact running max the
  dominant key's p is exactly 1.0. MV-5244 found that the same mismatch doubled the worst-head error once it used a
  lazy max, and fixed it by summing the bf16-rounded p.

### Autotune over tile, MFMA shape, warps and stages, pruned by LDS
- **Situation:** one kernel for many shapes and arches.
- **Action:** 48 configs: BLOCK_H {32, 64} x BLOCK_K {16, 32, 64} x matrix_instr_nonkdim {16, 32} x warps {4, 8} x
  stages {1, 2}. The prune drops configs whose KV tile (BLOCK_D x BLOCK_K x 2 B x stages) is over the LDS limit
  (64 KB on gfx942). At D 512 this leaves 40. The prune counts only the KV tile.
- **Where:** `sparse_attention_dsv4.py:251-271`, `:237-248`, `:13-27`, `:288-292`.
- **Evidence:** MV-5244 runs of the pinned kernel (mi300-9, 2026-10-26): 387 us vs 504 us at the 8K trace config,
  and 382 us vs 520 us at 100K, in different runs.
- **Pitfalls:** the autotune key is only (num_heads, head_dim, HAS_ATTN_SINK) (`sparse_attention_dsv4.py:290`).
  The first call's T and keys
  per row therefore pick the tile for every later call in the process. The timing search is also load-sensitive
  (aiter e44c1d0 (#5590) message: "which config ran depended on load"). On main the search runs only when
  `SPARSE_ATTENTION_DSV4_TRITON_AUTOTUNE=1` is set before import. Otherwise the list is configs[0]: BLOCK_H 32,
  BLOCK_K 16, nonkdim 16, 4 warps, 1 stage (`tuned_config_utils.py:27-56`).

### Published per-shape tile, launched past the autotuner (main only)
- **Situation:** a fixed serving shape, where a runtime search only adds noise.
- **Action:** `_pinned_prefill_config(H, D)` looks up `_sparse_attn_prefill_kernel_H{H}_D{D}` in the arch's
  DEFAULT.json. The launch calls `_sparse_attn_prefill_kernel.fn` with that tile, EVEN_H / EVEN_D (the all-true
  masks fold away), and the JSON's USE_EXP2, kpack, waves_per_eu and matrix_instr_nonkdim.
- **Where:** `pa_prefill_sparse.py:44-63`, `:292-311`;
  `configs/gfx942/triton/attention/sparse_attention_dsv4/DEFAULT.json:1-22`; `sparse_attention_dsv4.py:336-340`.
- **Evidence:** claimed by aiter 0dd129e (#6002): 2.4-2.9x over the autotune default at H 8 / 16 with 32-640 slots
  per query, and 2.34 -> 1.60 ms per call on DSv4.1-Flash TP4 engine inputs (MI325X, Triton 3.7.1).
- **Pitfalls:** the gfx942 entries cover only H 8 and H 16 at D 512 (BLOCK_H 16, BLOCK_K 16, 1 warp, 2 stages,
  kpack 2). GLM-5.3-Flash at 64 heads per rank falls through to the configs[0] launch.

## Transfer to CDNA3 / CDNA4
- **Arch:** portable Triton. On gfx942 the prune keeps every config except BLOCK_K 64 with 2 stages, and nonkdim
  16 / 32 selects the 16x16x16 or 32x32x8 bf16 MFMA. On gfx950, `pa_prefill_sparse` does not use this kernel: it
  routes to `mla_gluon` (`pa_prefill_sparse.py:222-242`). The kernel itself would get the 160 KB limit there
  (`sparse_attention_dsv4.py:13-27`).
- **MV-5243 (GLM-5.3-Flash sparse MLA prefill, HIP, gfx942):** the HIP kernel already does this card's main idea.
  It runs one workgroup per row for all 64 heads, so each row is read once, and it also prefetches through a
  register ring. Recorded times per 16384-token chunk: this kernel 32.6 / 38.8 ms at 8K / 100K (MV-5181, tw031);
  the MV-5243 kernel 13.6 / 15.1 ms (same harness, mi300-9, a different node). Parts worth copying:
  - slot ids as vector loads one tile ahead (MV-5244 saw scalar slot loads serialize on `lgkmcnt(0)`);
  - row-masked gathers;
  - int64 row offsets.
- **Triton-only:** the autotuner, `num_stages` software pipelining of the gather, and the AMD knobs `kpack`,
  `matrix_instr_nonkdim` and `waves_per_eu`.
- **Versions vs the vllm-moreh pin (aiter 2e38b240):** both files changed after the pin, in e44c1d0 (#5590,
  2026-09-17) and 0dd129e (#6002, 2026-10-15). At the pin the gfx942 branch has
  `attn_sink = attn_sink or torch.empty(1, ...)` (`2e38b240:aiter/ops/triton/attention/pa_prefill_sparse.py:202`).
  With None, this turns HAS_ATTN_SINK on with an uninitialized 1-element sink; with a real `[H]` sink, it raises.
  This is why the MV-5181 harness launches the kernel directly with HAS_ATTN_SINK=False. Main fixes the sink
  handling (`pa_prefill_sparse.py:264-268`).
- **Is main a stronger gfx942 baseline?** Not as shipped. The entry is `pa_prefill_sparse(q, unified_kv,
  kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend, kv_indptr_extend, attn_sink, softmax_scale,
  has_invalid=None, out=None)` (`pa_prefill_sparse.py:66-78`), called as `pa_prefill_sparse(q, kv_pool, idx,
  indptr, None, None, None, None, scale, out=out)`. For H 64 it takes the configs[0] launch, without EVEN_* or
  USE_EXP2 (`:313-321`). That launch is deterministic but not measured, and it is not the BLOCK_H 32 / BLOCK_K 32
  tile that MV-5181's autotune picked. To get a stronger and stable baseline:
  1. Sweep once at T = 16384 with `SPARSE_ATTENTION_DSV4_TRITON_AUTOTUNE=1`.
  2. Pin the winner the way main's published path does: `_sparse_attn_prefill_kernel.fn[(T, cdiv(64, BLOCK_H))](q,
     kv, idx, indptr, torch.empty(1), out, q.stride(0), q.stride(1), q.stride(2), kv.stride(0), kv.stride(1),
     out.stride(0), out.stride(1), out.stride(2), 64, 512, kv.shape[0], scale, HAS_ATTN_SINK=False, BLOCK_D=512,
     EVEN_H=True, EVEN_D=True, USE_EXP2=True, BLOCK_H=.., BLOCK_K=.., matrix_instr_nonkdim=.., waves_per_eu=..,
     kpack=.., num_warps=.., num_stages=..)`. Alternatively, add an `_sparse_attn_prefill_kernel_H64_D512` entry to
     the gfx942 DEFAULT.json.

  The published H16 tile at H 64 (grid (T, 4), 1 warp per program) is also worth one run. It avoids cross-warp QK
  replication but gathers each row 4 times. Its effect is not measured.

## Excerpt
`aiter/ops/triton/_triton_kernels/attention/sparse_attention_dsv4.py:363-412` at the pinned commit, comment and
blank lines removed. MIT license, Copyright (C) Advanced Micro Devices, Inc.

```python
    slot = tl.load(
        kv_indices_ptr + kv_start + k_offsets, mask=k_offsets < kv_len, other=-1
    )
    for k_start in tl.range(0, kv_len, BLOCK_K):
        k_pos = k_start + k_offsets
        in_range = k_pos < kv_len
        valid = in_range & (slot >= 0) & (slot < num_kv)
        slot_off = slot.to(tl.int64)
        kv_ptrs = (
            kv_ptr
            + slot_off[:, None] * kv_stride_n
            + dim_offsets[None, :] * kv_stride_d
        )
        if EVEN_D:
            kv = tl.load(kv_ptrs, mask=valid[:, None], other=0.0)
        else:
            kv = tl.load(kv_ptrs, mask=valid[:, None] & dim_mask[None, :], other=0.0)
        next_k_pos = k_start + BLOCK_K + k_offsets
        slot = tl.load(
            kv_indices_ptr + kv_start + next_k_pos,
            mask=next_k_pos < kv_len,
            other=-1,
        )
        scores = tl.dot(q, tl.trans(kv)) * scale
        scores = tl.where(head_mask[:, None] & valid[None, :], scores, float("-inf"))
        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.where(m_new == float("-inf"), 0.0, _exp(m_i - m_new, USE_EXP2))
        p = tl.where(
            m_new[:, None] == float("-inf"),
            0.0,
            _exp(scores - m_new[:, None], USE_EXP2),
        )
        p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
```
