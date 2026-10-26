+++
title = "aiter Gluon sparse_mla_fwd (gfx942 bf16 path, split-K occupancy policy)"
slug = "aiter-sparse-mla-gluon"
repo = "https://github.com/ROCm/aiter"
commit = "90596736129ccc0bcf720686cf202067a11f110d"   # main on 2026-10-26; every path:line below refers to it
paths = [
  "aiter/ops/triton/attention/sparse_mla.py",
  "aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py",
  "aiter/ops/triton/configs/gfx942/gluon/attention/sparse_mla/DEFAULT.json",
  "aiter/ops/triton/attention/pa_decode_sparse.py",
]
license = "MIT"
arch = ["gfx942", "gfx950"]
lang = "gluon"
ops = ["sparse-mla", "decode", "prefill"]
bottleneck = ["latency", "occupancy", "memory"]
techniques = ["split-k", "gather", "k-equals-v", "buffer-load", "lds-padding", "online-softmax", "fp32-accum", "head-packing", "xcd-remap", "mfma-16x16x16"]
numbers = "MI300X, GLM-5.3-Flash H64 D512 top-2048, kernel = aiter 2ae52469 (same as main): decode B1-B4 33-35 us = ~10x vLLM prod, 8K trace config 422 us = 1.74x (MV-5244 harness, mi300-9, 2026-10-26); 16384-token prefill chunk 35.2 / 44.5 ms at 8K / 100K = 1.27x / 1.25x prod (MV-5181 Jira comments 97204 / 97208, tw031)"
curated = "2026-10-26, Claude (Opus 5.5) for Dung Thai"
+++

# aiter Gluon sparse_mla_fwd (gfx942 bf16 path, split-K occupancy policy)

## What it is
`sparse_mla_fwd` is aiter's Gluon sparse MLA for DeepSeek-V3.2 / V4 and GLM-5 caches. One program per (query row,
split, block of heads) gathers the row's top-k rows into LDS and runs QK, online softmax and PV on MFMA. A
split-K reduce serves small batches. The kernel lives in the gfx950 directory; aiter #5721 (2026-10-06) enabled it
on gfx942 for bf16 q and a bf16 pool only. On MI300X at the GLM-5.3-Flash shape it is the best vendor kernel at
decode batches 4-64, but at prefill it is slower than `aiter-sparse-attn-prefill-triton`.

"Kernel" line numbers below are in `aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py`; plain
`sparse_mla.py` is the wrapper in `aiter/ops/triton/attention/`. "vLLM prod" is vLLM ced6857a
`_sparse_attn_prefill_ragged_kernel`.

## Techniques

### Split-K count from occupancy, re-decided per row at run time
- **Situation:** decode, where T x head blocks is below the CU count.
- **Action:** `_mla_num_splits`: base = T x head_blocks and cta_cap = 2 x CUs / base. If base >= CUs, the split
  count is min(cta_cap, tiles / 16); otherwise it is min(cta_cap, tiles, 8). The launch pads split counts past 2 to
  a multiple of 4. Each program then recomputes the useful split count from its own row's length; surplus programs
  write a neutral partial (m = -inf, l = 0) and exit.
- **Where:** `sparse_mla.py:173-186`, `:760-769`; `pa_decode_sparse.py:689-693`; kernel `:2565-2605`,
  `:2619-2621`.
- **Evidence:** MV-5244 sweep (mi300-9, 2026-10-26; 304 CUs, H 64 = 4 head blocks, 2048 keys = 64 tiles of 32):
  B1-B4 33-35 us (8 splits, ~10x prod), B16 68-69 us (5.1x), B64 222-229 us (1.6x). At B >= 77 the policy returns
  1 split, and B96-B128 take 415-438 us. In the same runs the Triton kernel took 340-350 us.
  The aiter 4b12dc5 (#5721) message claims 3.099 -> 0.400 ms per step for the sparse-MLA decode bucket (MI325X,
  GLM-5.3-Flash TP4 = 16 heads per rank, 131k context).
- **Pitfalls:** GLM prefill (T = 16384) always gets 1 split, so none of this applies to MV-5243.

### Split-K reduce in one memory round trip, bf16 partials
- **Situation:** merging split partials.
- **Action:** partial acc is stored as bf16, unless the caller asks for the partials (`skip_reduce`); this halves the
  split-K traffic. The reduce runs one program per (row, head). It loads every split's (m, l, acc) as one
  `[SPLITS_PAD, D]` tile, gives unused splits a zero weight through a `where` (never 0 x garbage), and multiplies by
  one reciprocal per row.
- **Where:** `sparse_mla.py:776-782`, `:919-945`; kernel `:2756-2784`, `:2798-2937` (unused splits `:2893-2901`).
- **Evidence:** MV-5244 tried bf16 partials in its HIP decode kernel: -3.5 % time at the trace configs but +50 %
  mean error, so it kept fp32 (session notes).
- **Pitfalls:** a split that the adaptive count left unused has an uninitialized part_acc. The reduce must mask
  it, not multiply it.

### gfx942 bf16 walk: gather -> one LDS buffer -> QK -> softmax -> PV, no prefetch
- **Situation:** what actually runs on gfx942 with a bf16 pool.
- **Action:** for each 32-key tile, the row segments load into registers and are stored to the single `kv_smem`
  buffer. K^T is read back through a permuted view for QK, and the same buffer is read as V for PV. Only fp8
  formats take the walk that gathers a tile ahead.
- **Where:** kernel `:1353-1356`, `:1442-1462`, `:1493-1529`, `:1643-1665`, `:2548`, `:608` (`IS_FP8` = format is
  not bf16, which selects the walk).
- **Evidence:** MV-5181 prefill chunk: 35,232 us at 8K. Derived from that number, not measured: 65,536 programs on
  304 CUs at one workgroup per CU is ~216 rounds, so ~163 us per program, or ~2.5 us per 32-key tile.
- **Pitfalls:** on gfx942 the workgroup needs 34,304 B of LDS (34,816 B with the prefill pad), so only one 4-wave
  workgroup fits per CU, and nothing hides the gather latency (`sparse_mla.py:139-170`; the #5721 message says
  this formula matches measured OutOfResources byte counts).

### 16 heads per program on gfx942; warps tile keys, then heads
- **Situation:** 64 heads per rank.
- **Action:** BLOCK_M is 16 for H >= 16. Warps tile the dot's N dimension (keys for QK, latent columns for PV); only
  past 16 heads do they also tile M. The 32- and 64-head programs, which stage Q in LDS at 64 heads, run only on
  gfx950.
- **Where:** `sparse_mla.py:713-718`, `:820-830`; `pa_decode_sparse.py:676-686`; kernel `:425-448`, `:512-520`.
- **Evidence:** not measured by itself.
- **Pitfalls:** at H 64, grid z is 4 head blocks, so every KV row is gathered 4 times per query row, as in vLLM
  prod. With BLOCK_K 32 over 4 N-warps, the `[16, 32]` score tile is half the layout's `[16, 64]` tile, so 2 warps
  compute duplicate QK. Each warp also holds all of Q as the A operand. (Both are inferred from the layout, not
  checked in the ISA.)

### LDS row pitch +16 bf16 for prefill-sized calls
- **Situation:** transposed K reads walk down a column of the KV tile, so the row pitch decides the banks.
- **Action:** the KV tile row is 512 + 8 bf16 by default, and 512 + 16 when T >= 2048 (bf16 dots, except gfx950's
  rope-free walk). gfx950 has its own padded layouts for the 16x16x32 walks.
- **Where:** kernel `:503-511`, `:487-502`; `sparse_mla.py:812-818`; `pa_decode_sparse.py:63`
  (`_PREFILL_MIN_ROWS = 2048`).
- **Evidence:** claimed by the comment at kernel `:504-506` ("KV_LDS_PAD 16 removes those conflicts; it only pays
  when the loop is LDS-bound"). Not measured by us.
- **Pitfalls:** the larger pad costs 512 B more LDS per 32-key tile (34,816 B instead of 34,304 B).

### Gather addressing: per-row base plus constant columns; buffer loads below 2 GB; clamp, not mask
- **Situation:** gathering whole 1 KB rows.
- **Action:** `_cache_load` keeps the per-row offset apart from a constant column arange, so the column part
  folds into the load's immediate offset (one 64-bit pointer per row). Pools under 2 GB use `buffer_load` with
  32-bit offsets. Gathers use `.cg`, and so does Q when there is no split. Full tiles clamp slot reads in range
  instead of masking them. A -1 sentinel gathers a valid key of the same range, not slot 0, which can hold NaN.
- **Where:** kernel `:125-152`, `:824-874`, `:2459-2470`; `sparse_mla.py:739-746`, `:832-833`.
- **Evidence:** not measured by us.
- **Pitfalls:** a GLM pool (~9.4 GB in the MV-5244 harness) is over 2 GB, so gfx942 takes the 64-bit global-load
  path. With bf16 rows at 16 elements per lane, lanes are 32 B apart, which gives a 2-way bank conflict on each
  128-bit LDS store. The fix (BF16_GATHER) is gfx950-only (kernel `:398-404`, `:2300`).

### XCD remap for decode (gfx950 only)
- **Situation:** neighbouring query rows (speculative decoding) read nearly the same KV rows.
- **Action:** program ids are remapped so that rows come in blocks of ceil(nq / XCDs), one block per XCD, and share
  that XCD's L2.
- **Where:** kernel `:2123-2148`; enabled at `sparse_mla.py:834-838`.
- **Evidence:** not measured by us.
- **Pitfalls:** off on gfx942 and for T >= 2048.

## Transfer to CDNA3 / CDNA4
- **gfx942 vs gfx950 in this kernel:**

  | | gfx942 | gfx950 |
  |---|---|---|
  | BLOCK_K | 32 (BLOCK_K 64 needs 68,608 B of LDS) | 64 |
  | MFMA | 16x16x16 | 16x16x32 (`STAGED_K32`, kernel `:2285-2300`) |
  | heads per program | 16 | 16, 32 or 64 |
  | XCD remap | no | decode only |
  | fp8 dots | no: the kernel reads OCP e4m3, gfx942 fp8 is fnuz (`sparse_mla.py:74-79`, `:114-136`) | yes |
  | ASYNC_LDS | no (`sparse_mla.py:189-226`) | fp8 path |

  The `gl.amd.cdna4` intrinsics lower on gfx942 (claimed by #5721).
- **MV-5243:** no new main-loop idea. The gfx942 path gathers each row 4 times and has no prefetch; MV-5243
  already avoids both. Worth checking:
  - the row pitch +16 bf16, if MV-5243's LDS bank-conflict counters are not zero;
  - clamp-not-mask slot reads on full tiles.

  For the decode sibling (MV-5244): per-row adaptive splits with neutral partials, and the one-tile reduce.
- **Versions:** `sparse_mla.py` does not exist at aiter 2e38b240 (vllm-moreh's pin). It arrived in b4c7f8c
  (#4919, 2026-09-18), and gfx942 support came in 4b12dc5 (#5721). The MV-5181 harness vendors aiter 2ae52469,
  which is the same as main for both kernel files (only `_gluon_kernels/common/utils.py` changed after it, +39
  lines). So all numbers above are for main's kernel.
- **Stronger baseline on gfx942?** Not for prefill. The signature is `sparse_mla_fwd(q, kv_buffer, kv_indptr,
  kv_indices, softmax_scale, *, kv_scale=None, kv_lora_rank=512, qk_rope_head_dim=64, kv_splits=None,
  skip_reduce=False, has_invalid=False, dot_precision="bf16", q_scale=None, out=None, return_lse=False,
  attn_sink=None, ...)` (`sparse_mla.py:457-482`), and it returns (out, lse). For GLM, call
  `sparse_mla_fwd(q, kv_pool, indptr, idx, scale, kv_lora_rank=512, qk_rope_head_dim=0, out=out)`. Note that indptr
  comes before indices (the reverse of `pa_prefill_sparse`), and qk_rope_head_dim must be 0: the default 64 fails
  the geometry check (`sparse_mla.py:358-368`). On the same node, MV-5181 measured 35.2 / 44.5 ms for this kernel
  and 32.6 / 38.8 ms for the Triton kernel.

## Excerpt
`aiter/ops/triton/attention/sparse_mla.py:173-186`, then kernel `:1454-1462`, `:1493` and `:1515-1529` at the
pinned commit. MIT license, Copyright (C) Advanced Micro Devices, Inc.

```python
def _mla_num_splits(
    num_queries: int, heads_blocks: int, avg_topk: float, block_k: int = 64
) -> int:
    """Split-K count for the sparse-MLA decode.

    Below one workgroup per CU, split to fill the machine but never past 8.
    """
    num_sms = get_num_sms()
    base_wg = max(1, num_queries * heads_blocks)
    cta_cap = max(1, (2 * num_sms) // base_wg)
    tiles = max(1, math.ceil(avg_topk / block_k))
    if base_wg >= num_sms:
        return max(1, min(cta_cap, tiles // 16))
    return max(1, min(cta_cap, tiles, 8))
# --- kernel _decode_tile, bf16 pool, full tile ---
        else:
            kv = _cache_load(
                seg.alt_ptr, kv_row2, offs_full, fmt.USE_BUFFER_LOAD, CACHE=cfg.GATHER_CACHE,
            )
        kv_smem.store(kv)
    S = _qk_scores(cfg, q_dot, q_rope_dot, kv_smem, rope_smem)
    S = S * qk_scale
    m_block = _rmax(S, 1)
    m_new = _max2(m_i, m_block)
    m_new = gl.where(m_new > neg_inf, m_new, 0.0)  # guard all-masked rows
    p = gl.exp2(S - m_new[:, None])
    alpha = gl.exp2(m_i - m_new)
    l_new = l_i * alpha + gl.sum(p, axis=1)
    v = kv_smem.load(cfg.v_layout)  # [BLOCK_K, KV_DIM]
    p_dot = gl.convert_layout(p.to(gl.bfloat16), cfg.p_layout)
    alpha_pv = gl.convert_layout(alpha, gl.SliceLayout(1, cfg.pv_layout))
    acc = acc * alpha_pv[:, None]
    acc = gl.amd.cdna4.mfma(p_dot, v, acc)
```
The `_cache_load` call is joined onto one line, and the fp8_scalar `p * v_scale` branch at kernel `:1524-1525` is
left out.
