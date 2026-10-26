+++
title = "GEAK-tuned DeepSeek-V4 sparse MLA Triton kernel (SGLang PR #26208)"
slug = "geak-dsv4-sparse-mla-triton"
repo = "https://github.com/sgl-project/sglang"
commit = "3f5e2c76882510a44f1ec31914371a5d9b406762"   # merge commit of PR #26208
paths = [
  "python/sglang/srt/layers/attention/nsa/triton_decode/triton_mla_kernels_decode_fused.py",
  "python/sglang/srt/layers/attention/nsa/triton_decode/triton_mla_kernels_decode_optimized.py",
  "python/sglang/srt/layers/attention/nsa/triton_decode/triton_mla_kernels_decode_common.py",
  "python/sglang/srt/layers/attention/nsa/triton_decode/triton_mla_kernels_decode_dsv4.py",
  "python/sglang/srt/layers/attention/nsa/triton_decode/__init__.py",
  "python/sglang/srt/layers/attention/hip_flash_mla.py",
  "python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py",
]
license = "Apache-2.0"
arch = ["gfx950"]
lang = "triton"
ops = ["sparse-mla", "mla", "decode", "prefill"]
bottleneck = ["memory", "register-pressure", "occupancy", "launch"]
techniques = ["gather", "fused-dequant", "k-equals-v", "head-packing", "kv-reuse-across-heads", "online-softmax", "split-k", "fp32-accum", "autotune", "buffer-load"]
numbers = "E2E 2.10x tok/s (3002->6293), TTFT 3.71x vs SGLang's TileLang path; DeepSeek-V4 8k/1k TP8 c32, MI355 (AMD ROCm blog, 2026-07-13)"
curated = "2026-10-26, Claude curator agent"
+++

# GEAK-tuned DeepSeek-V4 sparse MLA Triton kernel (SGLang PR #26208)

## What it is
DeepSeek-V4 sparse MLA in Triton for MI355X, tuned by AMD's GEAK agent: one program per (token, head block)
gathers top-k rows from an FP8 paged cache, dequantizes in registers and runs one fp32 online softmax, K = V.

A cache row is 584 B: 448 e4m3 NoPE bytes, 64 bf16 RoPE values and 7 UE8M0 scales, one per 64 dims (`F:33-40`).
A token reads a main scope (SWA) and on c4/c128 layers an extra compressed scope, with a valid length per row and
a per-head attention sink (`deepseek_v4_backend_hip_radix.py:975-1061`). SGLang's DSv4 HIP backend also runs
prefill through this decode-API kernel: every token becomes a batch row with s_q = 1
(`deepseek_v4_backend_hip_radix.py:1019-1024`).

PR #26208 ("[AMD] Dsv4/pr2 compressor opt", merged 2026-05-26, parent `7c0fbc8c`) touches 31 files (+8829/-149).
For attention it adds the `nsa/triton_decode/` package (6 new files, 5,950 lines) and a `triton` branch in
`hip_flash_mla.py` (+11/-4). The backend is opt-in, `SGLANG_HACK_FLASHMLA_BACKEND=triton`; the HIP default stays
`tilelang` (`hip_flash_mla.py:11-17`, `:34-46`). No Triton version existed before, so the "before" is the TileLang
kernel in exhibit `sglang-tilelang-sparse-mla`. The package first landed on the `amd/deepseek_v4` branch in #24930
(2026-05-11). On main, #28455 later fixed gfx942 FP8 and #30789 moved it to `sglang/kernels/ops/attention/`.

Published numbers (AMD ROCm blog "GEAK Agent-Driven Optimization of the DeepSeekV4 MLA Kernel", 2026-07-13,
MI355, AMD testing):
- E2E in SGLang against the TileLang path, ISL/OSL 8k/1k, TP8, concurrency 32: 3002.29 -> 6293.05 tok/s (2.10x),
  TTFT 34620 -> 9321 ms (3.71x), ITL 32.16 -> 28.63 ms (1.12x). +16 % to +110 % over concurrency 2-32.
- Prefill kernel against the PyTorch reference (FlashMLA `tests/ref.py`), s_q 4096, d_qk 512, s_kv 8K-64K: 9.13x at
  h_q 64 / topk 512 and 6.92x at h_q 128 / topk 1024. These are FlashMLA `sparse_prefill` shapes. PR #26208 has no
  kernel with that API, so these two numbers do not belong to a file in this commit.
- Decode against the same reference: geomean 4.94x over 26 FlashMLA decode configs (the first Triton version: 0.66x).
- Roofline remark: some changes cut global traffic but raised VGPRs, then spilled or lost occupancy, and were slower.

`F` = `.../triton_decode/triton_mla_kernels_decode_fused.py`, `O` = `..._optimized.py`, `C` = `..._common.py`,
`D4` = `..._dsv4.py`, `TL` = `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py`.

## Techniques

### One program per (token, head block), the whole index list in one pass
- **Situation:** All heads of a token read the same gathered rows, and the grid already has many tokens.
- **Action:** Grid `(cdiv(h_q, BLOCK_H), tokens)`, head block on axis 0. Load 8 Q tiles once, loop over the
  indices in BLOCK_N steps with one softmax state, store bf16 O and LSE. No split-K or combine when topk < 8192.
- **Where:** `F:259-262`, `F:287-340`, `F:346-413` (loop), `F:415-494`, `F:550-551` and `F:691-739`, `O:105-126`.
- **Evidence:** not measured alone; it is inside the blog's decode 4.94x and E2E 2.10x.
- **Pitfalls:** "pid_h first for better cache locality" (`F:259`) assumes neighbouring program ids share a cache.
  MI300X and MI355X (SPX) send workgroups round-robin to 8 XCDs, so the head blocks of a token hit different L2s. With
  BLOCK_H < h_q, every head block gathers the same rows again.

### Gather and FP8 dequant fused; the D tile is the scale group
- **Situation:** Paged FP8 KV with one scale per 64 dims, where a dequant pass would write and re-read bf16.
- **Action:** Per BLOCK_N indices: clamp -1 to 0, split into (block, slot) in int64, load seven [BLOCK_N, 64]
  uint8 tiles plus the RoPE bytes, multiply by `exp2(ue8m0 - 127)`. The tile is 64 wide, so a scale is per key.
- **Where:** `F:350-375` (index to byte offset), `F:92-133` (scales, tile loads), `F:137-170` (dequant + QK).
- **Evidence:** claimed by the docstring of side-branch PR #25878 (MI355X, h_q > 64, two scopes; not in this
  commit): fused no-split-K vs separate gather + attention 169 vs 194 us at 256 tokens, 2761 vs 3063 us at 4096.
- **Pitfalls:** The bytes are bitcast as OCP e4m3 (`tl.float8e4nv`, `F:137`), but on gfx942 both cache writers
  store e4m3fnuz (`python/sglang/jit_kernel/triton_store_cache.py:9`,
  `python/sglang/srt/layers/attention/dsv4/quant_k_cache.py:8`). Read as OCP,
  every value doubles (bias 7 vs 8) and the FNUZ codes 0x7F/0xFF (+-240) become NaN. #28455 (`5e6d7c16`) switched
  gfx942 to `tl.float8e4b8`. RoPE is read as two stride-2 byte loads and re-packed (`F:123-125`, `F:172`) because
  the cache is viewed as uint8.

### One register tile serves as K and as V
- **Situation:** MLA latent with K = V (DSv4's V includes the RoPE dims, d_v = 512).
- **Action:** Each dequantized tile `kv_i` [BLOCK_N, 64] goes into QK as `tl.trans(kv_i)` and into PV as `kv_i`.
  O is eight [BLOCK_H, 64] fp32 accumulators, one per D tile.
- **Where:** `F:137-174` (QK), `F:184-193` (PV), `F:272-279` (accumulators).
- **Evidence:** not measured. Curator's arithmetic at BLOCK_H 64, BLOCK_N 128, 4 warps: O 128 + Q 64 + kv tiles 128
  = 320 registers per lane before scores, which fits the blog's spill remark.
- **Pitfalls:** All eight kv tiles stay live through the softmax. QK wants keys on N and PV wants keys on K, so the
  compiler builds two operand layouts (probably through LDS; ISA not inspected). The bf16 fallback kernel
  (`C:171-225`) reloads V from the gathered buffer and so reads every row twice.

### Ragged masking: tile skip, clamp-and-mask, sink at the end
- **Situation:** Index lists padded with -1, a valid length per row, empty rows, a per-head sink.
- **Action:** Skip whole tiles at or past `topk_len`. Slots that are -1 or past the length are invalid: clamp the
  index to 0, load with `other=0`, score -inf, P 0. Alpha every tile (no lazy rescale). Finalize adds
  `exp(sink - m)` to the denominator; a row with no valid key writes 0 and LSE +inf.
- **Where:** `F:342-361`, `F:176-183`, `F:415-436`.
- **Evidence:** blog: all 304 prefill and 4,748 decode FlashMLA test cases pass.
- **Pitfalls:** Scale and LOG2E are two multiplies (`F:176`, `F:181-182`); TileLang folds them (`TL:1603-1607`).
  `tl.where(valid_2d, kv, 0)` after a load with `other=0` is dead VALU (`F:139`). A part-valid tile does full work.

### Split-K only when the grid is small; fp32 partials; graph-safe buffers
- **Situation:** Decode at <= 8 tokens, h_q 128 at medium batch, or topk >= 8192: too few programs for 256 CUs.
- **Action:** A third grid axis of 2, 4 or 8 splits. Each split normalizes and stores fp32 O and LSE; a combine
  kernel per split count merges by max-LSE and folds the sink. Partials come from a pool keyed by shape, so graph
  capture records no new allocations.
- **Where:** `F:1281-1284`, `F:1507-1577` (fp32 store at `F:1528`), `F:2190-2377`, `F:2716-2777`, `F:2830-2888`.
- **Evidence:** claimed in code comments (MI355X): split 8 is "8-33% faster than sk=4" at <= 4 tokens and high
  topk (`F:2871-2873`); each `torch.empty` in a captured graph costs "~7-8us replay overhead" (`F:2899-2900`).
- **Pitfalls:** Pool buffers are shared by all calls of one shape (`F:2753-2771`); two such kernels in flight on
  different streams would race. The thresholds are for 256 CUs (`O:56-85`, "empirically on MI355X" at `O:68`).

### Shape-bucketed autotune, config pruning, a 2 GiB buffer-ops guard
- **Situation:** Token count changes every serving step, and the KV pool can exceed 2 GiB.
- **Action:** Autotune key = token count rounded up to a power of 2, h_q, topk (`C:22-39`). Prune BLOCK_H > h_q,
  and BLOCK_H 16 above 8 tokens. Fused-kernel configs: BLOCK_H 16-128 x BLOCK_N 64/128 (16/32 for topk >= 8192),
  num_warps 4 (two use 8), num_stages 1. Above 2 GiB of cache, turn AMD buffer ops off for the launch (32-bit offsets).
- **Where:** `F:201-217`, `F:746-785`, `F:1176-1214`, `F:1921-1935`, `F:497-500`, `F:547-548`, `F:732-737`.
- **Evidence:** claimed in code: BLOCK_H 16 is "~10% faster in CUDA graph replay" at <= 8 tokens (`F:1183-1184`).
- **Pitfalls:** Importing `D4` creates `.triton_cache` inside the package and sets `TRITON_CACHE_DIR` for the
  whole process (`D4:25-28`). No `waves_per_eu` or `matrix_instr_nonkdim` is set; GEAK v4.2 recommends both for
  this operator (claimed by GEAK perf_knowledge, v4.2.0 `perf_knowledge/operators/sparse_attention_nsa/tuning.md:28-33`).

## Before and after: TileLang (default) vs this kernel
| | TileLang `dpsk_v4_fp8_attention_fwd` | Triton `triton_fp8_attention_fwd` |
|---|---|---|
| launches | partial + combine on every call (`TL:2526-2589`) | 1, unless split-K or the gather fallback is chosen (`F:691-739`, `O:134-196`) |
| partial O | bf16 [b, s, groups, h, 512] (`TL:1690`) | none; fp32 when split (`F:1528`) |
| KV staging | uint32 words to LDS, integer dequant to a bf16 LDS tile (`TL:1755-1797`) | uint8 tiles to registers, float dequant (`F:104-138`) |
| tiles | 64 heads x 64 keys, 512 thr (gfx950); x 32 keys, 128 thr (gfx942) (`TL:2495-2498`) | BLOCK_H 16-128 x BLOCK_N 64/128, autotuned (`F:201-217`) |
| 448 + 64 | two GEMMs for QK, two for PV (`TL:1817-1830`, `TL:1849-1860`) | eight 64-wide dots, tile 7 is bf16 RoPE (`F:137-193`) |
| sink | in the combine (`TL:2361-2376`) | in the finalize (`F:419-426`) |

## Transfer to CDNA3 / CDNA4
- **gfx950 only as merged.** Tuning, thresholds and the FP8 dialect are MI355X-only (`O:68`, `F:137`). gfx950 has
  `mfma_f32_16x16x32_bf16` and LDS transpose reads (`ds_read_b64_tr_b16`); gfx942 has neither, so there a K = V tile
  needs a second layout or extra LDS reads for the PV operand. Not measured on gfx942.
- **For MV-5243** (gfx942 HIP, bf16 [rows, 512], K = V, 64 heads, top-2048, one WG of 4 waves x 16 heads per row):
  - *Already the same:* one WG per row with all 64 heads (BLOCK_H 64 here), fused gather, no split-K at 16384
    rows, fp32 softmax. This kernel confirms the design and has nothing new to copy there.
  - *Larger key step per trip:* 64-128 keys per loop trip (`F:209-214`) vs 16 in the HIP kernel: 4-8x fewer
    trips, each with its barriers and softmax reductions. A GEAK v4.2.0 (`9af7c589`) learned note claims k-block
    32 -> 64 gave -11.6 % on a gathered MLA-latent prefill on gfx950
    (`kernel_workflow/knowledge/learned/retile-to-one-program-per-query-*.md:34`).
  - *One copy of the tile for K and V* (`F:137-193`): if the HIP kernel keeps a V^T copy per tile, removing it
    halves LDS per tile and makes room for the larger key step (see `flydsl-glm5-monokernel` for a V-from-K read).
  - *Do not split heads to buy occupancy:* Triton's BLOCK_H (`F:771-781`) is a register knob. In MV-5243 the LDS
    tile sets 1 WG per CU, and fewer heads per WG keeps the same tile and gathers every row twice. A GEAK learned
    note measured the reverse change, 16 -> 64 heads per WG, at 1.87x on gfx950, because it removed the re-gather
    (`kernel_workflow/knowledge/learned/pack-heads-per-workgroup-*.md:30`).
  - *Guard large pools* (`F:497-500`): buffer offsets and `num_records` are 32-bit. A pool above 2-4 GiB needs a
    64-bit base per row or global loads.
  - *Does not carry:* FP8 layout and dequant, split-K and combine, MI355X thresholds, autotune, sink.
- **As a vendor baseline for MV-5243: no.** The math matches (K = V, d_qk = d_v = 512, so no 576 pad), but the KV
  operand must be the DSv4 FP8 layout (`F:33-40`, `F:366-375`). A bf16 pool would have to be re-encoded with 448 of
  512 dims in e4m3, read at 584 instead of 1024 B per row: faster for the wrong reason, with FP8 error in the
  output. Dims 448-511 are read as raw bf16; no RoPE math runs, so no RoPE input is needed. The only kernel that
  takes bf16 KV (`C:103-282`, launched by `run_unified_attention`, `C:290-346`) needs a gathered
  [tokens, topk, 512] buffer: 2 MiB per row at top-2048, chunked at 2 GiB (`C:529-551`). Keep
  `sglang_triton_pad576`. For an FP8-KV what-if, call
  `sglang.srt.layers.attention.nsa.triton_decode.triton_fp8_attention_fwd` (`.../triton_decode/__init__.py:48-98`; at `08f15e76` it
  is `sglang.kernels.ops.attention.nsa_triton_decode.triton_fp8_attention_fwd`, same signature, gfx942 fixed) with
  q [T, 1, 64, 512] bf16; k_cache a [blocks, block_size, 1, 584] uint8 view holding block_size x 576 B of data,
  then block_size x 8 B of scales; indices [T, 1, 2048] int32 (-1 pad, id = block * block_size + slot);
  topk_length [T] int32; head_dim_v 512; softmax_scale 256**-0.5; attn_sink None. One scope at topk 2048 runs
  `_fused_gather_attn_dsv4_kernel` once (`O:105-126`, `F:691-739`).

## Excerpt
Apache-2.0 (sgl-project/sglang). `F:137-140` and `F:172-193`, from `_process_kv_block_aggressive`: dequant, QK with
K = V, online softmax, PV. Tiles 1-6 and accumulators 1-6 repeat the same lines.

```python
    nope_fp8_0 = nope_uint8_0.to(tl.float8e4nv, bitcast=True)
    kv_0 = (nope_fp8_0.to(tl.bfloat16) * scale_bf16_0[:, None]).to(tl.bfloat16)
    kv_0 = tl.where(valid_2d, kv_0, 0.0)
    qk += tl.dot(q_0, tl.trans(kv_0)).to(tl.float32)
    # ... tiles 1-6 ...
    kv_7 = (rope_lo | (rope_hi << 8)).to(tl.bfloat16, bitcast=True)
    kv_7 = tl.where(valid_2d, kv_7, 0.0)
    qk += tl.dot(q_7, tl.trans(kv_7)).to(tl.float32)

    qk = qk * sm_scale
    qk = tl.where(valid[None, :], qk, NEG_INF)

    m_ij = tl.max(qk, axis=1)
    m_new = tl.maximum(m_i, m_ij)
    alpha = tl.where(m_i == NEG_INF, 0.0, tl.math.exp2((m_i - m_new) * LOG2E))
    p = tl.where(qk == NEG_INF, 0.0, tl.math.exp2((qk - m_new[:, None]) * LOG2E))
    l_new = alpha * l_i + tl.sum(p, axis=1)
    p_bf16 = p.to(tl.bfloat16)

    acc_0 = acc_0 * alpha[:, None] + tl.dot(p_bf16, kv_0).to(tl.float32)
    # ... acc_1 to acc_6 ...
    acc_7 = acc_7 * alpha[:, None] + tl.dot(p_bf16, kv_7).to(tl.float32)
```
