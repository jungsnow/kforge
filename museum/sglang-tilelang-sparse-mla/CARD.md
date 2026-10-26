+++
title = "SGLang TileLang sparse MLA partial + combine (DeepSeek-V4 FP8 and DSA bf16)"
slug = "sglang-tilelang-sparse-mla"
repo = "https://github.com/sgl-project/sglang"
commit = "3f5e2c76882510a44f1ec31914371a5d9b406762"   # merge commit of PR #26208; the TileLang file is unchanged by it
paths = [
  "python/sglang/srt/layers/attention/dsa/tilelang_kernel.py",
  "python/sglang/srt/layers/attention/hip_flash_mla.py",
]
license = "Apache-2.0"
arch = ["gfx942", "gfx950"]
lang = "tilelang"
ops = ["sparse-mla", "mla", "decode", "prefill"]
bottleneck = ["memory", "lds-bandwidth", "occupancy"]
techniques = ["gather", "fused-dequant", "k-equals-v", "head-packing", "kv-reuse-across-heads", "online-softmax", "split-k", "fp32-accum"]
numbers = "none for the kernel itself; it is the E2E baseline (3002.29 tok/s, TTFT 34620 ms) in AMD's GEAK blog, DeepSeek-V4 8k/1k TP8 c32, MI355"
curated = "2026-10-26, Claude curator agent"
+++

# SGLang TileLang sparse MLA partial + combine (DeepSeek-V4 FP8 and DSA bf16)

## What it is
SGLang's TileLang sparse MLA for ROCm: each partial CTA takes one token, 64 heads and a group of 32- or 64-key
tiles gathered into LDS; a combine kernel merges the groups. The DeepSeek-V4 default on HIP.

Two entry points share the design in `TL` = `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py`:
- `dpsk_v4_fp8_attention_fwd` (`TL:2474-2589`): DeepSeek-V4, FP8 paged cache (448 e4m3 + 64 bf16 + 7 UE8M0 scales
  per row), main and extra scope, attention sink. It is the HIP default, `SGLANG_HACK_FLASHMLA_BACKEND=tilelang`
  (`hip_flash_mla.py:11-17`, `:34-39`), and the baseline that the GEAK Triton kernel replaced in AMD's blog
  (exhibit `geak-dsv4-sparse-mla-triton`: 2.10x E2E tok/s, 3.71x TTFT, DeepSeek-V4 8k/1k TP8 c32, MI355).
- `tilelang_sparse_fwd` (`TL:1333-1403`): DSA (DeepSeek-V3.2 style), bf16 KV [rows, 576] with global row ids and
  top-2048. This one has MV-5243's shape apart from the 64-dim tail.

No kernel-level numbers are published for either. PR #26208 only moved the TileLang import into its branch.

## Techniques

### Split-K sized to fill the CUs, then a combine on every call
- **Situation:** One code path for decode (few tokens, need parallel work over keys) and prefill (many tokens).
- **Action:** `_pick_inner_iter` picks the largest power-of-two count of key tiles per CTA that still leaves
  `block_per_cu` CTAs per CU. Grid = tokens x head replicas x groups. Each group writes a normalized partial O and
  a log2 LSE; the combine merges active groups by max-LSE and folds the sink.
- **Where:** `TL:74-88`, `TL:1654-1658`, `TL:1698-1700`, `TL:1861-1881`, `TL:2223-2465`, `TL:2504-2505`,
  `TL:2541-2547` (one inner_iter per scope), `TL:2576-2589`.
- **Evidence:** not measured.
- **Pitfalls:** The combine always runs, even with one group per scope at prefill sizes, and the two scopes are
  always separate groups (`TL:1742`, `TL:1885`). Partial O is bf16 (`TL:1690`), so the merge sums rounded values.
  Curator's arithmetic: at 64 heads the bf16 partial is 64 KB per token per group, written and read back: at least
  1 GiB of extra traffic per 8192-token call with one group, double with both scopes, besides the final output.

### Gather packed rows into LDS, dequantize FP8 with integer bit operations
- **Situation:** FP8 KV with power-of-two (UE8M0) scales, where a float multiply per element is not needed.
- **Action:** View the cache as uint32 words (`_build_fp8_combined_view`). Per tile, write the index list and mask
  to LDS, copy each row's 144 data words and 2 scale words to LDS, then build bf16 bits: sign, e4m3 exponent plus
  the scale byte minus 7, mantissa shifted by 4. The 64-dim bf16 tail is unpacked from the same words.
- **Where:** `TL:1534-1556`, `TL:1628-1633`, `TL:1746-1770` (gather), `TL:1772-1797` (dequant), `TL:1799-1811`.
- **Evidence:** not measured.
- **Pitfalls:** Curator's reading: exponent field 0 is not special-cased, so e4m3 zero and subnormal codes decode
  to about +-2^(s-134), not 0. The bias 7 is OCP, but on gfx942 the cache writer stores e4m3fnuz with bias 8
  (`python/sglang/jit_kernel/triton_store_cache.py:9`), so NoPE values decode 2x too large there. #28455 fixed
  this in the Triton kernel only; the decode is unchanged at `08f15e76` (its `tilelang_kernel.py:1823`), where
  TileLang is still the gfx942 default. Packed words, unpacked words and the bf16 tile all pass through LDS.

### One bf16 LDS tile for K and V; Q in registers; P through LDS
- **Situation:** MLA latent with K = V, 448 + 64 dims.
- **Action:** Q stays in register fragments. Per tile: S = Q K^T as two GEMMs (448 and 64), online softmax, P cast
  to bf16 into `S_shared`, then O += P V as two GEMMs that read the same `KV_shared` and `K_tail_shared`.
- **Where:** `TL:1701-1720`, `TL:1817-1830`, `TL:1848-1860`.
- **Evidence:** not measured.
- **Pitfalls:** P makes one LDS round trip per tile. Curator's arithmetic for the gfx942 config (BI 32, 128
  threads): about 54 KB of LDS before TileLang merges buffers, so 1 CTA of 2 waves per CU, with `num_stages` 1
  (`TL:2498`). The gfx950 config (BI 64, 512 threads) needs about 109 KB, so 1 CTA per 160 KB CU, while the host
  assumes `block_per_cu` 2 (`TL:2496`).

### Softmax with the scale folded into exp2; masks start at -inf
- **Situation:** fp32 online softmax over masked, ragged tiles.
- **Action:** `sm_scale * log2e` is one constant; scores start at 0 (valid) or -inf (masked) before the GEMM adds
  into them; alpha and the O rescale run every tile; fast math is on. A group past the valid length writes only
  its LSE (-2^30) and the combine skips it.
- **Where:** `TL:1579`, `TL:1603-1607`, `TL:1737-1742`, `TL:1813-1847`, `TL:1882-1884`, `TL:2306-2314`.
- **Evidence:** not measured.
- **Pitfalls:** No lazy rescale: 64 x 512 fp32 multiplies per tile for alpha (`TL:1844-1847`). The valid-length
  skip works on whole groups of `inner_iter` tiles; inside a group, invalid rows are still gathered (index 0).

### Heads in blocks of 64; more heads replicate the CTA
- **Situation:** h_q 64 or 128 per rank on one shared latent.
- **Action:** H_per_block = 64 (or the next power of two, at least 16). Above 64 heads, h_q must be a multiple of
  64 and each 64-head replica is a separate CTA. All heads in a CTA share one gathered tile.
- **Where:** `TL:1644-1652`, `TL:1728-1735`.
- **Evidence:** not measured.
- **Pitfalls:** At 128 heads every row is gathered twice, once per replica. Below 64 heads the MFMA rows are
  padded to the power of two.

### DSA bf16 variant: the same partial + combine over global row ids
- **Situation:** bf16 latent cache [rows, 1, 576] and per-token top-2048 global row ids (DeepSeek-V3.2 style DSA).
- **Action:** Gather rows straight into a bf16 LDS tile (index < 0 masked, read row 0), two QK GEMMs, P through
  LDS, one PV GEMM over the 512 latent dims, bf16 partials, then `sparse_mla_fwd_decode_combine`. Q goes to LDS
  only when a CTA does one tile (`inner_iter` 1), otherwise it stays in registers.
- **Where:** `TL:827-995` (partial), `TL:882-898`, `TL:929-940`, `TL:947-977`, `TL:1005-1081` (combine),
  `TL:1333-1403` (host).
- **Evidence:** not measured.
- **Pitfalls:** `topk == 2048` is asserted here (`TL:1345`). There is no valid-length input; pad short rows with
  -1. gfx942 uses BI 32 and 128 threads (`TL:1369-1372`). Curator's arithmetic: with 64 heads and `inner_iter` 1
  (about 9 tokens or fewer on gfx942), Q in LDS alone is 72 KB, more than gfx942's 64 KB.

## Transfer to CDNA3 / CDNA4
- **Both archs have configs** (`TL:1347-1384`, `TL:2495-2498`): for the bf16 and DSv4 kernels, BI 32 / 128 threads
  on gfx942 (304 CUs, 1 CTA per CU assumed), BI 64 / 256-512 threads on gfx950 (256 CUs, 2 assumed). The FP8 DSA
  kernel uses BI 64 / 256 threads on both (`TL:1352-1355`). GEAK v4.2 says no AMD-tuned TileLang
  sparse-attention kernel exists (claimed by GEAK perf_knowledge, v4.2.0
  `perf_knowledge/operators/sparse_attention_nsa/backends/tilelang.md:21-26`);
  this file disproves that.
- **What it shows for MV-5243** (gfx942 HIP, bf16 [rows, 512], K = V, 64 heads, top-2048):
  - *One LDS tile for both K and V* (`TL:1795-1797`, `TL:1817-1860`) is the TileLang answer to K = V: no V^T copy,
    at the cost of a P round trip through LDS.
  - *No split-K at prefill:* `_pick_inner_iter` gives one group at 16384 rows, as in the HIP kernel. Skip the
    combine when there is one group; this file does not.
  - *Do not copy:* integer FP8 decode (bias and zero handling above), bf16 partials, a 2-wave CTA on gfx942 with
    no copy/compute overlap.
- **Extra bake-off entry for MV-5243 on gfx942.** `tilelang_sparse_fwd` takes 576-wide q and kv, like
  `sglang_triton_pad576`. At sglang `08f15e76` it is `sglang.kernels.ops.attention.dsa.tilelang_kernel.tilelang_sparse_fwd`
  (`python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:1360` at `08f15e76`, where topk only has to be a
  multiple of 64). Call it with q [T, 64, 576] bf16 (dims 512-575 zero), kv [rows, 1, 576] bf16, indices
  [T, 1, 2048] int32 (-1 pad), sm_scale 256**-0.5, d_v 512. It returns [1, T, 64, 512] bf16. Expect it below
  the Triton entry (bf16 partial round trip, 2 waves per CU), but that is a guess until the harness runs it.

## Excerpt
Apache-2.0 (sgl-project/sglang). `TL:1780-1797` (integer FP8 to bf16 into LDS) and `TL:1848-1860` (P through LDS,
then PV from the same K tile), from `dpsk_v4_fp8_partial_kernel`.

```python
                        for bi_i, d_i in T.Parallel(BI, D):
                            word_idx = d_i // 4
                            byte_in_word = d_i % 4
                            word = K_packed_shared[bi_i, word_idx]
                            b_u32 = (
                                word >> T.Cast("uint32", byte_in_word * 8)
                            ) & T.uint32(0xFF)
                            sign_bf = (b_u32 & T.uint32(0x80)) * T.uint32(0x100)
                            exp_e4 = (b_u32 & T.uint32(0x78)) >> T.uint32(3)
                            mant_bf = (b_u32 & T.uint32(0x7)) * T.uint32(0x10)
                            scale_byte = scale_byte_local[bi_i, d_i // NOPE_TILE]
                            exp_combined = exp_e4 + scale_byte - T.uint32(7)
                            bf16_bits = (
                                sign_bf | (exp_combined << T.uint32(7)) | mant_bf
                            )
                            KV_shared[bi_i, d_i] = T.reinterpret(
                                BF16, T.Cast("uint16", bf16_bits)
                            )
                        # ... tail unpack, QK GEMMs, softmax ...
                        T.copy(acc_s, S_shared)
                        T.gemm(
                            S_shared,
                            KV_shared,
                            acc_o,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.gemm(
                            S_shared,
                            K_tail_shared,
                            acc_o_tail,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
```
