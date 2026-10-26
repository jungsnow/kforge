+++
title = "ATOM GLM-5.3-Flash sparse MLA dispatch on gfx950 (_ROPE_PAD 512 -> 576)"
slug = "atom-glm5-sparse-mla-dispatch"
repo = "https://github.com/ROCm/ATOM"
commit = "b968a353300cef0d39d0ee5f7747632a7d851948"   # main on 2026-10-26; every path:line below refers to it
paths = [
  "atom/models/glm5_next.py",
  "atom/model_ops/attention_mla.py",
  "recipes/GLM-5.3-Flash.md",
]
license = "MIT"
arch = ["gfx950"]
lang = "asm"
ops = ["sparse-mla", "mla", "prefill", "decode"]
bottleneck = ["memory"]
techniques = ["zero-pad-geometry", "persistent-kernel"]
numbers = "no kernel timings; recipe: with a zero-width rope (before the pad) GSM8K was 0.0099 on MI355X (recipes/GLM-5.3-Flash.md:183-191)"
curated = "2026-10-26, Claude (Opus 5.5) for Dung Thai"
+++

# ATOM GLM-5.3-Flash sparse MLA dispatch on gfx950 (_ROPE_PAD 512 -> 576)

## What it is
This exhibit is how ATOM serves GLM-5.3-Flash's NoPE sparse MLA on MI355X (latent 512, K = V, 64 heads, top-2048
selected 4 tokens per pool). ATOM widens the latent entry to DeepSeek's 576 with 64 zero lanes and runs aiter's asm
MLA kernels; sparse prefill becomes one qlen-1 row per query token. The exhibit is the dispatch, not a kernel: the
asm kernels are prebuilt code objects. It is in the museum because it is the vendor's gfx950 answer to MV-5243's op,
and because this route has no bf16 kernel on gfx942.

## Techniques

### Pad the latent to the kernel's geometry with zero lanes (_ROPE_PAD)
- **Situation:** an existing kernel family (aiter asm MLA, built for 512 + 64 rope = 576) and a model whose rope
  width is 0.
- **Action:** ATOM materializes a 64-lane rope block held at zero. The latent, KV cache and decode side are 576
  wide; this is exact, because zero lanes add 0 to every QK dot. The pad is dropped at every flash-attention site,
  so per-head q / k stay at 256 (CK caps head_dim at 256).
- **Where:** `atom/models/glm5_next.py:106-131`, `:212-219` (`mla_kv_entry_dim = kv_lora_rank + _ROPE_PAD`),
  `:780-805` (`_ZeroRopePad`), `:840-850`, `:927-944`; `atom/model_ops/attention_mla.py:1020-1046`
  (`_drop_rope_pad`).
- **Evidence:** the recipe (MI355X, `recipes/GLM-5.3-Flash.md:178-198`) reports that the zero-width alternative
  failed in two ways:
  - the asm decode kernel computed the 512 / 576 mismatch silently (GSM8K 0.0099 / 0.0000);
  - Triton's `tl.arange(0, 0)` crashed the cached-prefix prefill.

  The pad-dropping slice is not made contiguous. Per `attention_mla.py:1032-1039` it is bit-identical to a
  contiguous copy and ~1.5 % slower at 4096 tokens, but cheaper than materializing K per chunk per layer.
- **Pitfalls:**
  - the pad costs +12.5 % KV bytes (576 / 512) and 11 % wasted QK MACs (64 of 576 lanes are zero) in a
    memory-heavy op;
  - the cache allocator must be given the padded width, or startup fails (`recipes/GLM-5.3-Flash.md:207-211`);
  - `_ZeroRopePad` is deliberately not an `nn.Module`; wrapping `q_b_proj` would silently skip loading its
    weights (`glm5_next.py:780-788`).

### Dense below index_topk, sparse latent MLA above it
- **Situation:** with 2048 keys or fewer, top-k selects every pool, so sparse attention equals dense causal
  attention exactly.
- **Action:** `use_prefill_mla = is_sparse_mla and max_seqlen_k > topk_tokens`. Otherwise prefill takes the dense
  per-head path: flash-attention on up-projected q / k, with the pad dropped.
- **Where:** `attention_mla.py:2939-2941`, `:2954`, `:3017`; argument in `glm5_next.py:22-31`.
- **Evidence:** exactness is argued in the docstring; not measured by us.
- **Pitfalls:** a prefill-only per-layer cosine check can pass while decode is broken. The recipe saw cosine
  0.9997 on a model that scored 0.0099 (`recipes/GLM-5.3-Flash.md:189-191`). Check decode separately.

### Sparse prefill as qlen-1 rows on the asm MLA kernels
- **Situation:** each prefill token has its own key list.
- **Action:** query rows become a batch of qlen-1 queries (`sparse_cu_seqlens_q`, per-token `sparse_kv_indptr`, last
  page length 1, page size 1). With a bf16 KV cache and no LSE they go to aiter `mla_prefill_fwd`; with an fp8 KV
  cache, or when the LSE is needed, they go to `mla_decode_fwd` with persistent work metadata.
- **Where:** `attention_mla.py:2270-2285`, `:2287-2412`, `:3185-3196`.
- **Evidence:** not measured by us.
- **Pitfalls:** the dense per-sequence `kv_last_page_lens` over-reads in the sparse case (comments at
  `attention_mla.py:2274-2276` and `:2651-2655`).

### Sparse decode through persistent asm mla_decode_fwd
- **Situation:** decode steps with one query token per sequence.
- **Action:** decode rows use the per-token sparse indptr and the persistent-mode work plan (work_meta_data,
  work_indptr, reduce maps) built once per step. In persistent mode the split count (16) is inert because the
  metadata drives the split.
- **Where:** `attention_mla.py:2641-2659`, `:2666-2726`, `:2753-2754`.
- **Evidence:** not measured by us.
- **Pitfalls:** the non-persistent fallback is the gfx942 DCP path, which scales the split count down to keep the
  fp32 logits small under CUDA graphs (`attention_mla.py:2721-2726`).

## Transfer to CDNA3 / CDNA4
- **gfx942:** aiter's asm MLA has no bf16-q / bf16-KV gqa-64 kernel on gfx942. In the MV-5181 harness (tw031,
  2026-10-15) the dispatch aborted the process at `asm_mla.cu:193 get_heuristic_kernel_mla` ("cannot get heuristic
  kernel! q_type:bf16 kv_type:bf16 gqa:64"). On gfx942 only an fp8 KV cache reaches asm, and that changes the cached
  data, so it needs an accuracy check. This route is therefore not a gfx942 baseline for MV-5243.
- **What transfers is the decision rule, not the pad.** A native-512 HIP kernel (MV-5243) avoids the pad's +12.5 %
  bytes and 11 % extra QK MACs, so do not copy the pad into a kernel that can take 512. The dense-below-topk
  shortcut is exact only for rows with 2048 keys or fewer (the start of a sequence), not for the 8K / 100K chunks
  that MV-5243 targets.
- **Line drift:** `_ROPE_PAD` was at `d3b2a3de:atom/models/glm5_next.py:105-130` from ATOM d3b2a3de (2026-09-03)
  through 0ed4975b; the MV-5181 doc cites it as "104-130". Since 9a0a5202 (2026-10-24) it is at
  `glm5_next.py:106-131`.

## Excerpt
`atom/models/glm5_next.py:106-131`, `atom/model_ops/attention_mla.py:2939-2941` and `:2270-2276` plus `:2285` at
the pinned commit. MIT license, Copyright (C) Advanced Micro Devices, Inc.

```python
# GLM-5.3-Flash's MLA is NoPE (`qk_rope_head_dim == 0`), but the ROCm stack
# assumes DeepSeek's geometry throughout: ATOM allocates the paged MLA entry at
# a hard-coded 576 (`aiter_mla.py`), and aiter's asm decode kernel is built for
# a 576-wide query -- it only ASSERTS that on the gfx1250 path, and its dispatch
# table never keys on head_size, so on gfx950 a 512-wide query against a
# 576-wide entry is silently mis-computed rather than rejected. Triton is no
# better off: a zero `KV_PeDim` turns every `tl.arange(0, KV_PeDim)` into
# `arange(0, 0)`, which Triton refuses at compile time, and upstream aiter's
# `gather_kv_b_proj` kernels carry no guard for it -- so a zero-width rope also
# crashes outright under chunked prefill.
#
# So the rope block is materialized at 64 lanes and held at **zero**. That is
# bit-for-bit NoPE -- a zero block contributes `sum(0*0) == 0` to every QK dot
# product -- and it makes the latent/cache side exactly the 576 those kernels
# expect.
# [...]
#     latent / KV cache / decode : kv_lora_rank + 64 = 576
#     per-head qk / prefill      : qk_nope_head_dim  = 256
_ROPE_PAD = 64
# --- attention_mla.py: which prefill path ---
        use_prefill_mla = (
            self.is_sparse_mla and attn_metadata.max_seqlen_k > self.topk_tokens
        )
# --- attention_mla.py: sparse prefill rows ---
        if self.is_sparse_mla:
            paged_cu_seqlens_q = attn_metadata.sparse_cu_seqlens_q
            paged_kv_indptr = attn_metadata.sparse_kv_indptr
            paged_kv_indices = self.sparse_kv_indices_buffer
            # Sparse attention needs one last-page len per query token; the dense
            # kv_last_page_lens (per-seq) would over-read -> illegal access.
            kv_last_page_lens = attn_metadata.sparse_kv_last_page_lens
            max_q_len = 1
```
`[...]` marks the elided lines 121-128 (the CK head_dim and `rope_is_zero_pad` discussion).
