+++
title = "Moreh GLM-5.3-Flash sparse MLA decode with power-aware split-K (HIP, gfx942), MV-5244 v10.2"
slug = "moreh-sparse-mla-decode"
repo = "moreh-dev/vllm-moreh (local branch dungthai/mv5244-sparse-mla-hip-decode, not pushed)"
commit = "8ff80fe3"
paths = ["src/aiter_moreh/csrc/glm53flash_sparse_mla/sparse_mla_decode.cu"]
license = "MIT"
arch = ["gfx942"]
lang = "hip"
ops = ["sparse-mla", "decode", "attention"]
bottleneck = ["memory", "power", "latency"]
techniques = ["split-k", "split-softmax", "kv-reuse-across-heads", "head-packing", "register-ring-prefetch", "lds-double-buffer", "lds-swizzle", "transpose-in-lds", "lazy-rescale", "bf16-exact-softmax", "mfma-16x16x16", "mfma-vgpr-form", "gather", "k-equals-v"]
numbers = "8K trace config 165.6 us = 4.39x vLLM prod, 2.54x the best vendor candidate, 44 % of measured HBM; 100K 163.1 us = 3.31x; B256 284 us = 50 %; B1-B2 0.79-0.86x the best candidate; MV-5181 harness cache-cold, mi300-9, 2026-10-26"
curated = "2026-10-26, kforge (from the MV-5244 session)"
+++

# Moreh GLM-5.3-Flash sparse MLA decode (HIP, gfx942)

## What it is
The MV-5244 decode kernel for GLM-5.3-Flash DSA attention: the same operator as MV-5243, with T at most 256 graph
rows. Some rows are padding and have no keys. It shares its tile loop with the prefill kernel
(museum/moreh-sparse-mla-prefill). What is specific here is the split-K schedule, sized for a power-capped chip, and
the merge.

## Techniques
### Row-aligned split-K sized for the power cap
- **Situation:** Decode has few rows. One workgroup per row leaves most CUs idle, and production has no split-K, so
  it takes about 350 us flat for B ≤ 64.
- **Action:**
  - Each row with keys gets S = clamp(260 / rows, 1, 32) equal tile ranges, one workgroup per (row, split). A
    workgroup never straddles two rows, and padding rows cost nothing.
  - The row prefix is computed on the device in LDS.
- **Where:** `sparse_mla_decode.cu:87-135`.
- **Evidence:** Under the 750 W cap the clock fell from 1.93 to 1.56 GHz as busy CUs went from 192 to 304, and
  about 258 busy CUs was fastest. Stream-K over all 304 CUs was slower (MV-5244 session, mi300-9).
- **Pitfalls:** S is computed on the device, so a host-side guess of the grid must match `:397-398`. A merge must
  skip splits that wrote nothing (`:134`, `:357`).

### Merge: every split load issued before the log-sum-exp wait
- **Situation:** At B = 1 the merge was a large share of the time.
- **Action:**
  - One wave per (row, head, 128-dim quarter). Lane c owns split c.
  - All N partial loads are issued first, then one cross-lane max and one sum, so an item costs about two memory
    round trips.
- **Where:** `sparse_mla_decode.cu:305-362`.
- **Evidence:** The B1 merge went from 11.6 to 4.9 us (v9 to v10).
- **Pitfalls:** A fused in-kernel merge was rejected: VGPR spills pushed the main kernel from 150 to 215 us.

### Partials in fp32, not bf16
- **Situation:** bf16 partials halve the partial bytes.
- **Action:** Keep fp32 O and the log2-sum-exp per (unit, head).
- **Where:** `sparse_mla_decode.cu:294-298`.
- **Evidence:** bf16 partials were 3.5 % faster at the trace configs, but the mean error rose 50 % (3.0e-6). Rejected.
- **Pitfalls:** The workspace is fp32 [records, 64, 512], owned by the caller (`:366-368`).

### Caller-owned workspace, graph-capture friendly
- **Situation:** vLLM decode runs inside CUDA graphs, so allocating inside the call breaks capture.
- **Action:** part_o, part_lse and row_off are passed in and need no initialization. The kernel writes row_off for
  the merge.
- **Where:** `sparse_mla_decode.cu:366-371`, `:384-392`.
- **Evidence:** It was integrated behind `VLLM_MOREH_SPARSE_MLA_HIP_DECODE` with an eager warm-up on the first
  uncaptured call.
- **Pitfalls:** The records bound (`:386`) must follow the split rule.

### Shared tile loop
- **Situation:** Gather, QK, softmax and PV for 16-key tiles.
- **Action:** The same as the prefill card: register ring, two LDS copies, S^T feeding PV, lazy rescale with a
  bf16-consistent l.
- **Where:** `sparse_mla_decode.cu:11-16`, `:138-283`. The prefill file holds the same loop at `:94-236`.
- **Evidence:** v10.2 reads 1.03x / 1.11x the model bytes (production 2.23x / 1.91x).
- **Pitfalls:**
  - Batching all K+V LDS reads spills.
  - s_load slot ids serialize on lgkmcnt(0).
  - Conditional prefetch emits vmcnt(0).

### Poison out-of-contract units
- **Situation:** A unit longer than the 128-tile slot table would read wrapped slots and return finite wrong values.
- **Action:** Write NaN, which carries through the merge.
- **Where:** `sparse_mla_decode.cu:284-286`.
- **Evidence:** Covered by a test in the op suite (33 tests, fp32 reference).
- **Pitfalls:** The dispatch guard `numel <= 2048 * T` must hold, and it does for GLM's index_topk.

## Transfer to CDNA3 / CDNA4
- **Power-aware sizing** (aim for about 260 busy CUs, not all 304) is a gfx942 MI300X finding at 750 W. Measure it
  again on MI355X, which has a different cap and 256 CUs.
- **The merge design and the fp32-partials lesson** carry over unchanged.
- **For MV-5243**, a prefill chunk fills the chip without split-K. The split machinery matters only for short tails.

## Excerpt
MIT, `sparse_mla_decode.cu:116-135` (row-aligned split selection):

```cpp
  const int R = run;
  const int S = R > 0 ? max(1, min(kMaxSplits, kTargetGroups / R)) : 1;
  if (unit == 0 && threadIdx.x == 0) row_off[T] = S;
  if (unit >= R * S) break;
  const int rr = unit / S, split = unit % S;
  int lo = 0, hi = T - 1;  // the row of rank rr: smallest t with incl[t] > rr
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (incl[mid] > rr) hi = mid; else lo = mid + 1;
  }
  const int t = lo;
  __syncthreads();
  const int start = indptr[t];
  const int n = indptr[t + 1] - start;
  const int tiles = (n + kTile - 1) / kTile;
  const int per = (tiles + S - 1) / S;
  const int tb = split * per;
  const int te = min(tb + per, tiles);
  if (tb >= te) continue;  // more splits than tiles: the merge skips it
```
