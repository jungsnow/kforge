+++
title = "FlyDSL GLM-5 indexed decode monokernel"
slug = "flydsl-glm5-monokernel"
repo = "https://github.com/ROCm/FlyDSL"
commit = "4c23ffcc180a424483901d0d55f0e1716cee3963"
paths = [
  "kernels/monokernel/glm/kernel.py",
  "kernels/monokernel/glm/layout.py",
  "kernels/monokernel/glm/reference.py",
  "kernels/monokernel/layout.py",
  "kernels/monokernel/config.py",
  "kernels/monokernel/ops.py",
  "kernels/monokernel/reference.py",
]
license = "Apache-2.0"
arch = ["gfx950"]
lang = "flydsl"
ops = ["sparse-mla", "mla", "decode", "indexer", "topk"]
bottleneck = ["latency", "launch"]
techniques = ["monokernel", "persistent-kernel", "split-softmax", "gather", "kv-reuse-across-heads", "mfma-16x16x32"]
numbers = "none published"
curated = "2026-10-26, Claude curator agent"
+++

# FlyDSL GLM-5 indexed decode monokernel

## What it is
One persistent gfx950 launch runs a whole GLM-5 decoder layer for a TP8 rank (8 heads, batch 1-8): indexer,
exact top-2048, a sparse-MLA split softmax with the merge fused into W_UV, then MoE. It is here for its gather,
split and merge design and its mailbox hand-offs.

The grid is 256 CTAs x 512 threads, one CTA per MI355X CU (`kernels/monokernel/glm/kernel.py:4-21`, `:2460`;
`kernels/monokernel/layout.py:17-20`). Supported batch sizes are 1, 2, 4 and 8
(`kernels/monokernel/config.py:263`). Stage order: qkv_a, q_norm, cache, q_b (+ index_q), uk, index_score,
index_select, split, uv (merge + W_UV), o (+ TP8 reduce), router, ug, down (+ TP8 reduce)
(`kernels/monokernel/glm/layout.py:138-170`). The split stage gathers the 2048 selected latent rows and runs one
softmax per 64-key chunk. Each consumer W_UV task does the merge itself. The kernel is gfx950 only
(`tests/kernels/test_glm5_monokernel.py:29-30`).

`K` below means `kernels/monokernel/glm/kernel.py`.

## Techniques

### Resident stage walk with no grid barrier
- **Situation:** Decode layer at batch 1-8, where launch gaps and grid-wide syncs cost more than the math.
- **Action:** Each stage is a list of tasks. Task `t` runs on CTA `(base + t) % 256`, and every CTA walks the
  stages in order. Dependencies point only backwards and all CTAs are resident, so spin waits always progress.
  Bases are chosen so that split tasks land on CTAs freed by qkv_a, and uk shares the q_b CTAs it waits on.
- **Where:** `K:22-25`, `K:222-240` (placement), `K:838-839` (`start`), `K:1493-1497` (split task loop).
- **Evidence:** not measured in the repo. The test only prints us/layer
  (`tests/kernels/test_glm5_monokernel.py:190-191`).
- **Pitfalls:** All 256 CTAs must be resident at the same time, or a spin wait deadlocks. That needs 1 CTA per CU
  and LDS that fits. Placement is tuned by hand per stage (the indexer uses fixed bases 100 and 101, `K:239-240`),
  so a new stage or a new task count needs a new placement.

### Tagged-pair mailboxes instead of flags and fences
- **Situation:** A producer CTA (or peer GPU) hands 32-bit values to consumers inside one launch.
- **Action:** The producer stores each value next to the launch epoch `tag = step * LAYER_SLOTS + layer + 1`, as
  `(value, tag)` with an 8- or 16-byte `sc1` store (`sc0 sc1` across GPUs). The consumer polls a batch of pairs until every tag matches.
  Batches are capped at `POLL_MAX = 12` to bound live registers. The kernel has only two fences, both around the
  untagged int32 index list (release, then flag, then acquire).
- **Where:** `K:27-31`, `K:303-308`, `K:351-369` (put), `K:383-423` (poll), `K:1419-1425` and `K:1440-1446`
  (index release and acquire), `kernels/monokernel/layout.py:31-33`.
- **Evidence:** claimed by the docstring: "a hand-off costs one memory round trip: no store drain, no separate
  flag, no second load" (`K:30-31`).
- **Pitfalls:** Payload bytes double. `step` must be a device counter bumped every step (`K:303-306`), or stale
  pairs match. `sp_m` and `sp_l` are written last only as a polling hint (`K:1612`). Correctness comes from the
  per-word tags, not from store order.

### Sparse gather: one wave instruction per 1 KB latent row, issued before the dependency wait
- **Situation:** Each split gathers 64 (S <= 4) or 32 (S = 8) rows selected by top-k from a bf16 KV cache
  (latent 512 + rope 64).
- **Action:** Lanes of wave 0 load one index each into LDS. If `kv_len <= topk`, the index is the key position.
  Each wave then copies its 8 rows (4 at S = 8): one 16 B-per-lane `buffer_load` per 1 KB latent row, plus
  32 lanes x 4 B for the 128 B rope row, written to LDS through registers. These loads are issued before the wait for q. Rows that this launch
  appended are patched from the cache task's mailboxes.
- **Where:** `K:1434-1466` (indices), `K:1468-1477` (gather), `K:1499-1501` (before the wait), `K:1479-1491`
  (patch), `kernels/monokernel/glm/layout.py:52-55` (keys per task).
- **Evidence:** not measured.
- **Pitfalls:** The tile is single-buffered and the CTA does no compute while its gather lands. That is acceptable
  for decode but not for a bandwidth kernel. The patch path means the split never reads this launch's own cache
  stores, which are plain `buffer_store`s with no flag (`K:1020`, `K:1027-1028`).

### QK^T with waves split over key groups and the K dimension, summed in LDS
- **Situation:** A skinny MFMA problem: 64 keys x 8 heads x 576 dims per split.
- **Action:** `S^T = K Q^T` on `mfma_f32_16x16x32_bf16` (A = K rows, B = Q, heads on N). The 8 waves form
  4 key row-groups x 2 halves of the 18 K-steps. Each wave stores its 16x16 partial to LDS. The softmax read adds
  the two K-halves. With 32-key tiles, waves 4-7 repeat waves 0-3 and do not store.
- **Where:** `K:1547-1566`, `K:1569-1577`.
- **Evidence:** not measured.
- **Pitfalls:** Only 8 of the 16 MFMA columns carry real heads (`hn` is clamped, `K:1551`), so half the QK and PV
  MFMA work is padding. `heads == 8` is asserted (`K:166`).

### Split-local softmax: one head per wave, one key per lane
- **Situation:** Per split you need the max, the sum and bf16 P for an MFMA.
- **Action:** Wave h reads score (key = lane) for head h from the LDS partials. It scales, masks to `NEG`, then
  does a wave max, `exp2(x * log2e)` and a wave sum. It writes P as bf16 pairs to LDS over the dead Q region. No
  online rescale is needed because one split is one tile.
- **Where:** `K:1568-1585`, `K:296` (P aliases Q), `kernels/monokernel/ops.py:88-90` (exp).
- **Evidence:** golden reference: `kernels/monokernel/reference.py:392-405`.
- **Pitfalls:** P is rounded to bf16 before PV, and the golden does the same
  (`kernels/monokernel/reference.py:394`). The score layout differs from the MFMA A layout, so P makes one LDS
  round trip.

### PV with V read from the K tile: no V^T buffer (K = V latent)
- **Situation:** MLA with K = V. You want O = P V without storing a transposed copy of V.
- **Action:** Each 32-bit LDS word of the row-major K tile holds the bf16 pair (dim 2d, 2d+1). For the B operand
  a lane reads 8 key-strided words. Two bit-merges build two B operands: low halves give the even dims, high
  halves the odd dims. One set of reads feeds two MFMAs (`c0` even dims, `c1` odd dims). Each wave owns
  2 x 32 dims.
- **Where:** `K:1587-1607`. The K-tile row stride is padded to 260 words (`K:186-192`).
- **Evidence:** not measured.
- **Pitfalls:** This path uses 4-byte LDS reads (8 per pair of MFMAs) instead of wide reads from a V^T tile, plus
  one `v_perm`-class op per output dword. The pad is tuned for this layout. Check bank conflicts again for any
  other row stride or MFMA shape.

### Split publish and merge fused into the W_UV GEMV
- **Situation:** Flash-decoding across CTAs, where a separate merge kernel or stage would cost a hand-off.
- **Action:** Each split publishes an unnormalized bf16 `sp_acc` with `sp_m` and `sp_l`. Each W_UV task (4 per
  head) prefetches its weights, then wave 0 pre-polls one pair per split. Wave 0 computes `w_j = exp(m_j - M) /
  sum(l_i exp(m_i - M))` with one lane per split. Threads sum weighted partials in 4 quarters (bounded live
  payload), and the result in LDS is the GEMV input.
- **Where:** `K:1608-1614` (publish), `K:1617-1697` (merge), `K:432-438` (pre_poll), `K:1644` (weight prefetch).
- **Evidence:** test tolerance on `o` is 1e-2 abs/rel (`tests/kernels/test_glm5_monokernel.py:44`).
- **Pitfalls:** Partials are rounded to bf16 (`K:1611`), but the golden keeps them in fp32
  (`kernels/monokernel/reference.py:401-405`). Four tasks repeat each head's merge.

### Phase-overlaid LDS arena with padded MFMA operand rows
- **Situation:** Many stages run in one kernel, each with its own LDS needs, under one static allocation.
- **Action:** One arena: the X region is the maximum over stages (GEMV staging, split tile, radix keys), followed
  by misc, keys, reduction and output regions. Q/K/PE rows are padded by 4 words. S = 8 drops to 32-key splits to
  keep the arena small.
- **Where:** `K:186-220`, `kernels/monokernel/glm/layout.py:52-55`, `K:1338-1341` (radix keys reuse X).
- **Evidence:** curator's arithmetic from `K:186-219`: the 64-key split tile is 85,120 B. The arena is 94,756 B
  (92.5 KiB) at S = 1 and index_max_seq = 4096.
- **Pitfalls:** The arena is larger than gfx942's 64 KB. The static assert only checks 128 KiB (`K:220`).

### Exact radix top-2048 inside one CTA
- **Situation:** Indexer top-k over at most `index_max_seq` scores, inside the same launch as its consumer.
- **Action:** One CTA per sample maps fp32 scores to order-preserving uint32 keys and builds 8-bit histograms with
  LDS atomics, in 4 passes. A wave-scan picks the threshold digit. Then it compacts the `>` and `==` threshold
  items with scans and publishes `indices_ready`.
- **Where:** `K:1302-1426`.
- **Evidence:** compared with stable `torch.argsort` by the golden (`kernels/monokernel/glm/reference.py:153-155`).
- **Pitfalls:** The score buffer is `S * index_max_seq` tagged pairs, and the X region grows with
  `index_max_seq` (`K:209`).

## Transfer to CDNA3 / CDNA4
- **gfx950 only as written.** The kernel needs `mfma_f32_16x16x32_bf16`, `v_permlane16/32_swap`
  (`kernels/monokernel/ops.py:124-136`), `cvt_scalef32_pk_bf16_fp8` (`kernels/monokernel/ops.py:154-163`), the
  scaled f8f6f4 MFMA (`K:581`) and about 93 KiB of LDS. gfx942 has 64 KB of LDS, and its widest bf16 MFMAs are
  16x16x16 and 32x32x8, so do not port the monokernel itself.
- **For MV-5243 (gfx942 sparse-MLA prefill, 64 heads, bf16, K = V):**
  - *V from the K tile* (`K:1587-1607`). This removes the 16 KB V^T copy per 16-key tile. That halves LDS per
    tile, so 64 KB holds 4 K tiles, not 2 (K + V^T) pairs: a deeper ring or two wave groups. On 16x16x16 a lane
    needs 4 keys, so the cost is 4 `ds_read_b32` + 4 `v_perm_b32` per 2 MFMAs instead of 2 `ds_read_b64`.
  - *QK split over dims across waves, reduced in LDS* (`K:1554-1577`). This is the building block for the
    "x 256 dims per wave" redesigns. Two waves each compute half of the 512-dim dot product, and the partial S^T
    tiles are added during the softmax read. The cost is one small LDS exchange per tile, not 2x QK work.
  - *Issue the gather before the dependent wait* (`K:1501`), and give each row whole-row, lane-contiguous 16 B
    loads (`K:1474`).
  - *Does not transfer:* the cross-CTA split softmax and mailbox merge (prefill has 16384 rows per chunk, enough
    parallelism without splitting keys), bf16 partials (MV-5243 keeps fp32 softmax) and 8-head MFMA padding
    (MV-5243 has 64 heads).
- **Sibling:** `kernels/monokernel/k3/mla_kernel.py:4-41` uses the same split, merge and mailbox design for Kimi-K3.

## Excerpt
Apache-2.0, Copyright (c) 2025 FlyDSL Project Contributors. `kernels/monokernel/glm/kernel.py:1587-1614`
(PV with V from the K tile, then the split publish):

```python
            # O = P V on MFMA: heads M, keys K, latent dims N.  Each V word holds
            # a dim pair (even dim low), so one read feeds two MFMAs (even / odd dims):
            # each wave owns 2 groups of 32 dims.  V is read key-strided from the tile.
            for g in range_constexpr(KV_LORA // 32 // WAVES):
                dw = (wave * (KV_LORA // 32 // WAVES) + g) * 16 + lane % 16  # dim pair word
                c0 = fx.full(4, 0.0, fx.Float32)
                c1 = fx.full(4, 0.0, fx.Float32)
                for js in range_constexpr(SPLIT_KEYS // 32):
                    a = fx.ptr_load(
                        pl + (hn * (SPLIT_KEYS // 2) + js * 16 + (lane // 16) * 4), result_type=v4f
                    ).bitcast(fx.BFloat16)
                    ws = [
                        fx.ptr_load(ktile + ((js * 32 + (lane // 16) * 8 + i) * KS + dw)).bitcast(fx.Int32)
                        for i in range(8)
                    ]
                    w_lo = [(ws[2 * i] & 0xFFFF) | (ws[2 * i + 1] << 16) for i in range(4)]
                    w_hi = [fx.Int32(fx.Uint32(ws[2 * i]) >> 16) | (ws[2 * i + 1] & -65536) for i in range(4)]
                    b0 = fx.Vector.from_elements(w_lo, fx.Int32).bitcast(fx.BFloat16)
                    b1 = fx.Vector.from_elements(w_hi, fx.Int32).bitcast(fx.BFloat16)
                    c0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b0, c0]))
                    c1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b1, c1]))
                if lane < 32:  # rows (heads) 4 * (lane // 16) + e < 8
                    for e in range_constexpr(4):
                        hh = (lane // 16) * 4 + e
                        put_bf(mb("sp_acc"), ((s * N_SPLIT + t) * H + hh) * KV_LORA + dw * 2, [c0[e], c1[e]])
            if lane == 0:  # written last: the merge's readiness hint
                put(mb("sp_m"), (s * N_SPLIT + t) * H + h, m)
                put(mb("sp_l"), (s * N_SPLIT + t) * H + h, lsum)
```
