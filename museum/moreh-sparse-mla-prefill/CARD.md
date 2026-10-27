+++
title = "Moreh GLM-5.3-Flash sparse MLA prefill (HIP, gfx942), MV-5243 checkpoint 02"
slug = "moreh-sparse-mla-prefill"
repo = "kforge (local, not pushed); checkpoint 00 was moreh-dev/vllm-moreh branch dungthai/mv5243-sparse-mla-hip-prefill"
commit = "c867bc7"
paths = ["ops/mv5243/checkpoints/02-keep-0017-sorted-gathers-one-ds/kernel.cu", "ops/mv5243/checkpoints/00-e04f7d91/kernel.cu"]
license = "MIT"
arch = ["gfx942"]
lang = "hip"
ops = ["sparse-mla", "prefill", "attention"]
bottleneck = ["memory", "power", "lds-bandwidth"]
techniques = ["kv-reuse-across-heads", "head-packing", "xcd-remap", "register-ring-prefetch", "lds-double-buffer", "lds-swizzle", "transpose-in-lds", "sched-barrier", "lazy-rescale", "bf16-exact-softmax", "mfma-16x16x16", "mfma-vgpr-form", "gather", "k-equals-v", "xcd-load-balance", "sorted-gather"]
numbers = "checkpoint 02: 9.73 ms (P8K_s20) / 11.29 ms (P100k_s20) per 16384-token chunk on mi300-9 GPU 6 (11.62 ms at 100K on GPU 5), 4.4-4.9x production Triton, 79.9 % of measured HBM on useful bytes at P100k_s20; checkpoint 00 was 13.6 / 15.1 ms (2026-10-26)"
curated = "2026-10-26, kforge (from the MV-5243 / MV-5244 sessions)"
+++

# Moreh GLM-5.3-Flash sparse MLA prefill (HIP, gfx942)

## What it is
The MV-5243 prefill kernel for GLM-5.3-Flash DSA attention. Each of the 16384 query rows of a chunk attends to its
own top-2048 keys, gathered from a bf16 latent pool. The latent is 512 wide, K = V, and there are 64 heads. It is
kforge's starting checkpoint for MV-5243 (`ops/mv5243/checkpoints/00-e04f7d91`). It reuses the MV-5244 decode
kernel's tile loop with a prefill schedule: one workgroup per row, no split-K.

## Techniques
### All 64 heads in one workgroup, each KV row gathered once
- **Situation:** Many heads share one gathered latent row (MQA-like). Production's Triton kernel launches 4
  head-block programs per row, and each one re-gathers the same 2048 rows.
- **Action:** 4 waves × 16 heads per workgroup. Wave w gathers keys 4w..4w+3 of every 16-key tile. Each lane loads
  16 B, so the 64 lanes of a wave cover one 1 KB row.
- **Where:** `sparse_mla_prefill.cu:23-27`, `:76-78`, `:115-126`.
- **Evidence:** About 3.3x production at both ISLs. The production row reads 2.2x the model bytes (MV-5244
  counters).
- **Pitfalls:** The O accumulator is 128 fp32 per lane (32 float4), which makes register pressure the design limit.

### XCD-grouped rows for L2 reuse
- **Situation:** Rows of one request share most of their 2048 keys. On MI300X, workgroup b runs on XCD b % 8, and
  each XCD has its own 4 MB L2.
- **Action:** Map blockIdx to rows so that each XCD gets a contiguous range of rows.
- **Where:** `sparse_mla_prefill.cu:80-83`.
- **Evidence:** Claimed in the session; there is no separate A/B number for this change alone.
- **Pitfalls:** Assumes the round-robin XCD dispatch. A persistent schedule must keep the property.

### Slot table in registers, fetched with readlane
- **Situation:** Scalar loads of slot ids serialize on lgkmcnt(0), as seen in MV-5244.
- **Action:** Lane l holds the row ids of tiles l and 64 + l for its wave's 4 keys. A tile's ids come from
  `readlane`, with no memory access.
- **Where:** `sparse_mla_prefill.cu:102-113`, `:118-126`.
- **Evidence:** MV-5244 measured the s_load serialization as a trap before this design.
- **Pitfalls:** The table covers 128 tiles (2048 keys). A longer row reads wrapped slots, which is why that case is
  poisoned with NaN (`:240-242`).

### Unconditional loads keep the memory pipeline full
- **Situation:** A conditional prefetch makes the compiler emit `s_waitcnt vmcnt(0)`, which drains the ring.
- **Action:** Every load is issued. Tiles past the end re-read the first tile, which is an L2 hit.
- **Where:** `sparse_mla_prefill.cu:115-117`, `:119-120`, `:233`.
- **Evidence:** MV-5244 hit the conditional-prefetch trap: vmcnt(0) killed the ring.
- **Pitfalls:** The extra reads are L2 traffic. Count them when tiles are few.

### Rows go to the 8 XCDs in round-robin blocks
- **Situation:** A prefill chunk is causal and ragged: a request that starts at position 0 has 2048 rows with 1 to
  2047 keys. Mapping contiguous row ranges to XCDs (workgroup b runs on XCD b % 8) gave two of eight XCDs only ~62 %
  of the busiest XCD's key work at P8K, and idle XCDs do not hand their power budget to the busy ones fast enough.
- **Action:** Deal rows to the XCDs in round-robin blocks of 32 consecutive rows (rows past the last full round keep
  the contiguous layout), so every XCD gets its share of short rows while the rows an XCD runs together stay
  neighbours.
- **Where:** `ops/mv5243/checkpoints/02-keep-0017-sorted-gathers-one-ds/kernel.cu` (`kXcdBlock`, row mapping).
- **Evidence:** kforge mv5243-a attempt 0007: +8.7 % geomean; P8K_s20 1.175x, P100k_s20 1.019x (dev bench); blocks
  of 16 were equal, 64 gave 1.137x at 8K.
- **Pitfalls:** The mapping must stay a bijection for every T (a dev script checked T = 1..16385 shapes); a
  persistent schedule must keep the per-XCD balance.

### Each wave visits its key groups in row-id order (sorted gathers)
- **Situation:** Keys arrive in topk order, so the 38 rows an XCD runs together gather random rows of a pool much
  larger than its 4 MB L2 (P100k_s20: 17 % L2 hits).
- **Action:** When a wave's groups (the 4 key positions it gathers per tile) span more than 12288 KV rows, rank them
  by first row id into 32 buckets of [lo, hi] with a ballot loop (no atomics, so the order and the fp32 sum order
  are the same on every call) and exchange through a wave-private LDS region; tile i then holds every wave's i-th
  quantile. A partial last group keeps its tile and groups past the row end stay last, so the position mask holds.
- **Where:** checkpoint 02 `kernel.cu`, slot-table block (`kSortSpan`, the bucket loop).
- **Evidence:** P100k_s20 L2 hits 17 % -> 50 % (rocprofv3 TCC counters), attempt 0014 +2.2 % geomean, and with the
  b128 V^T reads (0019) P100k_s20 1.083x in dev; P8K unchanged (76 % hits either way). 64 buckets 0.993x, 16 +0.4 %.
- **Pitfalls:** It only helps while an XCD's rows run in lockstep (every row has 2048 keys). Short rows finish
  early, refill out of phase, and the shared window disappears; a cross-wave radix sort with barriers cost ~2 % at
  8K, which the per-wave version avoids.

### Two LDS copies per tile: XOR-swizzled K and a v_perm-built V^T
- **Situation:** K = V, but QK reads rows while PV reads columns.
- **Action:** Store K row-major with 16-B chunks XOR-swizzled by row. Store V^T as 4-key quads built with v_perm,
  using a pair permutation that keeps both the stores and the 8-B reads conflict-free. Every LDS access is a hoisted
  base plus an immediate.
- **Where:** `sparse_mla_prefill.cu:65-67`, `:128-157`.
- **Evidence:** No bank-conflict counters yet.
- **Pitfalls:** Two copies cost 32 KB per tile, so double buffering takes all 64 KB of LDS and fits one workgroup
  per CU. The kv-once beam targets this.

### S phase pipelining with sched_barrier fences
- **Situation:** The LDS and MFMA pipes must overlap.
- **Action:** K fragments run kAhead = 4 reads ahead of their MFMAs. The 32 V^T fragments are spread over the S
  phase (3 LDS reads per 2 MFMAs), fenced by `sched_barrier(0)`.
- **Where:** `sparse_mla_prefill.cu:164-185`.
- **Evidence:** Not measured in isolation.
- **Pitfalls:** Fences stop the compiler from reordering anything. `sched_group_barrier` pairs are the finer tool
  (museum/hipkittens-attn-fwd, museum/aiter-opus-sparse-prefill).

### S^T layout feeds the PV MFMA directly
- **Situation:** Moving P between registers or through LDS costs instructions.
- **Action:** Compute S^T = K Q^T, so the 16x16x16 accumulator is already the B operand of O^T = V^T P^T. P never
  leaves registers.
- **Where:** `sparse_mla_prefill.cu:175-186`, `:211-215`.
- **Evidence:** It is part of the design. There is no A/B number.
- **Pitfalls:** It ties the head mapping to the MFMA lane layout (head = 16w + c).

### Lazy rescale, and an l made of the bf16 p
- **Situation:** Rescaling 128 accumulators on every tile is expensive. Also, a lazy max leaves p anywhere in
  (0, 256], where it gets rounded to bf16.
- **Action:**
  - Keep a stale max until some key exceeds it by more than 2^8, decided by a wave ballot. Only those tiles do the
    cross-lane max.
  - Sum into l the same bf16-rounded p that the PV MFMA uses, so O/l is an exact convex combination.
- **Where:** `sparse_mla_prefill.cu:192-210`.
- **Evidence:** MV-5244 v10: the dominant-late-key test went from 35 % to 0 % mismatches. The mean head cos diff is
  1.8-2.0e-6, against production's 1.79e-6.
- **Pitfalls:** If l is summed in fp32 while PV uses bf16 p, the worst-head error doubles (MV-5244 v9). The aiter
  OPUS kernel has exactly this mismatch.

### The next tile's LDS store issued under the PV MFMAs
- **Situation:** LDS writes would serialize with compute.
- **Action:** A `before_pv` callback stores the next ring slot into the other LDS buffer before the 32 PV MFMAs.
- **Where:** `sparse_mla_prefill.cu:211-215`, `:224-236`.
- **Evidence:** Not measured in isolation.
- **Pitfalls:** It needs the double buffer, and the barrier placement at `:234` is load-bearing.

### MFMA in VGPR form
- **Situation:** With AGPR accumulators, the lazy-rescale branch copies all 128 O values from AGPR to VGPR on every
  tile.
- **Action:** Build with `-mllvm -amdgpu-mfma-vgpr-form=1`. It is in `flags.txt` here, and in the aiter JIT flags
  of the vllm-moreh commit.
- **Where:** `ops/mv5243/checkpoints/00-e04f7d91/flags.txt:1`.
- **Evidence:** 15.2 / 16.8 ms without it, 13.6 / 15.1 ms with it. In MV-5244, outputs stay bit-identical,
  registers go from 256+240 to 256+109, and time drops 5-7 %.
- **Pitfalls:** aiter loads an existing module `.so` without checking its flags. Delete the stale build after a
  flag change.

## Since checkpoint 00 (d7's ff3aa1de, kforge checkpoint 01)
Two changes, each measured alone on mi300-9, 2026-10-26, bit-identical output:
- **V^T reads move into the PV phase (−8 %).** The S phase had issued 48 LDS reads against 32 MFMAs and the PV
  phase none. Now kVA = 8 V^T fragments are read ahead of their PV MFMAs, each fenced next to its MFMA.
- **32-bit row addressing (−7.5 %).** One `readlane` per row id (the slot table shifts at tile 64) and a
  32 × 32 → 64-bit multiply replace two branches and a 7-instruction 64-bit multiply. Scalar instructions per tile
  went from 68 to 16.

Result: 11.76 / 13.06 ms (8K / 100K), 69.1 % of measured HBM at 100K. The ISA (one unrolled body of 4 tiles) has
256 MFMA, 176 LDS reads, 229 waitcnt and 290 VGPR + 34 AGPR. d7's diagnosis: issue-bound with one wave per SIMD.

## Since checkpoint 01 (kforge run mv5243-a, checkpoint 02, 2026-10-27)
- The next tile's LDS store goes under the last 4 QK MFMA pairs, where no K reads remain (agent, +2.0 %).
- Rows to XCDs in round-robin blocks of 32 (+8.7 %) and per-wave sorted gathers (+2.2 %), the two techniques above.
- One `ds_read_b128` per stored V^T pair feeds two PV MFMAs (even and odd dims), and the output stores widen to
  16 B; found by three agents independently (+1.3 % with the sort).
- **The card's power context:** the GPU runs this kernel at its 750 W cap (GFX ~1.41-1.55 GHz), so time follows
  energy per call. A software-pipelined loop that cut cycles per tile 11 % in a thread trace ran 2.5 % faster.
  Marginal costs measured by doubling a piece: K-row stores ~3 %, V^T stores ~6 % at 100K.

## Transfer to CDNA3 / CDNA4
- **gfx942:** This is the baseline. The limits are 64 KB of LDS (two copies × two buffers), one workgroup per CU,
  and the 750 W cap.
- **gfx950:**
  - 160 KB of LDS allows a deeper ring or more keys per tile.
  - 16x16x32 bf16 MFMA halves the MFMA count.
  - `ds_read_b64_tr_b16` could read V^T straight from the K copy (museum/hipkittens-attn-fwd).
- **Ops:** kforge `mv5243` (prefill) and the MV-5244 decode sibling (museum/moreh-sparse-mla-decode).

## Excerpt
MIT, `sparse_mla_prefill.cu:192-215` (lazy rescale, bf16-consistent l, store under PV):

```cpp
    if (__builtin_amdgcn_ballot_w64(mx > m_run + 8.f)) {
      mx = fmaxf(mx, __shfl_xor(mx, 16));
      mx = fmaxf(mx, __shfl_xor(mx, 32));
      const float m_new = fmaxf(m_run, mx);
      const float alpha = __builtin_amdgcn_exp2f(m_run - m_new);
      l_run *= alpha;
      m_run = m_new;
#pragma unroll
      for (int i = 0; i < 32; ++i) o[i] *= alpha;
    }
    float pr[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) pr[j] = bf16_round(__builtin_amdgcn_exp2f(v[j] - m_run));
    l_run += (pr[0] + pr[1]) + (pr[2] + pr[3]);
    const u32x2 pb = {pack_bf16x2(pr[0], pr[1]), pack_bf16x2(pr[2], pr[3])};
    before_pv();  // the next tile's LDS store, issued so its writes run under the PV MFMAs
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int dt = 0; dt < 32; ++dt) o[dt] = mfma16(vf[dt], pb, o[dt]);
```
