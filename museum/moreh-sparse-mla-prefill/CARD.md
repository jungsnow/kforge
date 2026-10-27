+++
title = "Moreh GLM-5.3-Flash sparse MLA prefill (HIP, gfx942), MV-5243 checkpoint 03"
slug = "moreh-sparse-mla-prefill"
repo = "kforge (local, not pushed); checkpoint 00 was moreh-dev/vllm-moreh branch dungthai/mv5243-sparse-mla-hip-prefill"
commit = "c867bc7"
paths = ["ops/mv5243/checkpoints/03-three-small-changes-on-0036-each/kernel.cu", "ops/mv5243/checkpoints/02-keep-0017-sorted-gathers-one-ds/kernel.cu", "ops/mv5243/checkpoints/00-e04f7d91/kernel.cu"]
license = "MIT"
arch = ["gfx942"]
lang = "hip"
ops = ["sparse-mla", "prefill", "attention"]
bottleneck = ["memory", "power", "lds-bandwidth"]
techniques = ["kv-reuse-across-heads", "head-packing", "xcd-remap", "register-ring-prefetch", "lds-double-buffer", "lds-swizzle", "sched-barrier", "lazy-rescale", "bf16-exact-softmax", "mfma-16x16x16", "mfma-vgpr-form", "gather", "k-equals-v", "xcd-load-balance", "sorted-gather", "pv-dim-split", "lane-chunk-permutation", "longest-first"]
numbers = "checkpoint 03: 10.80 ms (P100k_s20, 83.6 % of measured HBM on useful bytes), 9.21 ms (P8K_s20), geomean 10.14 ms over the ten MV-5181 trace steps on mi300-9 GPU 6, 4.75-5.09x production Triton on every case; checkpoint 02 was 10.67 ms, checkpoint 01 12.24 ms, checkpoint 00 13.6 / 15.1 ms (2026-10-26/27)"
curated = "2026-10-26, kforge (from the MV-5243 / MV-5244 sessions)"
+++

# Moreh GLM-5.3-Flash sparse MLA prefill (HIP, gfx942)

## What it is
The MV-5243 prefill kernel for GLM-5.3-Flash DSA attention. Each of the 16384 query rows of a chunk attends to its
own top-2048 keys, gathered from a bf16 latent pool. The latent is 512 wide, K = V, and there are 64 heads. It is
kforge's starting checkpoint for MV-5243 (`ops/mv5243/checkpoints/00-e04f7d91`). Up to checkpoint 02 it reused the
MV-5244 decode kernel's tile loop with a prefill schedule (one workgroup per row, no split-K); checkpoint 03 splits PV
by dims so V^T never crosses LDS (the first technique below).

## Techniques
### PV split by dims: V^T never crosses LDS (checkpoint 03)
- **Situation:** With each wave owning 16 heads x all 512 dims of O, every wave needs every key's V^T: per 16-key
  tile and CU the kernel wrote 32 KB to LDS (K plus a v_perm-built V^T copy) and read 128 KB, half of it V^T. The
  card runs this kernel at its 750 W cap, so LDS bytes are energy and energy is time.
- **Action:** QK and the softmax stay 16 heads per wave on a K tile in LDS. PV is split by output dims: each wave
  owns O^T for all 64 heads x 128 dims, gathers only its 256-B slice of every key (lane (g, c), load k: key 4g + k),
  and builds the PV A operands with the same v_perm it used to store V^T, straight from its own registers. The PV B
  operand of head block hb is wave hb's P^T exactly as it leaves the softmax, so P^T (8 B per lane) and the head's
  rescale factor cross LDS as one 16-B record per lane, double-buffered by tile parity. The tile's single barrier
  moves to between the softmax and PV; it still orders the next tile's K store before its reads.
- **Where:** checkpoint 03 `kernel.cu`, `build_vt`, `compute_tile` (exchange, PV) and the epilogue.
- **Evidence:** run mv5243-a attempt 0034, +2.5 % geomean over all ten cases (0.93x before the store fix below,
  parity after it, +2.2 % with the own-block MFMAs, +1.8 % more once the softmax trims landed on top). LDS reads per
  unrolled body 130 -> ~90, writes 42 -> 27, LDS 64 -> 45 KB, 0 AGPR copies; GFX clock +4.5 % at the same 750 W.
- **Pitfalls:** Ablations on checkpoint 03 put the exchange's LDS ops at 2 % (P100k) / 5 % (P8K) of the time, mostly
  their exposed latency. Software-pipelining the other blocks' PV under the next softmax needs a second operand set
  and lost to AGPR copies (0.99x, 153 copies). The decode sibling ported it as its v8 (+3.8 % at the 8K trace).

### A lane chunk permutation keeps the output stores coalesced
- **Situation:** In the dim split, an MFMA output row is a dim of the wave's slice. With the natural chunk order,
  each epilogue store instruction wrote 64 scattered 16-B pieces (the 4 lanes of a head 64 B apart).
- **Action:** Lane c gathers 16-B chunk x(c) = 4 (c & 3) + ((c >> 2) ^ (c & 2)) of the slice instead of chunk c. Row
  i of PV MFMA d is then dim 128 w + 8 x(i) + d, the 4 lanes of a head write 64 contiguous bytes, and each 8 lanes of
  a K store still cover all 32 LDS banks.
- **Where:** checkpoint 03 `kernel.cu`, `chunk` (gather offset), `k_store_off`, the epilogue store offsets.
- **Evidence:** without it, +50 M L2 requests per call (TCC_REQ 298 -> 348 M) and +41 M fabric reads for partial
  lines at P100k: 0.93x. With it, TCC_REQ back to 298 M and parity.
- **Pitfalls:** Count L2 requests (rocprofv3 TCC_REQ) whenever a gather, store or output layout changes.

### The own head block's PV MFMAs around the exchange barrier
- **Situation:** The exchange puts an LDS write, a barrier and three LDS reads between the softmax and PV.
- **Action:** Number each wave's accumulator blocks from its own head block (block 0), whose P^T it holds in
  registers: 4 of its 8 PV MFMAs run before the barrier (covering the write and the wait), 4 after it (covering the
  reads); then the other blocks' 24 MFMAs.
- **Where:** checkpoint 03 `kernel.cu`, `compute_tile` around `__syncthreads()`; the epilogue maps block k to head
  block (w + k) & 3.
- **Evidence:** +2.2 % over the plain exchange (dev, GPU 5); splits 2/6, 6/2 and 8/0 measured 0.97-0.998x.
- **Pitfalls:** `sched_barrier(0)` alone does not pin MFMA intrinsics around a barrier; check the ISA order.

### Longest rows first on each XCD
- **Situation:** In a P8K chunk the requests' first 2048 positions are short rows. In the forward order the long
  rows ran last, staggered, and the kernel ended on a ragged row of idle CUs; rows also refilled out of phase.
- **Action:** Each XCD takes its slots last first: `xcd_slot = ((T - xcd + 7) >> 3) - 1 - (blockIdx.x >> 3)`.
- **Where:** checkpoint 03 `kernel.cu`, the row-to-workgroup map (`xcd_slot`).
- **Evidence:** +2.0-2.2 % at P8K_s20 (3 runs), 0 at P100k_s20 (full rows only); P8K L2 misses -48 % (hit rate
  74.9 % -> 87.0 %): the 8K rows now run in lockstep.
- **Pitfalls:** It assumes the hardware dispatches workgroups in blockIdx order, round robin over the XCDs.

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

### Two LDS copies per tile: XOR-swizzled K and a v_perm-built V^T (checkpoints 00-02; 03 drops the V^T copy)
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

## Since checkpoint 02 (checkpoint 03, run mv5243-a, 2026-10-27)
- One S MFMA accumulation chain (+0.8 %); keys masked only in a row's last tile with the softmax scale in the exp fma
  (+0.7 %; +1.8 % once the PV dim split put the softmax on the exposed path to the exchange).
- The PV dim split, the chunk permutation, the own-block MFMAs and longest-first rows above (+2.5 %, +1.1 %).
- Geomean 10.67 -> 10.14 ms; P100k_s20 83.6 % of measured HBM. Open: P100k_s23 runs at a 16 % L2 hit rate against an
  estimated ~32 % ceiling (38 rows per XCD over a ~93K-row pool); 32 buckets cut its misses only 4 % and lost time.

## Transfer to CDNA3 / CDNA4
- **gfx942:** This is the baseline. The limits are 64 KB of LDS (two copies × two buffers), one workgroup per CU,
  and the 750 W cap.
- **gfx950:**
  - 160 KB of LDS allows a deeper ring or more keys per tile.
  - 16x16x32 bf16 MFMA halves the MFMA count.
  - `ds_read_b64_tr_b16` could read V^T straight from the K copy (museum/hipkittens-attn-fwd).
- **Ops:** kforge `mv5243` (prefill) and the MV-5244 decode sibling (museum/moreh-sparse-mla-decode).

## Excerpt
MIT, checkpoint 03 `kernel.cu`, `compute_tile` (the P^T exchange of the PV dim split):

```cpp
    u32x4* x_lds = reinterpret_cast<u32x4*>(lds + kPOff + (tile & 1) * (kWaves * 64 * 16));
    x_lds[64 * wave + lane] = u32x4{prob_bf16.x, prob_bf16.y, __float_as_uint(alpha), 0u};
    // The own head block needs nothing from the other waves: half of its PV MFMAs cover the LDS write and the
    // barrier, the other half the reads of the other blocks' P^T and rescale factors.
    for (int d = 0; d < 4; ++d) o[d] = mfma16(vt[d], prob_bf16, o[d]);
    __syncthreads();
    for (int k = 1; k < 4; ++k) {
      const int head_block = (wave + k) & 3;
      const u32x4 x = x_lds[64 * head_block + lane];
      p_other[k] = u32x2{x.x, x.y};
      alpha_other[k] = __uint_as_float(x.z);
    }
    for (int d = 4; d < 8; ++d) o[d] = mfma16(vt[d], prob_bf16, o[d]);
    // ... rescale the other blocks if any alpha != 1, then for each operand d its 3 MFMAs (o[8 k + d])
```
