// MV-5244: sparse MLA decode for GLM-5.3-Flash on gfx942 (MI300X).
//
// out[t] = softmax(scale * q[t] K_t^T) K_t with K_t = kv[idx[indptr[t]:indptr[t + 1]]]: NoPE latent 512 (K = V),
// 64 heads, ragged top-k rows (<= 2048 per query). Rows without keys are written as zeros.
//
// One workgroup per (row, split) over the rows with keys (padding rows cost nothing): 4 waves x 16 heads, so each KV
// row is read from HBM once for all 64 heads. Split rows leave fp16 partials that the merge kernel combines.
// Two main kernels, chosen by the graph size T (kforge checkpoint 02, measured on mi300-8 GPU 7, 10-28):
// - T < 96: smla_decode_kernel, the v10.5 tile loop plus MV-5243 prefill run checkpoints 01, 05, 06
//   (x1.01-1.035 over v10.5 at every size);
// - T >= 96: smla_decode_pv_split_kernel, PV split by dims (prefill run ckpt 07 + 08's P/alpha record): 8K trace
//   x1.038 over v10.5, B256 x1.05-1.10; below T = 96 its per-unit costs (short units, S >= 3) lose 1-11 %.
// Partials are the normalized O in fp16 (|O| <= max |v|, so no overflow; half the bytes of fp32, 8x finer than bf16)
// and its fp32 log2-sum-exp.
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kHeads = 64;
constexpr int kDim = 512;
constexpr int kTile = 16;              // keys per tile
constexpr int kWaves = 4;              // 16 heads per wave
constexpr int kThreads = 64 * kWaves;
constexpr int kRowBytes = kDim * 2;    // one bf16 KV row
constexpr int kMaxSplits = 32;         // >= 4 tiles (64 keys) per split for 2048-key rows
constexpr int kTargetGroups = 260;     // busy workgroups (CUs) to aim for, see find_unit
constexpr int kSlotTiles = 128;        // tiles (2048 keys) one unit's row-id table covers
constexpr int kDepth = 2;              // tiles in flight in the register ring (the LDS holds two more)
constexpr int kKAhead = 4;             // K fragments read this many S MFMA pairs ahead

typedef short short4_t __attribute__((ext_vector_type(4)));
typedef float float4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef int i32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float4_t mfma16(u32x2 a, u32x2 b, float4_t c) {
  return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
      __builtin_bit_cast(short4_t, a), __builtin_bit_cast(short4_t, b), c, 0, 0, 0);
}

// Two fp32 -> packed bf16 (round to nearest even), lo in bits 0..15.
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
  uint32_t a = __float_as_uint(lo), b = __float_as_uint(hi);
  a += 0x7FFFu + ((a >> 16) & 1u);
  b += 0x7FFFu + ((b >> 16) & 1u);
  return (a >> 16) | (b & 0xFFFF0000u);
}

// fp32 -> the nearest bf16 value (round to nearest even), kept as fp32.
__device__ __forceinline__ float bf16_round(float x) {
  const uint32_t a = __float_as_uint(x);
  return __uint_as_float((a + 0x7FFFu + ((a >> 16) & 1u)) & 0xFFFF0000u);
}

// Two fp32 -> packed fp16 (round to nearest even), lo in bits 0..15.
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));
  return __builtin_bit_cast(uint32_t, f16x2_t{static_cast<_Float16>(lo), static_cast<_Float16>(hi)});
}

// Two bf16-valued fp32 -> packed bf16, lo in bits 0..15 (exact).
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
}

// The (row, split) a workgroup works on. The rows with keys get S = clamp(260 / rows, 1, 32) equal tile ranges each,
// so padding rows cost nothing and no workgroup straddles two rows. Under the 750 W cap about 260 busy CUs at a
// higher clock beat all 304 (measured).
struct Unit {
  int t;       // query row
  int start;   // its first entry in idx
  int n;       // its key count
  int tiles;   // the row's tiles
  int tb, te;  // the unit's tiles [tb, te); empty when the row has fewer tiles than splits
};

// row_off[t] tells the merge where row t's partials are, in one load: its first unit (= split 0's record) << 6 | its
// splits that hold tiles (1..kMaxSplits), or -1 for a row without keys.
constexpr int kNsplitBits = 6;

// Returns the number of (row, split) units and, if `unit` is below it, fills u. ranked (T records) and wsum (kWaves
// ints) are LDS scratch, free again on return. Writes row_off for the merge: unit 0 the rows without keys, each row's
// split 0 its own entry.
__device__ __forceinline__ int find_unit(int unit, int T, const int* __restrict__ indptr, int* __restrict__ row_off,
                                          i32x4* ranked, int* wsum, int w, int lane, Unit& u) {
  // A block-wide scan over the rows, kThreads per pass: the r-th row with keys writes {t, start, n} to ranked[r], so
  // a unit reads its row in one LDS load (no search, no second indptr round trip).
  int run = 0;
  for (int c0 = 0; c0 < T; c0 += kThreads) {
    const int i = c0 + threadIdx.x;
    const int start = i < T ? indptr[i] : 0;
    const int n = i < T ? indptr[i + 1] - start : 0;
    const int has = n > 0 ? 1 : 0;
    int x = has;
#pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
      const int y = __shfl_up(x, d);
      if (lane >= d) x += y;
    }
    if (lane == 63) wsum[w] = x;
    __syncthreads();
    int pre = run;
    for (int j = 0; j < w; ++j) pre += wsum[j];
    if (has) ranked[pre + x - 1] = i32x4{i, start, n, 0};
    else if (unit == 0 && i < T) row_off[i] = -1;
    run += wsum[0] + wsum[1] + wsum[2] + wsum[3];
    __syncthreads();
  }
  const int rows = run;
  const int S = rows > 0 ? max(1, min(kMaxSplits, kTargetGroups / rows)) : 1;
  if (unit >= rows * S) return rows * S;
  const int rank = unit / S, split = unit % S;
  const i32x4 row = ranked[rank];
  __syncthreads();
  u.t = __builtin_amdgcn_readfirstlane(row[0]);
  u.start = __builtin_amdgcn_readfirstlane(row[1]);
  u.n = __builtin_amdgcn_readfirstlane(row[2]);
  u.tiles = (u.n + kTile - 1) / kTile;
  const int per = (u.tiles + S - 1) / S;
  u.tb = split * per;
  u.te = min(u.tb + per, u.tiles);
  if (split == 0 && threadIdx.x == 0) row_off[u.t] = unit << kNsplitBits | (u.tiles + per - 1) / per;
  return rows * S;
}

// ---- T < 96: 16 heads per wave for both QK and PV ---------------------------------------------------------------
// Per 16-key tile each wave gathers 4 rows (1 KB each) into registers, then the tile is stored in LDS twice:
// row-major (16-B chunks XOR-swizzled by row) for S^T = K Q^T, and as 4-key quads per dim (V^T) for O^T = V^T P^T.
// S^T comes out of the MFMA in exactly the B-operand layout of the PV MFMA, so P never leaves registers.
constexpr int kQuadBytes = kDim * 8;           // V^T: 4 keys x 512 dims
constexpr int kVtOff = kTile * kRowBytes;      // V^T after K in each LDS buffer
constexpr int kBufBytes = 2 * kVtOff;          // one tile: K 16 KB + V^T 16 KB
constexpr int kLdsBytes = 2 * kBufBytes;       // double-buffered
// The 32 V^T fragments are read in the PV phase this many MFMAs ahead (the first ones under the softmax), which
// frees the S phase for the K reads (MV-5243 measured -8 % on prefill).
constexpr int kVAhead = 8;

// V^T holds 16-B pairs (two dims x 4 keys); this permutation keeps both the transposed stores (lanes 64 B apart)
// and the 8-B PV reads (16 consecutive dims) free of LDS bank conflicts.
__device__ __forceinline__ int vt_pair(int p) { return p ^ ((p >> 3) & 3); }

__global__ __launch_bounds__(kThreads, 1) void smla_decode_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kv, uint32_t row_bytes,
    const int* __restrict__ idx, const int* __restrict__ indptr, uint16_t* __restrict__ out,
    uint16_t* __restrict__ part_o, float* __restrict__ part_lse, int* __restrict__ row_off, int T, float scale_log2) {
  __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];

  const int first_unit = blockIdx.x, grid = gridDim.x;
  const int w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  // MFMA lane layout: lane = 16 g + c; c is the head within the wave, g the group of 4 keys (or of 4 dims).
  const int lane = threadIdx.x & 63, g = lane >> 4, c = lane & 15;
  const int head = w * 16 + c;

  // Grid-stride over the units: with the usual grid each workgroup runs one; a smaller grid loops. units is the unit
  // count from the last scan, so a workgroup's last unit exits without another one.
  for (int unit = first_unit, units = unit + 1; unit < units; unit += grid) {
    Unit u;
    // The row table lives in LDS until the first tile store.
    units = find_unit(unit, T, indptr, row_off, reinterpret_cast<i32x4*>(lds),
                      reinterpret_cast<int*>(lds + kLdsBytes) - kWaves, w, lane, u);
    if (unit >= units || u.tb >= u.te) continue;  // past the last unit, or more splits than tiles (the merge skips it)
    const int t = u.t, start = u.start, n = u.n, tb = u.tb, te = u.te;
    const bool full = tb == 0 && te == u.tiles;  // the unit is the whole row: it writes out, not a partial

    // Q of this lane's head, dims [32p + 8g, 32p + 8g + 8) for p = 0..15: the same dim order the K reads use.
    u32x4 q_frag[16];
    {
      const uint16_t* q_row = q + (static_cast<int64_t>(t) * kHeads + head) * kDim + 8 * g;
#pragma unroll
      for (int p = 0; p < 16; ++p) q_frag[p] = *reinterpret_cast<const u32x4*>(q_row + 32 * p);
    }

    // Slot table in registers: lane l holds the KV rows of keys 4w..4w+3 of tiles tb + l and tb + 64 + l (keys past
    // the row end repeat its last row and are masked; tiles past the range repeat tile tb). readlane fetches them.
    const int k_begin = tb * kTile;
    const int k_end = min(te * kTile, n);
    i32x4 slot_tab[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int rel_tile = 64 * h + lane;
      const int kb = k_begin + (rel_tile < te - tb ? rel_tile : 0) * kTile + 4 * w;
#pragma unroll
      for (int k = 0; k < 4; ++k) slot_tab[h][k] = idx[start + min(kb + k, n - 1)];
    }

    // Wave w gathers keys 4w..4w+3 of a tile; lane covers dims [8 lane, 8 lane + 8) of each row. Every load is
    // issued (tiles past the range re-read a tabled row, an L2 hit) so the loads in flight are the same on every
    // path. slot_tab[1] moves into slot_tab[0] before tile tb + 64 loads, so a row id is one readlane at lane rel & 63
    // (no per-tile branch), and the row address is a 32 x 32 -> 64-bit unsigned multiply: ~50 SALU per tile fewer.
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);
    u32x4 ring[kDepth][4];
    auto load_tile = [&](int tile, u32x4(&dst)[4]) {
      const int rel = tile < te ? tile - tb : 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t slot = __builtin_amdgcn_readlane(slot_tab[0][k], rel & 63);
        dst[k] = *reinterpret_cast<const u32x4*>(kv_bytes + static_cast<uint64_t>(slot) * row_bytes + 16 * lane);
      }
    };

    // Per-lane LDS offsets are tile-invariant; what varies per read is a compile-time constant, so every LDS access
    // is base VGPR + instruction offset (no per-tile address VALU).
    //   K store: row 4w + k, 16-B chunk lane ^ (row & 7).   V^T store: pair 4 lane + m of quad w.
    //   K read (row c, chunk (4p + g) ^ (c & 7) = 4 (p ^ b) + (g ^ (c & 3)), b = bit 2 of c): k_read_base[p & 1] + 64 p.
    //   V^T read (pair 8 dt + ((c >> 1) ^ (dt & 3)) of quad g, half c & 1): vt_read_base[dt & 3] + 128 dt.
    uint32_t k_store_off[4], vt_store_off[4], vt_read_base[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = 4 * w + k;
      k_store_off[k] = row * kRowBytes + ((lane ^ (row & 7)) << 4);
      vt_store_off[k] = kVtOff + w * kQuadBytes + (vt_pair(4 * lane + k) << 4);
      vt_read_base[k] = kVtOff + g * kQuadBytes + (((c >> 1) ^ k) << 4) + ((c & 1) << 3);
    }
    const uint32_t k_col = c * kRowBytes + ((g ^ (c & 3)) << 4);
    const uint32_t k_read_base[2] = {k_col + 64 * ((c >> 2) & 1), k_col - 64 * ((c >> 2) & 1)};

    // Store part m of a tile: K row 4w + m, and the V^T pairs of dims 8 lane + 2m (even) and + 1 (odd), 4 keys each.
    auto store_part = [&](const u32x4(&src)[4], int buf, int m) {
      uint8_t* lb = lds + buf * kBufBytes;
      *reinterpret_cast<u32x4*>(lb + k_store_off[m]) = src[m];
      u32x4 e;
      e.x = __builtin_amdgcn_perm(src[1][m], src[0][m], 0x05040100u);
      e.y = __builtin_amdgcn_perm(src[3][m], src[2][m], 0x05040100u);
      e.z = __builtin_amdgcn_perm(src[1][m], src[0][m], 0x07060302u);
      e.w = __builtin_amdgcn_perm(src[3][m], src[2][m], 0x07060302u);
      *reinterpret_cast<u32x4*>(lb + vt_store_off[m]) = e;
    };

    float4_t o[32];  // O^T: lane holds dims 16 dt + 4g + j of head c
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = float4_t{0.f, 0.f, 0.f, 0.f};
    float m_run = -INFINITY, l_run = 0.f;

    // Computes tile `tile` from LDS buffer buf and stores `next` (tile + 1) into the other buffer under the last
    // kKAhead S MFMA pairs, when no K reads are left. The store is unconditional (no branch in the S phase): the
    // other buffer is free since the last barrier, and after the unit's last tile nothing reads it.
    auto compute_tile = [&](int tile, int buf, const u32x4(&next)[4]) {
      const uint8_t* lb = lds + buf * kBufBytes;
      auto read_k = [&](int p) { return *reinterpret_cast<const u32x4*>(lb + k_read_base[p & 1] + 64 * p); };
      auto read_v = [&](int dt) { return *reinterpret_cast<const u32x2*>(lb + vt_read_base[dt & 3] + 128 * dt); };
      u32x4 k_frag[16];
      u32x2 v_frag[32];
#pragma unroll
      for (int p = 0; p < kKAhead; ++p) k_frag[p] = read_k(p);
      float4_t s = {0.f, 0.f, 0.f, 0.f};  // S^T: lane holds keys 4g + j of head c
#pragma unroll
      for (int p = 0; p < 16; ++p) {
        if (p + kKAhead < 16) k_frag[p + kKAhead] = read_k(p + kKAhead);
        else store_part(next, buf ^ 1, p + kKAhead - 16);
        __builtin_amdgcn_sched_barrier(0);
        // One accumulation chain: an MFMA whose SrcC is the previous result issues back to back.
        s = mfma16(k_frag[p].xy, q_frag[p].xy, s);
        s = mfma16(k_frag[p].zw, q_frag[p].zw, s);
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int d = 0; d < kVAhead; ++d) v_frag[d] = read_v(d);
      // Only a unit's last tile can hold keys past its end; the scale goes into the max and the exp argument's fma.
      if (__builtin_expect(tile == te - 1, 0)) {
        const int key0 = tile * kTile + 4 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j] = key0 + j < k_end ? s[j] : -INFINITY;
      }
      float tile_max = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])) * scale_log2;
      // Lazy rescale: keep a stale max until some key exceeds it by more than 2^8, so p <= 256 and the 128
      // accumulators are rescaled only a few times per row. Each lane checks its own 4 keys, so the cross-lane max
      // (two ds_bpermute round trips) runs only on those tiles.
      if (__builtin_amdgcn_ballot_w64(tile_max > m_run + 8.f)) {
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 32));
        const float m_new = fmaxf(m_run, tile_max);
        const float alpha = __builtin_amdgcn_exp2f(m_run - m_new);
        l_run *= alpha;
        m_run = m_new;
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] *= alpha;
      }
      float prob[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) prob[j] = bf16_round(__builtin_amdgcn_exp2f(__builtin_fmaf(s[j], scale_log2, -m_run)));
      // l sums the bf16 p the PV MFMA uses, so O / l is an exact convex combination of V rows and a dominant key's p
      // rounding cancels (prod gets that from its exact max, p = 1; the lazy max leaves p anywhere in (0, 256]).
      l_run += (prob[0] + prob[1]) + (prob[2] + prob[3]);
      const u32x2 prob_bf16 = {pack_bf16x2(prob[0], prob[1]), pack_bf16x2(prob[2], prob[3])};
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int dt = 0; dt < 32; ++dt) {
        if (dt + kVAhead < 32) v_frag[dt + kVAhead] = read_v(dt + kVAhead);
        __builtin_amdgcn_sched_barrier(0);  // keep each read beside its MFMA whatever the compiler driver
        o[dt] = mfma16(v_frag[dt], prob_bf16, o[dt]);
      }
    };

    // Ring slot (i - tb) % kDepth holds tile i until it is stored; LDS buffer (i - tb) % 2 holds it while computed.
#pragma unroll
    for (int k = 0; k < kDepth; ++k) load_tile(tb + k, ring[k]);
#pragma unroll
    for (int m = 0; m < 4; ++m) store_part(ring[0], 0, m);
    load_tile(tb + kDepth, ring[0]);
    __syncthreads();
    for (int base = tb; base < te; base += 2 * kDepth) {
#pragma unroll
      for (int step = 0; step < 2 * kDepth; ++step) {
        const int tile = base + step;
        const int next_slot = (step + 1) % kDepth;  // ring slot of tile + 1
        if (tile < te) compute_tile(tile, step & 1, ring[next_slot]);
        if (tile + 1 + kDepth - tb == 64) slot_tab[0] = slot_tab[1];
        load_tile(tile + 1 + kDepth, ring[next_slot]);  // refill it with tile + 1 + kDepth (always issued)
        if (tile < te) __syncthreads();
      }
    }

    float l_sum = l_run + __shfl_xor(l_run, 16);
    l_sum += __shfl_xor(l_sum, 32);
    // A unit longer than the slot table read wrapped slots: poison it (NaN, also through the merge) rather than
    // return finite wrong values. Rows of <= 2048 keys (GLM-5.3-Flash index_topk) never get there.
    const float inv = te - tb > kSlotTiles ? __builtin_nanf("") : 1.f / l_sum;
    if (full) {
      uint16_t* out_lane = out + (static_cast<int64_t>(t) * kHeads + head) * kDim + 4 * g;
#pragma unroll
      for (int dt = 0; dt < 32; ++dt)
        *reinterpret_cast<u32x2*>(out_lane + 16 * dt) =
            u32x2{bf16x2(o[dt][0] * inv, o[dt][1] * inv), bf16x2(o[dt][2] * inv, o[dt][3] * inv)};
    } else {
      const int64_t rec = static_cast<int64_t>(unit) * kHeads + head;
      uint16_t* part_lane = part_o + rec * kDim + 4 * g;
#pragma unroll
      for (int dt = 0; dt < 32; ++dt)
        *reinterpret_cast<u32x2*>(part_lane + 16 * dt) =
            u32x2{f16x2(o[dt][0] * inv, o[dt][1] * inv), f16x2(o[dt][2] * inv, o[dt][3] * inv)};
      if (g == 0) part_lse[rec] = m_run + log2f(l_sum);
    }
    __syncthreads();  // the next unit's row table reuses the LDS
  }
}

// ---- T >= 96: PV split by dims (port of MV-5243 prefill run checkpoints 07 + 08's 16-B P/alpha record) ----------
// QK and the softmax run 16 heads per wave on a K tile in LDS, as above. PV is split by dims instead: each wave owns
// 128 dims of all 64 heads, gathers only those dims of every key, and builds its V^T operands from its own loads with
// v_perm, so V^T never touches LDS. P^T and the rescale factor cross LDS once per tile (one 16-B record per lane).
// Also in: the next tile's K store under the last S MFMA pairs, one S chain, the key mask only in the unit's last
// tile, the scale folded into the max and the exp fma (checkpoints 01, 05, 06).
constexpr int kKBytes = kTile * kRowBytes;                        // one K tile
// The loop's row-id reads run up to 2 kDepth - 2 tiles past the last pass, whose start is below kSlotTiles.
constexpr int kListTiles = kSlotTiles + 2 * kDepth;
constexpr int kPvListOff = 2 * kKBytes;                           // kListTiles x 4 group row-id quads
constexpr int kPvPOff = kPvListOff + kListTiles * kWaves * 16;    // P^T + alpha records, double-buffered by tile parity
constexpr int kPvInvOff = kPvPOff + 2 * kWaves * 64 * 16;         // 1 / l per head for the epilogue
constexpr int kPvLdsBytes = kPvInvOff + kHeads * 4;

__global__ __launch_bounds__(kThreads, 1) void smla_decode_pv_split_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kv, uint32_t row_bytes,
    const int* __restrict__ idx, const int* __restrict__ indptr, uint16_t* __restrict__ out,
    uint16_t* __restrict__ part_o, float* __restrict__ part_lse, int* __restrict__ row_off, int T, float scale_log2) {
  __shared__ __attribute__((aligned(16))) uint8_t lds[kPvLdsBytes];

  const int first_unit = blockIdx.x, grid = gridDim.x;
  const int w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  // MFMA lane layout: lane = 16 g + c; g is the group of 4 keys (or of 4 dims in QK's sum). In QK c is the head within
  // the wave; in PV it picks the dim.
  const int lane = threadIdx.x & 63, g = lane >> 4, c = lane & 15;
  const int head = w * 16 + c;

  for (int unit = first_unit, units = unit + 1; unit < units; unit += grid) {  // as in smla_decode_kernel
    Unit u;
    units = find_unit(unit, T, indptr, row_off, reinterpret_cast<i32x4*>(lds),
                      reinterpret_cast<int*>(lds + kPvLdsBytes) - kWaves, w, lane, u);
    if (unit >= units || u.tb >= u.te) continue;
    const int t = u.t, start = u.start, n = u.n;
    const bool full = u.tb == 0 && u.te == u.tiles;
    const int ntiles = u.te - u.tb;
    const int loop_tiles = min(ntiles, kSlotTiles);  // a longer unit is poisoned below; keep its row-id reads in range
    const int k_begin = u.tb * kTile;
    const int k_end = min(u.te * kTile, n);

    u32x4 q_frag[16];  // head c of the wave's block, dims [32p + 8g, 32p + 8g + 8): the K reads' dim order
    {
      const uint16_t* q_row = q + (static_cast<int64_t>(t) * kHeads + head) * kDim + 8 * g;
#pragma unroll
      for (int p = 0; p < 16; ++p) q_frag[p] = *reinterpret_cast<const u32x4*>(q_row + 32 * p);
    }

    // Row-id quads: quad 4 i + w = keys 4w..4w+3 of the unit's tile i (keys past the row end repeat its last row and
    // are masked; tiles past the unit repeat tile 0 and are only loaded). Topk order. Wave w writes quads 4 i + w,
    // lane l those of tiles l, 64 + l and (lanes < 2 kDepth) 128 + l. A tile's 4 quads are 64 contiguous bytes, so
    // its read (lane (g, c) takes quad g) hits 16 distinct banks: no conflict.
    {
      i32x4* quads = reinterpret_cast<i32x4*>(lds + kPvListOff) + w;
#pragma unroll
      for (int part = 0; part < 3; ++part) {
        const int i = 64 * part + lane;
        if (i >= kListTiles) break;
        const int kb = k_begin + (i < ntiles ? i : 0) * kTile + 4 * w;
        i32x4 rows;
#pragma unroll
        for (int k = 0; k < 4; ++k) rows[k] = idx[start + min(kb + k, n - 1)];
        quads[kWaves * i] = rows;
      }
    }

    // Wave w gathers dims [128 w, 128 w + 128) of every key of a tile: lane (g, c), load k: 16-B chunk x of that
    // slice of key k of the tile's group g. x = 4 (c & 3) + ((c >> 2) ^ (c & 2)) permutes the 16 chunks so that the 4
    // lanes of a head store 64 contiguous bytes in the epilogue and each 8 lanes of a K store still cover all 32 LDS
    // banks.
    const int chunk = 4 * (c & 3) + ((c >> 2) ^ (c & 2));
    const i32x4* group_quads = reinterpret_cast<const i32x4*>(lds + kPvListOff) + g;
    const uint8_t* kv_lane = reinterpret_cast<const uint8_t*>(kv) + 256 * w + 16 * chunk;
    u32x4 ring[kDepth][4];
    auto load_tile = [&](const i32x4 rows, u32x4(&dst)[4]) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        dst[k] = *reinterpret_cast<const u32x4*>(kv_lane + static_cast<uint64_t>(static_cast<uint32_t>(rows[k])) *
                                                               row_bytes);
    };

    // K tile in LDS: row r = key r of the tile, its 16-B chunk x at x ^ (r & 7). Lane (g, c) stores chunk 16 w + x(c)
    // of rows 4 g + k. K reads as in smla_decode_kernel.
    uint32_t k_store_off[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = 4 * g + k;
      k_store_off[k] = row * kRowBytes + (((16 * w + chunk) ^ (row & 7)) << 4);
    }
    const uint32_t k_col = c * kRowBytes + ((g ^ (c & 3)) << 4);
    const uint32_t k_read_base[2] = {k_col + 64 * ((c >> 2) & 1), k_col - 64 * ((c >> 2) & 1)};
    auto store_part = [&](const u32x4(&src)[4], int buf, int m) {
      *reinterpret_cast<u32x4*>(lds + buf * kKBytes + k_store_off[m]) = src[m];
    };
    // V^T operand d (0..7) holds dim 128 w + 8 x(c) + d of keys 4g..4g+3, a v_perm of the lane's own loads (part m
    // gives operands 2m and 2m + 1), so row i of PV MFMA d is dim 128 w + 8 x(i) + d.
    auto build_vt = [&](const u32x4(&src)[4], int m, u32x2(&vt)[8]) {
      vt[2 * m] = u32x2{__builtin_amdgcn_perm(src[1][m], src[0][m], 0x05040100u),
                        __builtin_amdgcn_perm(src[3][m], src[2][m], 0x05040100u)};
      vt[2 * m + 1] = u32x2{__builtin_amdgcn_perm(src[1][m], src[0][m], 0x07060302u),
                            __builtin_amdgcn_perm(src[3][m], src[2][m], 0x07060302u)};
    };

    // O^T: o[8 k + d] holds dims 128 w + 8 x(4g + j) + d (j = component) of head 16 ((w + k) & 3) + c: block 0 is
    // the wave's own head block, whose P^T it has in registers.
    float4_t o[32] = {};
    u32x2 vt[8];
    float m_run = -INFINITY, l_run = 0.f;

    // Computes the unit's tile i from LDS buffer buf; stores `next` (tile i + 1) into the other buffer (S phase) and
    // builds its V^T operands (PV phase).
    auto compute_tile = [&](int i, int buf, const u32x4(&next)[4]) {
      const uint8_t* k_tile = lds + buf * kKBytes;
      auto read_k = [&](int p) { return *reinterpret_cast<const u32x4*>(k_tile + k_read_base[p & 1] + 64 * p); };
      u32x4 k_frag[16];
#pragma unroll
      for (int p = 0; p < kKAhead; ++p) k_frag[p] = read_k(p);
      float4_t s = {};  // S^T: lane holds keys 4g + j of head c; one MFMA chain
#pragma unroll
      for (int p = 0; p < 16; ++p) {
        if (p + kKAhead < 16) k_frag[p + kKAhead] = read_k(p + kKAhead);
        else store_part(next, buf ^ 1, p + kKAhead - 16);  // no K reads left: the next tile's K store
        __builtin_amdgcn_sched_barrier(0);
        s = mfma16(k_frag[p].xy, q_frag[p].xy, s);
        s = mfma16(k_frag[p].zw, q_frag[p].zw, s);
        __builtin_amdgcn_sched_barrier(0);
      }
      // Only a unit's last tile can hold keys past its end. The scale goes into the max and the exp argument's fma.
      if (__builtin_expect(i == ntiles - 1, 0)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j] = k_begin + i * kTile + 4 * g + j < k_end ? s[j] : -INFINITY;
      }
      float tile_max = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])) * scale_log2;
      float alpha = 1.f;
      if (__builtin_amdgcn_ballot_w64(tile_max > m_run + 8.f)) {  // lazy rescale, as in smla_decode_kernel
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 32));
        const float m_new = fmaxf(m_run, tile_max);
        alpha = __builtin_amdgcn_exp2f(m_run - m_new);
        l_run *= alpha;
        m_run = m_new;
#pragma unroll
        for (int d = 0; d < 8; ++d) o[d] *= alpha;
      }
      float prob[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) prob[j] = bf16_round(__builtin_amdgcn_exp2f(__builtin_fmaf(s[j], scale_log2, -m_run)));
      l_run += (prob[0] + prob[1]) + (prob[2] + prob[3]);
      const u32x2 prob_bf16 = {pack_bf16x2(prob[0], prob[1]), pack_bf16x2(prob[2], prob[3])};

      // Every wave's PV needs this head block's P^T and rescale factor: through LDS, double-buffered by tile parity.
      // The tile's one barrier is here: it also orders the K store of tile + 1 (S phase) before its reads, and this
      // tile's K reads before tile + 2's store.
      u32x4* x_lds = reinterpret_cast<u32x4*>(lds + kPvPOff + (i & 1) * (kWaves * 64 * 16));
      x_lds[64 * w + lane] = u32x4{prob_bf16.x, prob_bf16.y, __float_as_uint(alpha), 0u};
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int d = 0; d < 4; ++d) o[d] = mfma16(vt[d], prob_bf16, o[d]);
      __builtin_amdgcn_sched_barrier(0);
      __syncthreads();
      u32x2 p_other[4];
      float alpha_other[4];
#pragma unroll
      for (int k = 1; k < 4; ++k) {
        const u32x4 x = x_lds[64 * ((w + k) & 3) + lane];
        p_other[k] = u32x2{x.x, x.y};
        alpha_other[k] = __uint_as_float(x.z);
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int d = 4; d < 8; ++d) o[d] = mfma16(vt[d], prob_bf16, o[d]);
      __builtin_amdgcn_sched_barrier(0);
      if (__builtin_amdgcn_ballot_w64(alpha_other[1] != 1.f || alpha_other[2] != 1.f || alpha_other[3] != 1.f)) {
#pragma unroll
        for (int k = 1; k < 4; ++k)
#pragma unroll
          for (int d = 0; d < 8; ++d) o[8 * k + d] *= alpha_other[k];
      }
      __builtin_amdgcn_sched_barrier(0);
      // PV of the other blocks: operand d feeds 3 head blocks, then tile + 1's operands take the place of the used
      // ones.
#pragma unroll
      for (int d = 0; d < 8; ++d) {
#pragma unroll
        for (int k = 1; k < 4; ++k) o[8 * k + d] = mfma16(vt[d], p_other[k], o[8 * k + d]);
        if (d & 1) build_vt(next, d >> 1, vt);
        __builtin_amdgcn_sched_barrier(0);
      }
    };

    // Ring slot i % kDepth holds tile i until tile i - 1 has stored its K (S phase) and built its V^T operands (PV
    // phase); LDS buffer i % 2 holds its K while computed.
    __syncthreads();  // the row-id quads
#pragma unroll
    for (int k = 0; k < kDepth; ++k) load_tile(group_quads[kWaves * k], ring[k]);
#pragma unroll
    for (int m = 0; m < 4; ++m) store_part(ring[0], 0, m), build_vt(ring[0], m, vt);
    load_tile(group_quads[kWaves * kDepth], ring[0]);
    __syncthreads();
    for (int base = 0; base < loop_tiles; base += 2 * kDepth) {
      // One address per pass: each step's row-id read adds an instruction offset (no clamp, no wrap).
      const i32x4* pass_quads = group_quads + kWaves * base;
#pragma unroll
      for (int step = 0; step < 2 * kDepth; ++step) {
        const int i = base + step;
        const int next_slot = (step + 1) % kDepth;  // ring slot of tile i + 1
        const i32x4 rows = pass_quads[kWaves * (step + 1 + kDepth)];
        // The store of tile i + 1 is unconditional (no branch in the S phase): the other buffer is free since the
        // last barrier, and after the unit's last tile nothing reads it.
        if (i < ntiles) compute_tile(i, step & 1, ring[next_slot]);
        load_tile(rows, ring[next_slot]);  // refill it with tile i + 1 + kDepth (always issued)
      }
    }

    // 1 / l of this wave's heads goes to every wave (each holds 128 dims of all heads). A unit longer than the row-id
    // quads ran only its first kSlotTiles tiles: poison it (NaN, also through the merge) rather than return finite wrong values.
    float l_sum = l_run + __shfl_xor(l_run, 16);
    l_sum += __shfl_xor(l_sum, 32);
    float* inv_lds = reinterpret_cast<float*>(lds + kPvInvOff);
    inv_lds[4 * c + w] = ntiles > kSlotTiles ? __builtin_nanf("") : 1.f / l_sum;
    __syncthreads();

    // Lane (g, c), accumulator k, component j: dims 128 w + 8 x(4g + j) .. + 8 of head 16 hb + c (hb = (w + k) & 3),
    // x(4g + j) = 4 j + (g ^ (j & 2)); with the other 3 lanes of the head that is 32 contiguous dims.
    if (full) {
      uint16_t* out_lane = out + (static_cast<int64_t>(t) * kHeads + c) * kDim + 128 * w;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int hb = (w + k) & 3;
        const float inv_l = inv_lds[4 * c + hb];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          u32x4 packed;
#pragma unroll
          for (int e = 0; e < 4; ++e)
            packed[e] = pack_bf16x2(bf16_round(o[8 * k + 2 * e][j] * inv_l), bf16_round(o[8 * k + 2 * e + 1][j] * inv_l));
          *reinterpret_cast<u32x4*>(out_lane + 16 * hb * kDim + 32 * j + 8 * (g ^ (j & 2))) = packed;
        }
      }
    } else {
      uint16_t* part_lane = part_o + (static_cast<int64_t>(unit) * kHeads + c) * kDim + 128 * w;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int hb = (w + k) & 3;
        const float inv_l = inv_lds[4 * c + hb];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          u32x4 packed;
#pragma unroll
          for (int e = 0; e < 4; ++e) packed[e] = f16x2(o[8 * k + 2 * e][j] * inv_l, o[8 * k + 2 * e + 1][j] * inv_l);
          *reinterpret_cast<u32x4*>(part_lane + 16 * hb * kDim + 32 * j + 8 * (g ^ (j & 2))) = packed;
        }
      }
      if (g == 0) part_lse[static_cast<int64_t>(unit) * kHeads + head] = m_run + log2f(l_sum);
    }
    __syncthreads();  // the next unit's row table reuses the LDS
  }
}

// ---- Merge ------------------------------------------------------------------------------------------------------
// A row split S ways gets out = sum_s 2^(lse_s - lse_max) O_s / sum_s 2^(lse_s - lse_max); rows without keys get
// zeros; unsplit rows were written by the main kernel. row_off[t] (see kNsplitBits) is the only load before the
// partials', so a workgroup makes two dependent memory round trips. Grid (T, 64 * 4 / (kMergeItems * Q)): an item is Q quarters (128 dims each) of one head, 32 lanes
// each owning 4 dims per quarter. Q = 1 below kMergeWideT, so even T = 1 spreads its 32 splits over 128 waves. From
// there Q = 4: T x 32 one-quarter workgroups would not all be resident at once (~1800 fit at 6 waves per SIMD), and
// each round is a chain of dependent loads (that merge took 11 us of the 8K trace config's 141 us). With Q = 4 the
// grid fits in one round.
constexpr int kMergeItems = 8;
constexpr int kMergeWideT = 64;

typedef _Float16 f16x4_t __attribute__((ext_vector_type(4)));

// Buffer loads: one VGPR offset for all N loads, the split in the (uniform) SGPR offset; 64-bit addresses cost two
// VGPRs per split in flight (76 -> 64 VGPRs, 6 -> 8 waves per SIMD). The fp16 partials span < 2^25 bytes.
__device__ __forceinline__ __amdgpu_buffer_rsrc_t part_rsrc(const uint16_t* part_o) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(part_o), 0, 0x7FFFFFFF, 0x00020000);
}

// 4 fp16 dims of split s at byte offset voff (+ 256 per quarter) of split 0's record.
__device__ __forceinline__ f16x4_t load_split(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, int s) {
  const int soff = __builtin_amdgcn_readfirstlane(s * kHeads * kDim * 2);
  return __builtin_bit_cast(f16x4_t, __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff, soff, 0));
}

// Lane c0 owns split c0 (nsplit <= kMaxSplits = 32): its weight 2^(lse - lse_max) (0 past nsplit), and wsum, the
// sum over the item's 32 lanes.
__device__ __forceinline__ float split_weight(float my_lse, int nsplit, int c0, float& wsum) {
  float lmax = my_lse;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, d, 32));
  const float my_w = c0 < nsplit ? __builtin_amdgcn_exp2f(my_lse - lmax) : 0.f;
  wsum = my_w;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) wsum += __shfl_xor(wsum, d, 32);
  return my_w;
}

// Merges an item whose splits fit N. All N x Q partial loads go out before the log-sum-exp reduction waits (split
// ids clamped to the last written one, weight 0 past nsplit), so an item costs about two memory round trips.
template <int N, int Q>
__device__ __forceinline__ void merge_item(const uint16_t* __restrict__ part_o, const float* __restrict__ part_lse,
                                           int64_t rec0, int nsplit, int c0, int dim, u32x2* op) {
  const float my_lse = c0 < nsplit ? part_lse[rec0 + c0 * kHeads] : -INFINITY;
  const __amdgpu_buffer_rsrc_t rsrc = part_rsrc(part_o);
  const uint32_t voff = static_cast<uint32_t>(rec0 * kDim + dim) * 2;
  f16x4_t v[Q][N];  // 4 fp16 dims of each quarter of each split
#pragma unroll
  for (int q = 0; q < Q; ++q)
#pragma unroll
    for (int k = 0; k < N; ++k) v[q][k] = load_split(rsrc, voff + 256 * q, min(k, nsplit - 1));
  float wsum;
  const float my_w = split_weight(my_lse, nsplit, c0, wsum);
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    float4_t acc = {};
#pragma unroll
    for (int k = 0; k < N; ++k) acc += __shfl(my_w, k, 32) * __builtin_convertvector(v[q][k], float4_t);
    acc *= 1.f / wsum;
    op[32 * q] = u32x2{bf16x2(acc[0], acc[1]), bf16x2(acc[2], acc[3])};  // 128 dims further on
  }
}

// Merges a Q-quarter item split more than 4 ways (a batch with few rows with keys) 4 splits at a time, so it needs
// no more registers than merge_item<4, Q>; one memory round trip per 4 splits. The same fp32 sum order as merge_item.
template <int Q>
__device__ __forceinline__ void merge_item_by_4(const uint16_t* __restrict__ part_o,
                                                const float* __restrict__ part_lse, int64_t rec0, int nsplit, int c0,
                                                int dim, u32x2* op) {
  float wsum;
  const float my_w = split_weight(c0 < nsplit ? part_lse[rec0 + c0 * kHeads] : -INFINITY, nsplit, c0, wsum);
  const __amdgpu_buffer_rsrc_t rsrc = part_rsrc(part_o);
  const uint32_t voff = static_cast<uint32_t>(rec0 * kDim + dim) * 2;
  float4_t acc[Q] = {};
#pragma unroll 1
  for (int k0 = 0; k0 < nsplit; k0 += 4) {
    f16x4_t v[Q][4];
#pragma unroll
    for (int q = 0; q < Q; ++q)
#pragma unroll
      for (int k = 0; k < 4; ++k) v[q][k] = load_split(rsrc, voff + 256 * q, min(k0 + k, nsplit - 1));
#pragma unroll
    for (int q = 0; q < Q; ++q)
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[q] += __shfl(my_w, k0 + k, 32) * __builtin_convertvector(v[q][k], float4_t);
  }
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    acc[q] *= 1.f / wsum;
    op[32 * q] = u32x2{bf16x2(acc[q][0], acc[q][1]), bf16x2(acc[q][2], acc[q][3])};
  }
}

// Waves per SIMD, at which neither spills: Q = 1 holds up to 32 splits' loads at once; Q = 4 keeps its grid resident
// in one round up to T = 256 (7 workgroups per CU), which the compiler's own choice (94 VGPRs) did not.
template <int Q>
__global__ __launch_bounds__(32 * kMergeItems, Q > 1 ? 7 : 5) void smla_merge_kernel(const uint16_t* __restrict__ part_o,
                                                                      const float* __restrict__ part_lse,
                                                                      const int* __restrict__ row_off,
                                                                      uint16_t* __restrict__ out) {
  const int t = blockIdx.x;
  const int quarter = (blockIdx.y * kMergeItems + (threadIdx.x >> 5)) * Q;  // the item's first quarter of all heads
  const int head = quarter >> 2;
  const int c0 = threadIdx.x & 31;
  const int dim = (quarter & 3) * 128 + 4 * c0;
  const int splits = row_off[t];
  u32x2* op = reinterpret_cast<u32x2*>(out + (static_cast<int64_t>(t) * kHeads + head) * kDim + dim);
  if (splits < 0) {
#pragma unroll
    for (int q = 0; q < Q; ++q) op[32 * q] = u32x2{0, 0};
    return;
  }
  const int nsplit = splits & ((1 << kNsplitBits) - 1);
  // split s of this head: rec0 + s * kHeads
  const int64_t rec0 = static_cast<int64_t>(splits >> kNsplitBits) * kHeads + head;
  // nsplit is uniform over the workgroup (one row), so these branches do not diverge.
  if (nsplit <= 1) return;  // one workgroup held the whole row and wrote it
  if (nsplit <= 2) merge_item<2, Q>(part_o, part_lse, rec0, nsplit, c0, dim, op);  // S = 2: no repeated loads
  else if (nsplit <= 4) merge_item<4, Q>(part_o, part_lse, rec0, nsplit, c0, dim, op);
  // Whole-head items keep the registers (and occupancy) of the S <= 4 path; merged at once, 32 splits x 4 quarters
  // took 98-138 VGPRs however the quarters were laid out.
  else if (Q > 1) merge_item_by_4<Q>(part_o, part_lse, rec0, nsplit, c0, dim, op);
  else if (nsplit <= 8) merge_item<8, Q>(part_o, part_lse, rec0, nsplit, c0, dim, op);
  else if (nsplit <= 16) merge_item<16, Q>(part_o, part_lse, rec0, nsplit, c0, dim, op);
  else merge_item<kMaxSplits, Q>(part_o, part_lse, rec0, nsplit, c0, dim, op);
}

}  // namespace

// Workspace (caller-owned so it can live outside CUDA-graph capture): part_o fp32 [units, 64, 512] (its first half
// holds the fp16 partials), part_lse fp32 [units, 64], row_off int32 [>= T + 1], units >= min(max(T, 260), 32 T).
// num_groups = grid size (min(max(T, 260), 32 T) runs every (row, split) at once; fewer loop). variant is unused
// (the binding passes 0).
void decode(torch::Tensor q, torch::Tensor kv, torch::Tensor idx, torch::Tensor indptr, double scale,
            torch::Tensor out, torch::Tensor part_o, torch::Tensor part_lse, torch::Tensor row_off, int64_t num_groups,
            int64_t /*variant*/) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16 && q.is_contiguous() && q.dim() == 3 &&
                  q.size(1) == kHeads && q.size(2) == kDim,
              "q must be a contiguous bf16 [T, 64, 512] tensor");
  TORCH_CHECK(out.sizes() == q.sizes() && out.scalar_type() == q.scalar_type() && out.is_contiguous(),
              "out must be a contiguous bf16 tensor shaped like q");
  TORCH_CHECK(kv.scalar_type() == torch::kBFloat16 && kv.dim() == 2 && kv.size(1) == kDim && kv.stride(1) == 1 &&
                  kv.stride(0) % 8 == 0 && kv.stride(0) < (int64_t{1} << 31),
              "kv must be bf16 [rows, 512] with unit last stride and a 16-B aligned row stride");
  TORCH_CHECK(idx.scalar_type() == torch::kInt32 && indptr.scalar_type() == torch::kInt32 && idx.is_contiguous() &&
                  indptr.is_contiguous() && indptr.numel() == q.size(0) + 1,
              "idx / indptr must be contiguous int32, indptr [T + 1]");
  const int T = static_cast<int>(q.size(0));
  TORCH_CHECK(part_o.scalar_type() == torch::kFloat32 && part_o.is_contiguous() && part_o.dim() == 3 &&
                  part_o.size(1) == kHeads && part_o.size(2) == kDim &&
                  part_o.size(0) >= std::min(std::max(T, kTargetGroups), T * kMaxSplits),
              "part_o must be contiguous fp32 [units, 64, 512], units >= min(max(T, 260), 32 T)");
  TORCH_CHECK(part_lse.scalar_type() == torch::kFloat32 && part_lse.is_contiguous() &&
                  part_lse.numel() >= part_o.size(0) * kHeads,
              "part_lse must be contiguous fp32 [units, 64]");
  TORCH_CHECK(row_off.scalar_type() == torch::kInt32 && row_off.is_contiguous() && row_off.numel() >= T + 1,
              "row_off must be contiguous int32 [>= T + 1]");
  TORCH_CHECK(num_groups >= 1, "num_groups must be >= 1");
  const int P = static_cast<int>(num_groups);
  if (T == 0) return;
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const float scale_log2 = static_cast<float>(scale * M_LOG2E);
  auto launch = [&](auto kernel, int lds_bytes) {
    TORCH_CHECK(16 * T + 4 * kWaves <= lds_bytes, "T too large for the in-LDS row table");
    hipLaunchKernelGGL(kernel, dim3(P), dim3(kThreads), 0, stream,
                       reinterpret_cast<const uint16_t*>(q.data_ptr()), reinterpret_cast<const uint16_t*>(kv.data_ptr()),
                       static_cast<uint32_t>(kv.stride(0) * 2), idx.data_ptr<int>(), indptr.data_ptr<int>(),
                       reinterpret_cast<uint16_t*>(out.data_ptr()), reinterpret_cast<uint16_t*>(part_o.data_ptr()),
                       part_lse.data_ptr<float>(), row_off.data_ptr<int>(), T, scale_log2);
  };
  if (T < 96) launch(smla_decode_kernel, kLdsBytes);
  else launch(smla_decode_pv_split_kernel, kPvLdsBytes);
  auto launch_merge = [&](auto kernel, int quarters_per_item) {
    hipLaunchKernelGGL(kernel, dim3(T, kHeads * 4 / (kMergeItems * quarters_per_item)), dim3(32 * kMergeItems), 0,
                       stream, reinterpret_cast<const uint16_t*>(part_o.data_ptr()), part_lse.data_ptr<float>(),
                       row_off.data_ptr<int>(), reinterpret_cast<uint16_t*>(out.data_ptr()));
  };
  if (T < kMergeWideT) launch_merge(smla_merge_kernel<1>, 1);
  else launch_merge(smla_merge_kernel<4>, 4);
}

// kforge's binding.cpp defines the module: run(q, kv, indices, indptr, out, scale) calls decode() above with a
// workspace it sizes (part_o, part_lse, row_off) and variant 0.
