// SPDX-License-Identifier: MIT
//
// GLM-5.3-Flash sparse MLA (DSA) attention for MI300X / MI325X (gfx942), sized for prefill chunks.
//
// Operator contract:
//   out[t] = softmax(scale * q[t] K_t^T) K_t with K_t = kv[indices[indptr[t]:indptr[t + 1]]]: NoPE latent 512
//   (K = V), 64 heads, bf16 q / kv / out, fp32 softmax. indices are global KV row ids (int32), ragged by indptr.
//   Rows without keys are written as zeros. A row may hold at most 2048 keys (GLM-5.3-Flash index_topk); a longer
//   row is written as NaN instead of a wrong value (kSlotTiles).
//
// One workgroup per row (a prefill chunk has enough rows to fill every CU), 4 waves. QK and the softmax run as in the
// MV-5244 decode kernel, 16 heads per wave, on a K tile in LDS. PV is split by dims instead: each wave owns 128 dims
// of all 64 heads, gathers only those dims of every key, and builds its V^T operands from its own loads with v_perm,
// so V^T never touches LDS; P^T crosses LDS once per tile (8 B per lane).
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kHeads = 64;
constexpr int kDim = 512;
constexpr int kTile = 16;                     // keys per tile
constexpr int kWaves = 4;                     // QK: 16 heads per wave; PV: 128 dims per wave
constexpr int kThreads = 64 * kWaves;
constexpr int kRowBytes = kDim * 2;           // one bf16 KV row
constexpr int kKBytes = kTile * kRowBytes;    // one K tile
constexpr int kSlotTiles = 128;               // tiles (2048 keys) one row's group lists cover
constexpr int kXcdBlock = 32;                 // consecutive rows per XCD in the row-to-workgroup map

// LDS: two K tiles; the 4 group lists (row ids in visiting order); a 16-B record per lane with its P^T and the rescale
// factor of its head, double-buffered by tile parity; 1 / l for the epilogue.
constexpr int kListOff = 2 * kKBytes;
constexpr int kPOff = kListOff + kWaves * kSlotTiles * 16;
constexpr int kInvOff = kPOff + 2 * kWaves * 64 * 16;
constexpr int kLdsBytes = kInvOff + kHeads * 4;

// Tiles in flight in the register ring (the LDS holds two more K tiles, double-buffered).
constexpr int kDepth = 2;
// K fragments are read kKAhead MFMA pairs ahead in the S phase.
constexpr int kKAhead = 4;

typedef short short4_t __attribute__((ext_vector_type(4)));
typedef float float4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef int i32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float4_t mfma16(u32x2 a, u32x2 b, float4_t c) {
  return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
      __builtin_bit_cast(short4_t, a), __builtin_bit_cast(short4_t, b), c, 0, 0, 0);
}

// fp32 -> the nearest bf16 value (round to nearest even), kept as fp32.
__device__ __forceinline__ float bf16_round(float x) {
  const uint32_t a = __float_as_uint(x);
  return __uint_as_float((a + 0x7FFFu + ((a >> 16) & 1u)) & 0xFFFF0000u);
}

// Two bf16-valued fp32 -> packed bf16, lo in bits 0..15 (exact).
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
}

__global__ __launch_bounds__(kThreads, 1) void sparse_mla_prefill_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kv, uint32_t kv_row_stride_bytes,
    const int* __restrict__ indices, const int* __restrict__ indptr, uint16_t* __restrict__ out, int T,
    float scale_log2) {
  __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];

  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  // MFMA lane layout: lane = 16 g + c; g is the group of 4 keys (or of 4 dims in QK's sum). In QK c is the head
  // within the wave; in PV it picks the dim.
  const int lane = threadIdx.x & 63, g = lane >> 4, c = lane & 15;
  const int head = wave * 16 + c;

  // Workgroup b runs on XCD b % 8. Rows go to the XCDs in blocks of kXcdBlock consecutive rows, round robin: the rows
  // an XCD runs together are still neighbours (one request's tokens share KV rows, so they hit the same L2), and every
  // XCD gets its share of a chunk's short rows (a request's first 2048 positions have fewer keys). Contiguous ranges
  // left two of eight XCDs with ~62 % of the work at 8K. Rows past the last full round of blocks keep that layout.
  // Each XCD runs its rows last first, so a chunk's short rows (a request's first 2048 positions) come at the end,
  // longest first, and the CUs finish within about one short row of each other (longest processing time first).
  // In the forward order the long rows ran last, staggered, and the kernel ended on a ragged row of idle CUs:
  // +2 % at P8K; P100k chunks hold only full rows.
  const int xcd = blockIdx.x & 7, xcd_slot = ((T - xcd + 7) >> 3) - 1 - (blockIdx.x >> 3);
  const int rounds = T / (8 * kXcdBlock), tail = T - rounds * 8 * kXcdBlock;
  const int t = xcd_slot < rounds * kXcdBlock
                    ? (xcd + 8 * (xcd_slot / kXcdBlock)) * kXcdBlock + xcd_slot % kXcdBlock
                    : rounds * 8 * kXcdBlock + xcd * (tail >> 3) + min(xcd, tail & 7) + (xcd_slot - rounds * kXcdBlock);
  const int start = indptr[t];
  const int n = indptr[t + 1] - start;
  if (n <= 0) {
    uint32_t* out_row = reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(t) * kHeads * kDim);
    for (int i = threadIdx.x; i < kHeads * kDim / 2; i += kThreads) out_row[i] = 0;
    return;
  }
  const int tiles = (n + kTile - 1) / kTile;

  // Q of this lane's head, dims [32p + 8g, 32p + 8g + 8) for p = 0..15: the same dim order the K reads use.
  const uint16_t* q_row = q + (static_cast<int64_t>(t) * kHeads + head) * kDim + 8 * g;
  u32x4 q_frag[16];
#pragma unroll
  for (int p = 0; p < 16; ++p) q_frag[p] = *reinterpret_cast<const u32x4*>(q_row + 32 * p);

  // Group lists. A group is 4 consecutive key positions; group 4 i + w is entry i of list w in topk order, and tile i
  // holds entry i of each of the 4 lists (keys past the row end repeat its last row and are masked; groups past the
  // row are only loaded). Wave w builds list w in LDS: lane l holds groups 4 l + w and 4 (64 + l) + w.
  //
  // When a list spans more KV rows than L2 holds a few times over, it is visited in order of the groups' first row
  // id, in 16 buckets of [lo, hi]: tile i then holds every list's i-th quantile, so rows that run in step (P100k: 2048
  // keys each) sweep the pool together and share L2 lines (P100k_s20: 17 % -> 50 % L2 hits). Narrower lists keep the
  // topk order. Any permutation of a list gives the same result; ranks come from ballots, so the order and the fp32
  // sum order are the same on every call. A partial last group (bucket 14) keeps its tile and groups past the row end
  // (15) stay last, so the position mask holds.
  constexpr uint32_t kSortSpan = 12288;                 // KV rows (12 MB): about three L2s
  const int full_groups = min(n >> 2, 4 * kSlotTiles);
  i32x4 lane_rows[2];  // row ids of the lane's groups 4 l + w and 4 (64 + l) + w
  uint32_t lo = 0xFFFFFFFFu, hi = 0, rank[2] = {static_cast<uint32_t>(lane), 64u + lane};
  for (int half = 0; half < 2; ++half) {
    const int group = 4 * (64 * half + lane) + wave;
    for (int k = 0; k < 4; ++k) lane_rows[half][k] = indices[start + min(4 * group + k, n - 1)];
    if (group < full_groups) lo = min(lo, (uint32_t)lane_rows[half][0]), hi = max(hi, (uint32_t)lane_rows[half][0]);
  }
  for (int offset = 32; offset >= 1; offset >>= 1)
    lo = min(lo, (uint32_t)__shfl_xor((int)lo, offset)), hi = max(hi, (uint32_t)__shfl_xor((int)hi, offset));
  if (lo < hi && hi - lo > kSortSpan) {
    uint32_t bucket[2], below = 0;
    for (int half = 0; half < 2; ++half) {
      const int group = 4 * (64 * half + lane) + wave;
      bucket[half] = group < full_groups
                         ? min(13u, (uint32_t)((float)((uint32_t)lane_rows[half][0] - lo) * (14.f / (hi - lo + 1.f))))
                         : group == full_groups && (n & 3) ? 14u : 15u;
    }
    auto lanes_below = [](uint64_t m) {
      return __builtin_amdgcn_mbcnt_hi(m >> 32, __builtin_amdgcn_mbcnt_lo((uint32_t)m, 0));
    };
    for (uint32_t b = 0; b < 16; ++b) {  // rank = groups in lower buckets + earlier groups in this one
      const uint64_t m0 = __builtin_amdgcn_ballot_w64(bucket[0] == b), m1 = __builtin_amdgcn_ballot_w64(bucket[1] == b);
      if (bucket[0] == b) rank[0] = below + lanes_below(m0);
      if (bucket[1] == b) rank[1] = below + __builtin_popcountll(m0) + lanes_below(m1);
      below += __builtin_popcountll(m0) + __builtin_popcountll(m1);
    }
  }
  i32x4* own_list = reinterpret_cast<i32x4*>(lds + kListOff) + kSlotTiles * wave;
  own_list[rank[0]] = lane_rows[0];
  own_list[rank[1]] = lane_rows[1];

  // Wave w gathers dims [128 w, 128 w + 128) of every key of a tile: lane (g, c), load k: 16-B chunk x of that slice
  // of key k of the tile's group g (its entry of list g). x = 4 (c & 3) + ((c >> 2) ^ (c & 2)) is a permutation of the
  // 16 chunks: row i of a PV MFMA is then dim chunk x(i), so in the epilogue the 4 lanes of a head store 64 contiguous
  // bytes (x(c) for c = 4g + j over g is the aligned block 4 j..4 j + 3), and each 8 lanes of a K store still cover
  // all 32 LDS banks. Every load is issued (tiles past the row re-read entry 0, an L2 hit) so the loads in flight are
  // the same on every path.
  const int chunk = 4 * (c & 3) + ((c >> 2) ^ (c & 2));
  const i32x4* lists = reinterpret_cast<const i32x4*>(lds + kListOff) + kSlotTiles * g;
  const uint8_t* kv_lane = reinterpret_cast<const uint8_t*>(kv) + 256 * wave + 16 * chunk;
  u32x4 ring[kDepth][4];
  auto group_rows = [&](int tile) { return lists[(tile < tiles ? tile : 0) & (kSlotTiles - 1)]; };
  auto load_tile = [&](const i32x4 rows, u32x4(&dst)[4]) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
      dst[k] = *reinterpret_cast<const u32x4*>(kv_lane + static_cast<uint64_t>(static_cast<uint32_t>(rows[k])) *
                                                             kv_row_stride_bytes);
  };

  // K tile in LDS: row r is key r of the tile, its 16-B chunk x at x ^ (r & 7). Lane (g, c) stores chunk
  // 16 w + x(c) of rows 4 g + k. Per-lane offsets are tile-invariant; what varies per read is a compile-time constant.
  //   K read (row c, chunk (4p + g) ^ (c & 7) = 4 (p ^ b) + (g ^ (c & 3)), b = bit 2 of c): k_read_base[p & 1] + 64 p.
  uint32_t k_store_off[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int row = 4 * g + k;
    k_store_off[k] = row * kRowBytes + (((16 * wave + chunk) ^ (row & 7)) << 4);
  }
  const uint32_t k_col = c * kRowBytes + ((g ^ (c & 3)) << 4);
  const uint32_t k_read_base[2] = {k_col + 64 * ((c >> 2) & 1), k_col - 64 * ((c >> 2) & 1)};

  auto store_part = [&](const u32x4(&src)[4], int buf, int m) {
    *reinterpret_cast<u32x4*>(lds + buf * kKBytes + k_store_off[m]) = src[m];
  };
  // PV is O^T = V^T P^T over the wave's 128 dims. V^T operand d (d = 0..7) holds dim 128 w + 8 x(c) + d of keys
  // 4g..4g+3, a v_perm of the lane's own loads (part m gives operands 2m and 2m + 1), so row i of PV MFMA d is dim
  // 128 w + 8 x(i) + d.
  auto build_vt = [&](const u32x4(&src)[4], int m, u32x2(&vt)[8]) {
    vt[2 * m] = u32x2{__builtin_amdgcn_perm(src[1][m], src[0][m], 0x05040100u),
                      __builtin_amdgcn_perm(src[3][m], src[2][m], 0x05040100u)};
    vt[2 * m + 1] = u32x2{__builtin_amdgcn_perm(src[1][m], src[0][m], 0x07060302u),
                          __builtin_amdgcn_perm(src[3][m], src[2][m], 0x07060302u)};
  };

  // O^T: o[8 k + d] holds dims 128 w + 8 x(4g + j) + d (j = component) of head 16 ((w + k) & 3) + c: block 0 is the
  // wave's own head block, whose P^T it has in registers.
  float4_t o[32] = {};
  u32x2 vt[8];
  float m_run = -INFINITY, l_run = 0.f;

  auto compute_tile = [&](int tile, int buf, const u32x4(&next)[4]) {
    const uint8_t* k_tile = lds + buf * kKBytes;
    auto read_k = [&](int p) { return *reinterpret_cast<const u32x4*>(k_tile + k_read_base[p & 1] + 64 * p); };
    // S phase. The last kKAhead MFMA pairs issue no K reads; the next tile's K store (its 4 parts) goes there instead.
    u32x4 k_frag[16];
#pragma unroll
    for (int p = 0; p < kKAhead; ++p) k_frag[p] = read_k(p);
    // S^T: lane holds keys 4g + j of head c. One accumulation chain: an MFMA whose SrcC is exactly the previous one's
    // result issues back to back, so a second chain only cost 4 adds and 4 VGPRs per tile.
    float4_t s = {};
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      if (p + kKAhead < 16) k_frag[p + kKAhead] = read_k(p + kKAhead);
      else store_part(next, buf ^ 1, p + kKAhead - 16);
      __builtin_amdgcn_sched_barrier(0);
      s = mfma16(k_frag[p].xy, q_frag[p].xy, s);
      s = mfma16(k_frag[p].zw, q_frag[p].zw, s);
      __builtin_amdgcn_sched_barrier(0);
    }
    // Only a row's last tile can hold keys past its end. The scale goes into the max and the exp argument's fma.
    if (__builtin_expect(tile == tiles - 1, 0))
      for (int j = 0; j < 4; ++j) s[j] = tile * kTile + 4 * g + j < n ? s[j] : -INFINITY;
    float tile_max = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])) * scale_log2;
    // Lazy rescale: keep a stale max until some key exceeds it by more than 2^8, so p <= 256 and the accumulators of
    // this head block are rescaled only a few times per row. Each lane checks its own 4 keys, so the cross-lane max
    // (two ds_bpermute round trips) runs only on those tiles.
    float alpha = 1.f;
    if (__builtin_amdgcn_ballot_w64(tile_max > m_run + 8.f)) {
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
    // l sums the bf16 p the PV MFMA uses, so O / l is an exact convex combination of V rows and a dominant key's p
    // rounding cancels (prod gets that from its exact max, p = 1; the lazy max leaves p anywhere in (0, 256]).
    l_run += (prob[0] + prob[1]) + (prob[2] + prob[3]);
    const u32x2 prob_bf16 = {pack_bf16x2(prob[0], prob[1]), pack_bf16x2(prob[2], prob[3])};

    // Every wave's PV needs this head block's P^T and rescale factor: through LDS, double-buffered by tile parity (a
    // fast wave may write tile + 1's before a slow one has read these). The tile's one barrier is here: it also orders
    // the K store of tile + 1 (S phase above) before its reads, and this tile's K reads before tile + 2's store.
    u32x4* x_lds = reinterpret_cast<u32x4*>(lds + kPOff + (tile & 1) * (kWaves * 64 * 16));
    x_lds[64 * wave + lane] = u32x4{prob_bf16.x, prob_bf16.y, __float_as_uint(alpha), 0u};
    // The own head block needs nothing from the other waves: half of its PV MFMAs cover the LDS write and the
    // barrier, the other half the reads of the other blocks' P^T and rescale factors.
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int d = 0; d < 4; ++d) o[d] = mfma16(vt[d], prob_bf16, o[d]);
    __builtin_amdgcn_sched_barrier(0);
    __syncthreads();
    u32x2 p_other[4];
    float alpha_other[4];
#pragma unroll
    for (int k = 1; k < 4; ++k) {
      const int head_block = (wave + k) & 3;
      const u32x4 x = x_lds[64 * head_block + lane];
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
    // PV of the other blocks: operand d feeds 3 head blocks, then tile + 1's operands take the place of the used ones.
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
  __syncthreads();  // the group lists
#pragma unroll
  for (int k = 0; k < kDepth; ++k) load_tile(group_rows(k), ring[k]);
#pragma unroll
  for (int m = 0; m < 4; ++m) store_part(ring[0], 0, m), build_vt(ring[0], m, vt);
  load_tile(group_rows(kDepth), ring[0]);
  __syncthreads();
  for (int base = 0; base < tiles; base += 2 * kDepth) {
#pragma unroll
    for (int u = 0; u < 2 * kDepth; ++u) {
      const int tile = base + u;
      const int next_slot = (u + 1) % kDepth;  // ring slot of tile + 1
      const i32x4 rows = group_rows(tile + 1 + kDepth);
      // The store of tile + 1 is unconditional (no branch in the S phase): the other buffer is free since the last
      // barrier, and after the last tile nothing reads it.
      if (tile < tiles) compute_tile(tile, u & 1, ring[next_slot]);
      load_tile(rows, ring[next_slot]);  // refill it with tile + 1 + kDepth (always issued)
    }
  }

  // 1 / l of this wave's heads goes to every wave (each holds 128 dims of all heads). A row longer than the group
  // lists read wrapped entries: poison it (NaN) rather than return finite wrong values. Rows of <= 2048 keys
  // (GLM-5.3-Flash index_topk) never get there.
  float l_sum = l_run + __shfl_xor(l_run, 16);
  l_sum += __shfl_xor(l_sum, 32);
  float* inv_lds = reinterpret_cast<float*>(lds + kInvOff);
  inv_lds[4 * c + wave] = tiles > kSlotTiles ? __builtin_nanf("") : 1.f / l_sum;
  __syncthreads();

  // Store (k, j) of lane (g, c): dims 128 w + 8 x(4g + j) .. + 8 of head 16 head_block + c, x(4g + j) = 4 j +
  // (g ^ (j & 2)); with the other 3 lanes of the head that is 64 contiguous bytes.
  uint16_t* out_lane = out + (static_cast<int64_t>(t) * kHeads + c) * kDim + 128 * wave;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int head_block = (wave + k) & 3;
    const float inv_l = inv_lds[4 * c + head_block];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      u32x4 packed;
#pragma unroll
      for (int e = 0; e < 4; ++e)
        packed[e] = pack_bf16x2(bf16_round(o[8 * k + 2 * e][j] * inv_l), bf16_round(o[8 * k + 2 * e + 1][j] * inv_l));
      *reinterpret_cast<u32x4*>(out_lane + 16 * head_block * kDim + 32 * j + 8 * (g ^ (j & 2))) = packed;
    }
  }
}

}  // namespace

void glm53flash_sparse_mla_prefill(torch::Tensor q, torch::Tensor kv, torch::Tensor indices, torch::Tensor indptr,
                                   torch::Tensor out, double scale) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16 && q.is_contiguous() && q.dim() == 3 &&
                  q.size(1) == kHeads && q.size(2) == kDim,
              "q must be a contiguous bf16 [T, 64, 512] tensor");
  TORCH_CHECK(out.sizes() == q.sizes() && out.scalar_type() == q.scalar_type() && out.is_contiguous(),
              "out must be a contiguous bf16 tensor shaped like q");
  TORCH_CHECK(kv.scalar_type() == torch::kBFloat16 && kv.dim() == 2 && kv.size(1) == kDim && kv.stride(1) == 1 &&
                  kv.stride(0) % 8 == 0 && kv.stride(0) < (int64_t{1} << 31),
              "kv must be bf16 [rows, 512] with unit last stride and a 16-B aligned row stride under 4 GiB");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 && indptr.scalar_type() == torch::kInt32 &&
                  indices.is_contiguous() && indptr.is_contiguous() && indptr.numel() == q.size(0) + 1,
              "indices / indptr must be contiguous int32, indptr [T + 1]");
  auto aligned16 = [](const torch::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; };
  TORCH_CHECK(aligned16(q) && aligned16(kv) && aligned16(out), "q / kv / out must be 16-B aligned (vector loads)");
  const int T = static_cast<int>(q.size(0));
  if (T == 0) return;
  const hipStream_t stream = c10::hip::getCurrentHIPStream();
  const float scale_log2 = static_cast<float>(scale * M_LOG2E);
  hipLaunchKernelGGL(sparse_mla_prefill_kernel, dim3(T), dim3(kThreads), 0, stream,
                     reinterpret_cast<const uint16_t*>(q.data_ptr()), reinterpret_cast<const uint16_t*>(kv.data_ptr()),
                     static_cast<uint32_t>(kv.stride(0) * 2), indices.data_ptr<int>(), indptr.data_ptr<int>(),
                     reinterpret_cast<uint16_t*>(out.data_ptr()), T, scale_log2);
}
