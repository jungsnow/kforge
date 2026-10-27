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
// The per-row tile loop is the MV-5244 decode kernel's. Only the schedule differs: a prefill chunk has enough rows to
// fill every CU with one workgroup per row, so there is no split-K, no merge and no row prefix in LDS.
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kHeads = 64;
constexpr int kDim = 512;
constexpr int kTile = 16;                     // keys per tile
constexpr int kWaves = 4;                     // 16 heads per wave
constexpr int kThreads = 64 * kWaves;
constexpr int kRowBytes = kDim * 2;           // one bf16 KV row
constexpr int kQuadBytes = kDim * 8;          // V^T: 4 keys x 512 dims
constexpr int kVtOffset = kTile * kRowBytes;  // V^T after K in each LDS buffer
constexpr int kBufBytes = 2 * kVtOffset;      // one tile: K 16 KB + V^T 16 KB
constexpr int kSlotTiles = 128;               // tiles (2048 keys) one row's slot table covers
constexpr int kXcdBlock = 32;                 // consecutive rows per XCD in the row-to-workgroup map

// Tiles in flight in the register ring (the LDS holds two more, double-buffered).
constexpr int kDepth = 2;
// K fragments are read kKAhead MFMA pairs ahead in the S phase. The V^T pairs are read kVAhead MFMA pairs ahead in
// the PV phase (the first kVAhead under the softmax), so the S phase issues only K reads (-2..-6 % on decode batches
// and -8 % on prefill chunks vs reading V^T there; same arithmetic, bit-identical output).
constexpr int kKAhead = 4;
constexpr int kVAhead = 4;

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

// V^T holds 16-B pairs (two dims x 4 keys); this permutation keeps both the transposed stores (lanes 64 B apart)
// and the 16-B PV reads (each 8 lanes read 8 pairs of one aligned 128 B) free of LDS bank conflicts.
__device__ __forceinline__ int vt_pair(int p) { return p ^ ((p >> 3) & 3); }

__global__ __launch_bounds__(kThreads, 1) void sparse_mla_prefill_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kv, uint32_t kv_row_stride_bytes,
    const int* __restrict__ indices, const int* __restrict__ indptr, uint16_t* __restrict__ out, int T,
    float scale_log2) {
  __shared__ __attribute__((aligned(16))) uint8_t lds[2 * kBufBytes];

  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  // MFMA lane layout: lane = 16 g + c; c is the head within the wave, g the group of 4 keys / dims.
  const int lane = threadIdx.x & 63, g = lane >> 4, c = lane & 15;
  const int head = wave * 16 + c;

  // Workgroup b runs on XCD b % 8. Rows go to the XCDs in blocks of kXcdBlock consecutive rows, round robin: the rows
  // an XCD runs together are still neighbours (one request's tokens share KV rows, so they hit the same L2), and every
  // XCD gets its share of a chunk's short rows (a request's first 2048 positions have fewer keys). Contiguous ranges
  // left two of eight XCDs with ~62 % of the work at 8K. Rows past the last full round of blocks keep that layout.
  const int xcd = blockIdx.x & 7, xcd_slot = blockIdx.x >> 3;
  const int rounds = T / (8 * kXcdBlock), tail = T - rounds * 8 * kXcdBlock;
  const int t = xcd_slot < rounds * kXcdBlock
                    ? (xcd + 8 * (xcd_slot / kXcdBlock)) * kXcdBlock + xcd_slot % kXcdBlock
                    : rounds * 8 * kXcdBlock + xcd * (tail >> 3) + min(xcd, tail & 7) + (xcd_slot - rounds * kXcdBlock);
  const int start = indptr[t];
  const int n = indptr[t + 1] - start;
  if (n <= 0) {
    uint32_t* op = reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(t) * kHeads * kDim);
    for (int i = threadIdx.x; i < kHeads * kDim / 2; i += kThreads) op[i] = 0;
    return;
  }
  const int tiles = (n + kTile - 1) / kTile;

  // Q of this lane's head, dims [32p + 8g, 32p + 8g + 8) for p = 0..15: the same dim order the K reads use.
  u32x4 qr[16];
  {
    const uint16_t* qp = q + (static_cast<int64_t>(t) * kHeads + head) * kDim + 8 * g;
#pragma unroll
    for (int p = 0; p < 16; ++p) qr[p] = *reinterpret_cast<const u32x4*>(qp + 32 * p);
  }

  // Slot table in registers: lane l holds the KV rows of group 4 l + wave and 4 (64 + l) + wave, a group being the 4
  // consecutive key positions the wave gathers in one tile (keys past the row end repeat its last row and are masked;
  // groups past the row are only loaded). readlane fetches them.
  //
  // When the wave's groups span more KV rows than L2 holds a few times over, the wave visits them in order of their
  // first row id, in 32 buckets of [lo, hi]: tile i then holds every wave's i-th quantile, so rows that run in step
  // (P100k: 2048 keys each) sweep the pool together and share L2 lines (P100k_s20: 17 % -> 50 % L2 hits). Narrower
  // rows keep the topk order. Any permutation of a wave's groups gives the same result; ranks come from ballots, so
  // the order and the fp32 sum order are the same on every call. A partial last group (bucket 30) keeps its tile and
  // groups past the row end (31) stay last, so the position mask holds.
  constexpr uint32_t kSortSpan = 12288;                 // KV rows (12 MB): about three L2s
  const int full_groups = min(n >> 2, 4 * kSlotTiles);
  i32x4 slot_tab[2];
  uint32_t lo = 0xFFFFFFFFu, hi = 0, bucket[2], rank[2], below = 0;
  for (int h = 0; h < 2; ++h) {
    const int group = 4 * (64 * h + lane) + wave;
    for (int k = 0; k < 4; ++k) slot_tab[h][k] = indices[start + min(4 * group + k, n - 1)];
    if (group < full_groups) lo = min(lo, (uint32_t)slot_tab[h][0]), hi = max(hi, (uint32_t)slot_tab[h][0]);
  }
  for (int o = 32; o >= 1; o >>= 1)
    lo = min(lo, (uint32_t)__shfl_xor((int)lo, o)), hi = max(hi, (uint32_t)__shfl_xor((int)hi, o));
  if (lo < hi && hi - lo > kSortSpan) {
    for (int h = 0; h < 2; ++h) {
      const int group = 4 * (64 * h + lane) + wave;
      bucket[h] = group < full_groups
                      ? min(29u, (uint32_t)((float)((uint32_t)slot_tab[h][0] - lo) * (30.f / (hi - lo + 1.f))))
                      : group == full_groups && (n & 3) ? 30u : 31u;
    }
    for (uint32_t b = 0; b < 32; ++b) {  // rank = groups in lower buckets + earlier groups in this one
      const uint64_t m0 = __builtin_amdgcn_ballot_w64(bucket[0] == b), m1 = __builtin_amdgcn_ballot_w64(bucket[1] == b);
      if (bucket[0] == b) rank[0] = below + __builtin_amdgcn_mbcnt_hi(m0 >> 32, __builtin_amdgcn_mbcnt_lo((uint32_t)m0, 0));
      if (bucket[1] == b)
        rank[1] = below + __builtin_popcountll(m0) + __builtin_amdgcn_mbcnt_hi(m1 >> 32, __builtin_amdgcn_mbcnt_lo((uint32_t)m1, 0));
      below += __builtin_popcountll(m0) + __builtin_popcountll(m1);
    }
    // Wave-private exchange in the second tile buffer, which nothing writes before the prologue's barrier.
    i32x4* s_wave = reinterpret_cast<i32x4*>(lds + kBufBytes) + 128 * wave;
    s_wave[rank[0]] = slot_tab[0];
    s_wave[rank[1]] = slot_tab[1];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    slot_tab[0] = s_wave[lane];
    slot_tab[1] = s_wave[64 + lane];
  }

  // Wave w gathers keys 4w..4w+3 of a tile; lane covers bytes [16 lane, 16 lane + 16) of each row. Every load is
  // issued (tiles past the row re-read a tabled row, an L2 hit) so the loads in flight are the same on every path.
  // slot_tab[1] moves into slot_tab[0] before tile 64 loads, so a row id is one readlane at lane tile & 63 (no
  // per-tile branch), and the row address is a 32 x 32 -> 64-bit unsigned multiply: ~50 SALU per tile fewer.
  const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv);
  u32x4 ring[kDepth][4];
  auto load_tile = [&](int tile, u32x4(&dst)[4]) {
    const int tabled = tile < tiles ? tile : 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t row = __builtin_amdgcn_readlane(slot_tab[0][k], tabled & 63);
      dst[k] = *reinterpret_cast<const u32x4*>(kv_bytes + static_cast<uint64_t>(row) * kv_row_stride_bytes + 16 * lane);
    }
  };

  // Per-lane LDS offsets are tile-invariant; what varies per read is a compile-time constant, so every LDS access is
  // base VGPR + instruction offset (no per-tile address VALU).
  //   K store: row 4w + k, 16-B chunk lane ^ (row & 7).   V^T store: pair 4 lane + m of quad w.
  //   K read (row c, chunk (4p + g) ^ (c & 7) = 4 (p ^ b) + (g ^ (c & 3)), b = bit 2 of c): k_read_base[p & 1] + 64 p.
  //   V^T read (pair 16 i + c of quad g, stored at 16 i + (c ^ (2 (i & 1) + (c >> 3)))): vt_read_base[i & 1] + 256 i.
  uint32_t k_store_off[4], vt_store_off[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int row = 4 * wave + k;
    k_store_off[k] = row * kRowBytes + ((lane ^ (row & 7)) << 4);
    vt_store_off[k] = kVtOffset + wave * kQuadBytes + (vt_pair(4 * lane + k) << 4);
  }
  const uint32_t vt_col = kVtOffset + g * kQuadBytes;
  const uint32_t vt_read_base[2] = {vt_col + ((c ^ (c >> 3)) << 4), vt_col + ((c ^ (2 + (c >> 3))) << 4)};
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

  // O^T: lane holds dims 32 i + 2 (4g + j) (o[2i]) and that + 1 (o[2i + 1]) of head c. Rows of MFMA 2i + 1 are the odd
  // dims beside MFMA 2i's even ones, so one 16-B read of a V^T pair (two dims x 4 keys) feeds both MFMAs.
  float4_t o[32] = {};
  float m_run = -INFINITY, l_run = 0.f;

  auto compute_tile = [&](int tile, int buf, auto&& store_next) {
    const uint8_t* lb = lds + buf * kBufBytes;
    auto read_k = [&](int p) { return *reinterpret_cast<const u32x4*>(lb + k_read_base[p & 1] + 64 * p); };
    auto read_vt = [&](int i) { return *reinterpret_cast<const u32x4*>(lb + vt_read_base[i & 1] + 256 * i); };
    // S phase. The last kKAhead MFMA pairs issue no K reads; the next tile's LDS store (its 4 parts) goes there
    // instead, so its v_perm run under MFMAs and its writes drain while the softmax runs, not in the PV phase beside
    // the V^T reads.
    u32x4 kf[16];
    u32x4 vf[16];
#pragma unroll
    for (int p = 0; p < kKAhead; ++p) kf[p] = read_k(p);
    float4_t s0 = {}, s1 = {};  // S^T: lane holds keys 4g + j of head c
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      if (p + kKAhead < 16) kf[p + kKAhead] = read_k(p + kKAhead);
      else store_next(p + kKAhead - 16);
      __builtin_amdgcn_sched_barrier(0);
      s0 = mfma16(kf[p].xy, qr[p].xy, s0);
      s1 = mfma16(kf[p].zw, qr[p].zw, s1);
      __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int i = 0; i < kVAhead; ++i) vf[i] = read_vt(i);
    const float4_t s = s0 + s1;
    const int key0 = tile * kTile + 4 * g;
    float logit[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) logit[j] = key0 + j < n ? s[j] * scale_log2 : -INFINITY;
    float tile_max = fmaxf(fmaxf(logit[0], logit[1]), fmaxf(logit[2], logit[3]));
    // Lazy rescale: keep a stale max until some key exceeds it by more than 2^8, so p <= 256 and the 128 O^T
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
    for (int j = 0; j < 4; ++j) prob[j] = bf16_round(__builtin_amdgcn_exp2f(logit[j] - m_run));
    // l sums the bf16 p the PV MFMA uses, so O / l is an exact convex combination of V rows and a dominant key's p
    // rounding cancels (prod gets that from its exact max, p = 1; the lazy max leaves p anywhere in (0, 256]).
    l_run += (prob[0] + prob[1]) + (prob[2] + prob[3]);
    const u32x2 prob_bf16 = {pack_bf16x2(prob[0], prob[1]), pack_bf16x2(prob[2], prob[3])};
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (i + kVAhead < 16) vf[i + kVAhead] = read_vt(i + kVAhead);
      __builtin_amdgcn_sched_barrier(0);  // keep each read beside its MFMAs whatever the compiler driver
      o[2 * i] = mfma16(vf[i].xy, prob_bf16, o[2 * i]);
      o[2 * i + 1] = mfma16(vf[i].zw, prob_bf16, o[2 * i + 1]);
    }
  };

  // Ring slot i % kDepth holds tile i until it is stored; LDS buffer i % 2 holds it while computed.
#pragma unroll
  for (int k = 0; k < kDepth; ++k) load_tile(k, ring[k]);
#pragma unroll
  for (int m = 0; m < 4; ++m) store_part(ring[0], 0, m);
  load_tile(kDepth, ring[0]);
  __syncthreads();
  for (int base = 0; base < tiles; base += 2 * kDepth) {
#pragma unroll
    for (int u = 0; u < 2 * kDepth; ++u) {
      const int tile = base + u;
      const int next_slot = (u + 1) % kDepth;  // ring slot of tile + 1
      // The store of tile + 1 is unconditional (no branch in the S phase): the other buffer is free since the last
      // barrier, and after the last tile nothing reads it.
      if (tile < tiles) compute_tile(tile, u & 1, [&](int m) { store_part(ring[next_slot], (u + 1) & 1, m); });
      if (tile + 1 + kDepth == 64) slot_tab[0] = slot_tab[1];
      load_tile(tile + 1 + kDepth, ring[next_slot]);  // refill it with tile + 1 + kDepth (always issued)
      if (tile < tiles) __syncthreads();
    }
  }

  float l_sum = l_run + __shfl_xor(l_run, 16);
  l_sum += __shfl_xor(l_sum, 32);
  // A row longer than the slot table read wrapped slots: poison it (NaN) rather than return finite wrong values.
  // Rows of <= 2048 keys (GLM-5.3-Flash index_topk) never get there.
  const float inv = tiles > kSlotTiles ? __builtin_nanf("") : 1.f / l_sum;
  uint16_t* op = out + (static_cast<int64_t>(t) * kHeads + head) * kDim + 8 * g;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    u32x4 w;
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = pack_bf16x2(bf16_round(o[2 * i][j] * inv), bf16_round(o[2 * i + 1][j] * inv));
    *reinterpret_cast<u32x4*>(op + 32 * i) = w;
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
