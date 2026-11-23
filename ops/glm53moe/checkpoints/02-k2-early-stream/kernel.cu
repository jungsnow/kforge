// fmoe_spike.cu -- THROWAWAY SPIKE, not product code.
// Small-batch FP8 block-scale fused MoE for gfx950 (GLM-5.3-Flash TP4: hidden 4096, intermediate 512 a rank, 9 slots),
// 1-64 tokens. No sort, no activation quantization, no zero-fill, no atomics.
//
// Variant A (two launches):
//   k1 (gate/up + SiLU): block = work item (pair g = token*slots + slot, column slice s of the intermediate).
//       e = ids[g]; L_e = ordered list of the pairs that hold e. The block works iff its rank in L_e is a multiple of TQ,
//       and then handles the tokens L_e[rank, rank + TQ) on the MFMA M dimension (expert dedup without a sort).
//       16-column items: wave = {gate, up} x {K half}. 8-column items (up to 4 tokens): the tile is 8 gate rows + the
//       8 up rows of the same columns, wave = K quarter. fp8 -> bf16 in registers (exact), MFMA 16x16x32 bf16 against
//       the x rows staged in LDS, fp32 128x128 block scale per 128-K partial.
//       h = silu(min(g, L)) * clamp(u, -L, L) * routing weight -> hbuf (bf16). The slice-0 block of every pair writes
//       ctrl[g] = 1 iff the pair is the first use of its expert inside its group of 16 tokens.
//   k2 (down): block = (16-row band of the 4096 outputs, group of 16 tokens): 256 blocks per token group.
//       wave = K quarter. The h rows of the group are staged in LDS once. The block loops over the owner pairs of the
//       group (its distinct experts). The MFMA M dimension is the token index inside the group, so tokens that do not
//       use the expert read a zero row and one fp32 accumulator carries across all experts. One bf16 store per output
//       element. With more than 16 tokens an expert that several groups use is read once per group.
// Variant B (one launch, 1 and 2 tokens): the k1 work items and the k2 band blocks are blocks of one kernel. A band
//   block finds its experts from the routing table itself, puts all its weights in flight at once, and then waits until
//   every k1 block of this dispatch has written its done flag (the flag value is the dispatch id). The flag is stored
//   and the h rows are write-through stores; the band block polls the flags with cache-bypassing loads and drops its
//   cached view once (one acquire load per wave) before it reads h.
//
// Weight layout (aiter shuffle_weight(layout=(16, 16)) on [E, N, K] e4m3): [n-tile of 16 rows][16-K group][row][k], so
// a 1024-byte chunk holds 64 K of one n-tile, and lane (q, r) of a wave reads the 16 bytes of row r, K q*16..q*16+15.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

struct Args {
    const uint16_t* x;    // [tok, DIM] bf16
    const uint8_t* w1;    // [E, 2 * INTER, DIM] e4m3, shuffled
    const float* s1;      // [E, 2 * INTER / 128, DIM / 128]
    const uint8_t* w2;    // [E, DIM, INTER] e4m3, shuffled
    const float* s2;      // [E, DIM / 128, INTER / 128]
    const int32_t* ids;   // [tok, slots]
    const float* wts;     // [tok, slots]
    uint16_t* hbuf;       // [tok * slots, INTER] bf16 workspace
    int32_t* ctrl;        // [tok * slots] owner flags workspace
    uint16_t* out;        // [tok, DIM] bf16
    const uint8_t* zero;  // 4096 zero bytes (workspace): the target of padding loads
    uint32_t* done;       // variant B: one done flag per k1 block (workspace)
    int32_t tok, slots;
    float limit;          // swiglu limit; 0 = no clamp
    uint32_t epoch;       // variant B: fallback tag when the dispatch id is not used
};

static constexpr int DIM = 4096;
static constexpr int MAXTOK = 64;
#define ORDER() __builtin_amdgcn_sched_barrier(0)   // nothing may be scheduled across: pins the VMEM issue order

__device__ __forceinline__ bf16x8 cvt8_f8(uint32_t d0, uint32_t d1) {
    const bf16x2 a = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(d0, 1.f, false);
    const bf16x2 b = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(d0, 1.f, true);
    const bf16x2 c = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(d1, 1.f, false);
    const bf16x2 e = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(d1, 1.f, true);
    bf16x8 r; r[0] = a[0]; r[1] = a[1]; r[2] = b[0]; r[3] = b[1]; r[4] = c[0]; r[5] = c[1]; r[6] = e[0]; r[7] = e[1];
    return r;
}
// D[m][n] += sum_k A[m][k] * B[k][n]; lane (q, r): A = 8 bf16 of row m = r, B = 8 bf16 of column n = r, both K 8q..8q+7;
// component i of the result is D[4q + i][r].
__device__ __forceinline__ f32x4 mfma16(u32x4 araw, bf16x8 b, f32x4 acc) {
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, araw), b, acc, 0, 0, 0);
}
__device__ __forceinline__ uint16_t f2bf(float f) {   // round to nearest even
    uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
__device__ __forceinline__ u32x4 ntload(const uint8_t* p) { return __builtin_nontemporal_load((const u32x4*)p); }

// ------------------------------------------------------------------ k1: gate/up + activation
// Load order matters: VMEM loads return in issue order, so a load that is needed early must be issued before the
// weights. Order: routing table -> rank; x rows; block scales; routing weights; then the weights (4 blocks of 128 K in
// flight per wave). The compute loop then waits only for the block it uses.

// The pairs that hold expert e, in order (-> s_tok / s_slot of this wave), their count, and the rank of pair g.
template <int SLOTS>
__device__ __forceinline__ void k1_scan(const Args& a, const int g, const int e, const int lane, int16_t* s_tok,
                                        int16_t* s_slot, int& rank, int& cnt) {
    const int nslot = a.tok * SLOTS;
    rank = 0; cnt = 1;
    if (a.tok == 1) {   // one token: every pair is the only use of its expert
        if (lane == 0) { s_tok[0] = 0; s_slot[0] = (int16_t)g; }
        return;
    }
    cnt = 0;
    for (int base = 0; base < nslot; base += 64) {
        const int i = base + lane;
        const int idv = (i < nslot) ? a.ids[i] : -1;
        const bool m = (idv == e);
        const uint64_t mask = __ballot(m);
        const int below = __popcll(mask & ((1ull << lane) - 1ull));
        if (m && cnt + below < MAXTOK) { s_tok[cnt + below] = (int16_t)(i / SLOTS); s_slot[cnt + below] = (int16_t)(i % SLOTS); }
        if (g >= base + 64) rank += __popcll(mask);
        else if (g >= base) rank += __popcll(mask & ((1ull << (g - base)) - 1ull));
        cnt += __popcll(mask);
    }
    if (cnt > MAXTOK) cnt = MAXTOK;
}

// Work item = (pair g, column slice s). HALF = false: 16 columns, waves = {gate, up} x K halves (128 KB of weights).
// HALF = true: 8 columns, the 16 MFMA columns are 8 gate rows and the 8 up rows of the same columns, waves = K
// quarters (64 KB). Small items keep the load of the compute units even at a few tokens: a unit can pull only a
// little more than its fair share of the bandwidth. COH = write-through stores of h (variant B: the reader runs in
// the same dispatch, maybe on another XCD, so the rows must not stay in this XCD's L2).
template <int INTER, int SLOTS, int TQ, bool HALF, bool COH = false>
__device__ __forceinline__ void k1_item(const Args& a, const int g, const int s) {
    constexpr int N1 = 2 * INTER, T = 256;
    constexpr int NB = HALF ? DIM / 128 / 4 : DIM / 128 / 2;              // 128-K blocks per wave
    constexpr int WIN = 4;                                                // blocks in flight per wave
    constexpr int SC = HALF ? 8 : 16;                                     // columns per item
    constexpr size_t W1_EXPERT = (size_t)N1 * DIM, W1_NTILE = (size_t)16 * DIM;
    constexpr int XROW = DIM + 8;                                         // padded LDS row: conflict-free b128 reads
    __shared__ int16_t s_tok[4][MAXTOK], s_slot[4][MAXTOK];               // one copy per wave: no barrier needed
    __shared__ float s_red[4][4][64];
    __shared__ __attribute__((aligned(16))) uint16_t s_x[TQ * XROW];

    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, q = lane >> 4, r = lane & 15;
    const int e = a.ids[g];
    int rank, cnt;
    k1_scan<SLOTS>(a, g, e, lane, s_tok[wave], s_slot[wave], rank, cnt);
    if (s == 0 && tid == 0) {   // owner flag for k2: first use of e inside the pair's group of 16 tokens
        const int prev = rank > 0 ? s_tok[0][rank - 1] : -1;
        a.ctrl[g] = (prev < 0 || prev / 16 != (g / SLOTS) / 16) ? 1 : 0;
    }
    if ((rank % TQ) != 0) return;
    const int me = (cnt - rank) < TQ ? (cnt - rank) : TQ;

    // 1. x rows of the block's tokens (rows past `me` repeat the first token; a chunk index past the end wraps: no
    //    load is conditional)
    constexpr int CH = TQ * (DIM / 8), NLX = (CH + T - 1) / T;
    u32x4 xt[NLX];
#pragma unroll
    for (int k = 0; k < NLX; ++k) {
        const int c = (tid + T * k) % CH; const int m = c / (DIM / 8), off = c % (DIM / 8);
        const int mt = s_tok[wave][rank + (m < me ? m : 0)];
        xt[k] = *(const u32x4*)(a.x + (size_t)mt * DIM + off * 8);
    }
    ORDER();
    // 2. this lane's weight row, its K part, and the block scales
    int row, kpart, xk;
    if constexpr (HALF) {
        row = (r < 8) ? 8 * s + r : INTER + 8 * s + (r - 8);    // lanes r < 8: gate rows; r >= 8: up rows
        kpart = wave; xk = wave * (DIM / 4);
    } else {
        row = ((wave < 2) ? 0 : INTER) + 16 * s + r;            // waves 0-1: gate n-tile; waves 2-3: up n-tile
        kpart = wave & 1; xk = (wave & 1) * (DIM / 2);
    }
    const float* sb = a.s1 + ((size_t)e * (N1 / 128) + row / 128) * (DIM / 128) + kpart * NB;
    float sc[NB];
#pragma unroll
    for (int p = 0; p < NB; ++p) sc[p] = sb[p];
    ORDER();
    // 3. routing weights and output rows (only wave 0 uses them)
    float wt[4];
    int hrow[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mm = 4 * q + i; const int mc = rank + (mm < me ? mm : 0);
        hrow[i] = s_tok[wave][mc] * SLOTS + s_slot[wave][mc];
        wt[i] = a.wts[hrow[i]];
    }
    ORDER();
    // 4. weights: NB blocks of 2 chunks of 1024 B; WIN blocks in flight, in order
    const uint8_t* wb = a.w1 + (size_t)e * W1_EXPERT + (size_t)(row / 16) * W1_NTILE + (size_t)kpart * NB * 2048 + q * 256 + (row % 16) * 16;
    u32x4 wr[NB][2];
#pragma unroll
    for (int p = 0; p < WIN; ++p) {
        wr[p][0] = ntload(wb + p * 2048); ORDER();
        wr[p][1] = ntload(wb + p * 2048 + 1024); ORDER();
    }
#pragma unroll
    for (int k = 0; k < NLX; ++k) {
        const int c = (tid + T * k) % CH; const int m = c / (DIM / 8), off = c % (DIM / 8);
        *(u32x4*)(s_x + m * XROW + off * 8) = xt[k];
    }
    __syncthreads();   // x in LDS

    const uint16_t* xl = s_x + (r < me ? r : 0) * XROW + xk + q * 16;
    f32x4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int p = 0; p < NB; ++p) {   // one 128-K block: 2 chunks, 4 MFMA, then the block scale
        if (p + WIN < NB) {
            wr[p + WIN][0] = ntload(wb + (p + WIN) * 2048); ORDER();
            wr[p + WIN][1] = ntload(wb + (p + WIN) * 2048 + 1024); ORDER();
        }
        const u32x4* x0 = (const u32x4*)(xl + p * 128);
        const u32x4* x1 = (const u32x4*)(xl + p * 128 + 64);
        f32x4 b = mfma16(x0[0], cvt8_f8(wr[p][0][0], wr[p][0][1]), f32x4{0.f, 0.f, 0.f, 0.f});
        b = mfma16(x0[1], cvt8_f8(wr[p][0][2], wr[p][0][3]), b);
        b = mfma16(x1[0], cvt8_f8(wr[p][1][0], wr[p][1][1]), b);
        b = mfma16(x1[1], cvt8_f8(wr[p][1][2], wr[p][1][3]), b);
        acc += b * sc[p];
        ORDER();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) s_red[wave][i][lane] = acc[i];
    __syncthreads();
    if (wave == 0 && r < SC) {
        const float lim = a.limit;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mm = 4 * q + i;
            if (mm < me) {
                float gv, uv;
                if constexpr (HALF) {   // lane (q, r): gate of column r; lane (q, r + 8): up of the same column
                    gv = s_red[0][i][lane] + s_red[1][i][lane] + s_red[2][i][lane] + s_red[3][i][lane];
                    uv = s_red[0][i][lane + 8] + s_red[1][i][lane + 8] + s_red[2][i][lane + 8] + s_red[3][i][lane + 8];
                } else {
                    gv = s_red[0][i][lane] + s_red[1][i][lane];
                    uv = s_red[2][i][lane] + s_red[3][i][lane];
                }
                if (lim > 0.f) { gv = fminf(gv, lim); uv = fminf(fmaxf(uv, -lim), lim); }
                const float hv = gv / (1.f + __expf(-gv)) * uv * wt[i];
                uint16_t* dst = a.hbuf + (size_t)hrow[i] * INTER + SC * s + r;
                if constexpr (COH) __atomic_store_n(dst, f2bf(hv), __ATOMIC_RELAXED);   // write-through (sc0 sc1)
                else *dst = f2bf(hv);
            }
        }
    }
}

// ------------------------------------------------------------------ k2: down projection (variant A)
// NT = token capacity of the variant (1, 2, 4, 8, 16). A block is (16-row band, group of 16 tokens).
// The h rows of the group (NT * SLOTS rows) are staged in LDS once, so the weight stream is the only VMEM traffic of
// the expert loop, and the MFMA A tiles are LDS reads. One batch = BATCH experts: block scale and weights. The expert
// loop is a compile-time chain with early exits, every load is unconditional (padding experts read a zero page and the
// zero row of the LDS copy) and the issue order is pinned, so the batch after the current one is always in flight and
// a compute step waits only for its own batch.
template <int CPW, int BATCH>
struct K2Buf { u32x4 w[BATCH][CPW]; float sc[BATCH]; int hrow[BATCH]; };

template <int INTER, int SLOTS, int NT, int BATCH>
__device__ __forceinline__ void k2_load(const Args& a, const int16_t* s_e, int nown, int base, int band, int wave,
                                        int lane, const int* idrow, K2Buf<INTER / 256, BATCH>& buf) {
    constexpr int CPW = INTER / 256;   // 64-K chunks per wave (K quarter)
    constexpr size_t W2_EXPERT = (size_t)DIM * INTER, W2_NTILE = (size_t)16 * INTER;
    const int r = lane & 15;
    const uint8_t* wbase[BATCH];
#pragma unroll
    for (int k = 0; k < BATCH; ++k) {
        const int oi = base + k;
        const bool valid = oi < nown;
        const int e = s_e[oi];
        int sl = -1;   // the slot of this lane's token that holds e
#pragma unroll
        for (int j = 0; j < SLOTS; ++j) sl = (idrow[j] == e) ? j : sl;
        buf.hrow[k] = (valid && sl >= 0) ? r * SLOTS + sl : NT * SLOTS;   // NT * SLOTS = the zero row
        const float* sp = valid ? a.s2 + ((size_t)e * (DIM / 128) + (band >> 3)) * (INTER / 128) + (wave * CPW * 64) / 128
                                : (const float*)a.zero;
        buf.sc[k] = *sp;
        wbase[k] = (valid ? a.w2 + (size_t)e * W2_EXPERT + (size_t)band * W2_NTILE + (size_t)(wave * CPW) * 1024 : a.zero) + lane * 16;
        ORDER();
    }
#pragma unroll
    for (int k = 0; k < BATCH; ++k) {
#pragma unroll
        for (int c = 0; c < CPW; ++c) { buf.w[k][c] = ntload(wbase[k] + c * 1024); ORDER(); }
    }
}

template <int INTER, int CPW, int BATCH>
__device__ __forceinline__ f32x4 k2_compute(const uint16_t* s_h, int wave, int q, const K2Buf<CPW, BATCH>& buf, f32x4 acc) {
    constexpr int HROW = INTER + 8;
#pragma unroll
    for (int k = 0; k < BATCH; ++k) {
        const uint16_t* hl = s_h + buf.hrow[k] * HROW + (wave * CPW) * 64 + q * 16;
        f32x4 part = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            const u32x4* hp = (const u32x4*)(hl + c * 64);
            part = mfma16(hp[0], cvt8_f8(buf.w[k][c][0], buf.w[k][c][1]), part);
            part = mfma16(hp[1], cvt8_f8(buf.w[k][c][2], buf.w[k][c][3]), part);
        }
        acc += part * buf.sc[k];
        ORDER();
    }
    return acc;
}

// Compile-time chain over the batches (a `#pragma unroll` loop with an early exit is not unrolled past 8 trips):
// step B has batch B in `cur`; it puts batch B + 1 in flight, computes batch B, and goes on.
template <int INTER, int SLOTS, int NT, int BATCH, int B, int MAXB>
__device__ __forceinline__ f32x4 k2_chain(const Args& a, const int16_t* s_e, const uint16_t* s_h, int nown, int band,
                                          int wave, int lane, const int* idrow,
                                          const K2Buf<INTER / 256, BATCH>& cur, f32x4 acc) {
    if constexpr (B >= MAXB) {
        return acc;
    } else {
        if (B * BATCH >= nown) return acc;
        K2Buf<INTER / 256, BATCH> nxt;
        k2_load<INTER, SLOTS, NT, BATCH>(a, s_e, nown, (B + 1) * BATCH, band, wave, lane, idrow, nxt);
        acc = k2_compute<INTER, INTER / 256, BATCH>(s_h, wave, lane >> 4, cur, acc);
        return k2_chain<INTER, SLOTS, NT, BATCH, B + 1, MAXB>(a, s_e, s_h, nown, band, wave, lane, idrow, nxt, acc);
    }
}

template <int INTER, int SLOTS, int NT, int BATCH>
__device__ __forceinline__ void k2_body(const Args& a) {
    constexpr int NP = NT * SLOTS, HROW = INTER + 8, T = 256;
    constexpr int MAXB = (NP + BATCH - 1) / BATCH;
    __shared__ int16_t s_e[4][NP + 2 * BATCH];                               // per wave: experts of the owner pairs
    __shared__ float s_red[4][4][64];
    __shared__ __attribute__((aligned(16))) uint16_t s_h[(NP + 1) * HROW];   // h rows + one zero row
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, q = lane >> 4, r = lane & 15;
    const int band = blockIdx.x % (DIM / 16), t0 = (blockIdx.x / (DIM / 16)) * 16;   // 16-row band, first token of the group
    const int ntg = (a.tok - t0) < NT ? (a.tok - t0) : NT;                 // tokens of this group
    const int nslot = ntg * SLOTS, p0 = t0 * SLOTS;

    // 1. owner pairs of the group -> their experts, compacted in order (each wave on its own, no barrier)
    int nown = 0;
#pragma unroll
    for (int base = 0; base < NP; base += 64) {
        const int i = base + lane;
        const bool in = i < nslot;
        const int cv = a.ctrl[p0 + (in ? i : 0)], iv = a.ids[p0 + (in ? i : 0)];
        const bool m = in && (cv != 0);
        const uint64_t mask = __ballot(m);
        const int below = __popcll(mask & ((1ull << lane) - 1ull));
        if (m) s_e[wave][nown + below] = (int16_t)iv;
        nown += __popcll(mask);
    }
    int idrow[SLOTS];   // routing row of this lane's token (token r of the group on the MFMA M dimension)
#pragma unroll
    for (int j = 0; j < SLOTS; ++j) { const int v = a.ids[p0 + (r < ntg ? r : 0) * SLOTS + j]; idrow[j] = (r < ntg) ? v : -1; }
    ORDER();
    // 2. h -> LDS (rows past the group's pairs repeat row 0 and are never used; a chunk index past the end wraps)
    constexpr int CHN = NP * (INTER / 8), NL = (CHN + T - 1) / T;
    u32x4 ht[NL];
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int c = (tid + T * k) % CHN; const int row = c / (INTER / 8), off = c % (INTER / 8);
        ht[k] = *(const u32x4*)(a.hbuf + (size_t)(p0 + (row < nslot ? row : 0)) * INTER + off * 8);
    }
    ORDER();
    // 3. first batch of weights
    K2Buf<INTER / 256, BATCH> first;
    k2_load<INTER, SLOTS, NT, BATCH>(a, s_e[wave], nown, 0, band, wave, lane, idrow, first);
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int c = (tid + T * k) % CHN; const int row = c / (INTER / 8), off = c % (INTER / 8);
        *(u32x4*)(s_h + row * HROW + off * 8) = ht[k];
    }
    for (int i = tid; i < HROW / 8; i += T) *(u32x4*)(s_h + NP * HROW + i * 8) = u32x4{0u, 0u, 0u, 0u};
    __syncthreads();   // h in LDS

    const f32x4 acc = k2_chain<INTER, SLOTS, NT, BATCH, 0, MAXB>(a, s_e[wave], s_h, nown, band, wave, lane, idrow, first,
                                                                   f32x4{0.f, 0.f, 0.f, 0.f});
#pragma unroll
    for (int i = 0; i < 4; ++i) s_red[wave][i][lane] = acc[i];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = 4 * q + i;
            if (t < ntg) {
                const float v = s_red[0][i][lane] + s_red[1][i][lane] + s_red[2][i][lane] + s_red[3][i][lane];
                a.out[(size_t)(t0 + t) * DIM + band * 16 + r] = f2bf(v);
            }
        }
    }
}

// ------------------------------------------------------------------ variant B: one launch (1 or 2 tokens)
// Band block of the one-launch kernel. It does not depend on k1 for its weights: it finds the distinct experts from
// the routing table, puts ALL its weights in flight, then waits for the done flags of the k1 blocks (wave 0 polls with
// system-coherent loads, the other waves wait at the barrier), stages h (system-coherent loads) and computes.
// POLL = false: the two-launch form of the band block (kernel k2e): no flags, and the h loads are issued before the
// weights, so the weight stream starts as soon as the routing table is known and nothing waits for a store of k1.
template <int INTER, int SLOTS, int NT, bool POLL = true>
__device__ __forceinline__ void k2b_body(const Args& a, const int band, const int nb1, const uint32_t tag) {
    constexpr int NP = NT * SLOTS, HROW = INTER + 8, T = 256, CPW = INTER / 256;
    constexpr size_t W2_EXPERT = (size_t)DIM * INTER, W2_NTILE = (size_t)16 * INTER;
    __shared__ int16_t s_e[4][NP + 2];
    __shared__ float s_red[4][4][64];
    __shared__ __attribute__((aligned(16))) uint16_t s_h[(NP + 1) * HROW];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, q = lane >> 4, r = lane & 15;
    const int tok = a.tok, nslot = tok * SLOTS;

    // 1. distinct experts, in order: lane i (< NP <= 64) holds pair i; a pair is an owner when no earlier pair has its expert
    const int myid = a.ids[lane < nslot ? lane : 0];
    bool dup = false;
#pragma unroll
    for (int j = 0; j < NP; ++j) { const int idj = a.ids[j < nslot ? j : 0]; dup = dup || ((j < lane) && (idj == myid)); }
    const bool own = (lane < nslot) && !dup;
    const uint64_t omask = __ballot(own);
    if (own) s_e[wave][__popcll(omask & ((1ull << lane) - 1ull))] = (int16_t)myid;
    const int nown = __popcll(omask);
    int idrow[SLOTS];
#pragma unroll
    for (int j = 0; j < SLOTS; ++j) { const int v = a.ids[(r < tok ? r : 0) * SLOTS + j]; idrow[j] = (r < tok) ? v : -1; }
    ORDER();
    constexpr int CHN = NP * (INTER / 8), NL = (CHN + T - 1) / T;
    u32x4 ht[NL];
    if constexpr (!POLL) {   // loads return in issue order: h (written by the previous launch) goes first
#pragma unroll
        for (int k = 0; k < NL; ++k) {
            const int c = (tid + T * k) % CHN; const int row = c / (INTER / 8), off = c % (INTER / 8);
            ht[k] = *(const u32x4*)(a.hbuf + (size_t)(row < nslot ? row : 0) * INTER + off * 8);
        }
        ORDER();
    }
    // 2. all weights in flight (padding experts read the zero page)
    float sc[NP];
    int hrow[NP];
    const uint8_t* wbase[NP];
#pragma unroll
    for (int k = 0; k < NP; ++k) {
        const bool valid = k < nown;
        const int e = s_e[wave][k < NP ? k : 0];
        int sl = -1;
#pragma unroll
        for (int j = 0; j < SLOTS; ++j) sl = (idrow[j] == e) ? j : sl;
        hrow[k] = (valid && sl >= 0) ? r * SLOTS + sl : NP;
        const float* sp = valid ? a.s2 + ((size_t)e * (DIM / 128) + (band >> 3)) * (INTER / 128) + (wave * CPW * 64) / 128
                                : (const float*)a.zero;
        sc[k] = *sp;
        wbase[k] = (valid ? a.w2 + (size_t)e * W2_EXPERT + (size_t)band * W2_NTILE + (size_t)(wave * CPW) * 1024 : a.zero) + lane * 16;
        ORDER();
    }
    u32x4 w[NP][CPW];
#pragma unroll
    for (int k = 0; k < NP; ++k) {
#pragma unroll
        for (int c = 0; c < CPW; ++c) { w[k][c] = ntload(wbase[k] + c * 1024); ORDER(); }
    }
    if constexpr (POLL) {
        // 3. wait until every k1 block of this dispatch is done
        if (wave == 0) {
            for (;;) {
                bool pending = false;
                for (int base = 0; base < nb1; base += 64) {
                    const int i = base + lane;
                    const uint32_t v = __atomic_load_n(a.done + (i < nb1 ? i : 0), __ATOMIC_RELAXED);   // bypasses the L2
                    pending = pending || (__ballot(v != tag) != 0);
                }
                if (!pending) break;
                __builtin_amdgcn_s_sleep(8);
            }
        }
        __syncthreads();
        // 4. h -> LDS. The acquire load drops this wave's cached view first: the h rows were written by other blocks
        //    of this same dispatch, maybe on another XCD.
        if (__atomic_load_n(a.done, __ATOMIC_ACQUIRE) != tag) return;
#pragma unroll
        for (int k = 0; k < NL; ++k) {
            const int c = (tid + T * k) % CHN; const int row = c / (INTER / 8), off = c % (INTER / 8);
            ht[k] = *(const u32x4*)(a.hbuf + (size_t)(row < nslot ? row : 0) * INTER + off * 8);
        }
    }
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int c = (tid + T * k) % CHN; const int row = c / (INTER / 8), off = c % (INTER / 8);
        *(u32x4*)(s_h + row * HROW + off * 8) = ht[k];
    }
    for (int i = tid; i < HROW / 8; i += T) *(u32x4*)(s_h + NP * HROW + i * 8) = u32x4{0u, 0u, 0u, 0u};
    __syncthreads();
    // 5. compute
    f32x4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < NP; ++k) {
        const uint16_t* hl = s_h + hrow[k] * HROW + (wave * CPW) * 64 + q * 16;
        f32x4 part = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            const u32x4* hp = (const u32x4*)(hl + c * 64);
            part = mfma16(hp[0], cvt8_f8(w[k][c][0], w[k][c][1]), part);
            part = mfma16(hp[1], cvt8_f8(w[k][c][2], w[k][c][3]), part);
        }
        acc += part * sc[k];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) s_red[wave][i][lane] = acc[i];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = 4 * q + i;
            if (t < tok) {
                const float v = s_red[0][i][lane] + s_red[1][i][lane] + s_red[2][i][lane] + s_red[3][i][lane];
                a.out[(size_t)t * DIM + band * 16 + r] = f2bf(v);
            }
        }
    }
}

#ifndef FMOE_USE_EPOCH
// clang has no builtin for the dispatch id; this declaration binds to the LLVM intrinsic.
extern "C" __device__ unsigned long long fmoe_dispatch_id() __asm("llvm.amdgcn.dispatch.id");
#endif
// Blocks [0, nb1): k1 work items of 8 columns; blocks [nb1, nb1 + 256): band blocks.
template <int INTER, int SLOTS, int TQ>
__device__ __forceinline__ void kb_body(const Args& a) {
    constexpr int NS = INTER / 8;
    const int nb1 = a.tok * SLOTS * NS;
#ifdef FMOE_USE_EPOCH
    const uint32_t tag = a.epoch;
#else
    const uint32_t tag = (uint32_t)fmoe_dispatch_id();   // unique per dispatch: no flag is ever reset
#endif
    if ((int)blockIdx.x < nb1) {
        k1_item<INTER, SLOTS, TQ, true, true>(a, blockIdx.x / NS, blockIdx.x % NS);
        // the h rows and the flag are write-through stores of the same wave, in this order
        if (threadIdx.x == 0) __atomic_store_n(a.done + blockIdx.x, tag, __ATOMIC_RELAXED);
        return;
    }
    k2b_body<INTER, SLOTS, TQ>(a, (int)blockIdx.x - nb1, nb1, tag);
}

// ------------------------------------------------------------------ kernels
#define K1(TQ) __global__ void __launch_bounds__(256) k1_i512_t##TQ(Args a) { k1_item<512, 9, TQ, false>(a, blockIdx.x / 32, blockIdx.x % 32); } \
               __global__ void __launch_bounds__(256) k1h_i512_t##TQ(Args a) { k1_item<512, 9, TQ, true>(a, blockIdx.x / 64, blockIdx.x % 64); }
K1(1) K1(2) K1(4) K1(8)
#undef K1
#define K2(NT) __global__ void __launch_bounds__(256) k2_i512_n##NT(Args a) { k2_body<512, 9, NT, 2>(a); }
K2(1) K2(2) K2(4) K2(8) K2(16)
#undef K2
__global__ void __launch_bounds__(256) kb_i512_t1(Args a) { kb_body<512, 9, 1>(a); }
__global__ void __launch_bounds__(256) kb_i512_t2(Args a) { kb_body<512, 9, 2>(a); }
// k2e: kernel 2 of the two-launch form at 1 and 2 tokens, with its whole weight stream issued at once.
__global__ void __launch_bounds__(256) k2e_i512_n1(Args a) { k2b_body<512, 9, 1, false>(a, (int)blockIdx.x, 0, 0u); }
__global__ void __launch_bounds__(256) k2e_i512_n2(Args a) { k2b_body<512, 9, 2, false>(a, (int)blockIdx.x, 0, 0u); }

// ------------------------------------------------------------------ host entry (ctypes)
// mode: 0 = the whole op, 1 = k1 only, 2 = k2 only (variant A; for timing the two phases apart).
// variant bits 0-1: k1 work items: 0 = 16 columns, 1 = 8 columns, 3 = automatic (8 columns up to 4 tokens, else 16).
// variant bit 2: variant B (one launch) at 1 and 2 tokens; other token counts run variant A.
// variant bit 3: kernel 2 = k2e at 1 and 2 tokens (two launches; the whole weight stream issued at once).
#define LAUNCH_K1(TQ) do { \
    const int kind = (variant & 3) == 3 ? (tok <= 4 ? 1 : 0) : (variant & 3); \
    if (kind == 1) hipLaunchKernelGGL(k1h_i512_t##TQ, dim3(2 * grid1), dim3(256), 0, st, a); \
    else hipLaunchKernelGGL(k1_i512_t##TQ, dim3(grid1), dim3(256), 0, st, a); } while (0)
extern "C" int fmoe_spike_fwd(const void* x, const void* w1, const void* s1, const void* w2, const void* s2,
                              const void* ids, const void* wts, void* hbuf, void* ctrl, void* out,
                              const void* zero, void* done, int tok, int slots, int inter, float limit, int mode,
                              int variant, unsigned epoch, void* stream) {
    if (inter != 512 || slots != 9 || tok < 1 || tok > MAXTOK) return 1;
    Args a;
    a.x = (const uint16_t*)x; a.w1 = (const uint8_t*)w1; a.s1 = (const float*)s1; a.w2 = (const uint8_t*)w2;
    a.s2 = (const float*)s2; a.ids = (const int32_t*)ids; a.wts = (const float*)wts; a.hbuf = (uint16_t*)hbuf;
    a.ctrl = (int32_t*)ctrl; a.out = (uint16_t*)out; a.zero = (const uint8_t*)zero; a.done = (uint32_t*)done;
    a.tok = tok; a.slots = slots; a.limit = limit; a.epoch = epoch;
    hipStream_t st = (hipStream_t)stream;
    const int grid1 = tok * slots * (inter / 16);
    if ((variant & 4) && mode == 0 && tok <= 2) {
        const int gridb = tok * slots * (inter / 8) + DIM / 16;
        if (tok == 1) hipLaunchKernelGGL(kb_i512_t1, dim3(gridb), dim3(256), 0, st, a);
        else hipLaunchKernelGGL(kb_i512_t2, dim3(gridb), dim3(256), 0, st, a);
        return hipGetLastError() == hipSuccess ? 0 : 2;
    }
    if (mode != 2) {
        if (tok <= 1) LAUNCH_K1(1);
        else if (tok <= 2) LAUNCH_K1(2);
        else if (tok <= 4) LAUNCH_K1(4);
        else LAUNCH_K1(8);
    }
    if (mode != 1) {
        const int grid2 = (DIM / 16) * ((tok + 15) / 16);
        if ((variant & 8) && tok == 1) hipLaunchKernelGGL(k2e_i512_n1, dim3(grid2), dim3(256), 0, st, a);
        else if ((variant & 8) && tok == 2) hipLaunchKernelGGL(k2e_i512_n2, dim3(grid2), dim3(256), 0, st, a);
        else if (tok <= 1) hipLaunchKernelGGL(k2_i512_n1, dim3(grid2), dim3(256), 0, st, a);
        else if (tok <= 2) hipLaunchKernelGGL(k2_i512_n2, dim3(grid2), dim3(256), 0, st, a);
        else if (tok <= 4) hipLaunchKernelGGL(k2_i512_n4, dim3(grid2), dim3(256), 0, st, a);
        else if (tok <= 8) hipLaunchKernelGGL(k2_i512_n8, dim3(grid2), dim3(256), 0, st, a);
        else hipLaunchKernelGGL(k2_i512_n16, dim3(grid2), dim3(256), 0, st, a);
    }
    return hipGetLastError() == hipSuccess ? 0 : 2;
}

// ------------------------------------------------------------------ pure read (the floor, in the same harness)
// gx blocks of 256 lanes read nbytes of contiguous memory, 16 B per lane per access, U accesses in flight, nontemporal.
// ROLL = keep U accesses in flight all the time (issue one, use one) instead of U at a time with a full wait between.
template <int U, bool ROLL>
__device__ __forceinline__ void kread_body(const uint8_t* p, long long per_block, int n, uint32_t* sink) {
    const uint8_t* base = p + (long long)blockIdx.x * per_block + threadIdx.x * 16;
    u32x4 acc = {0u, 0u, 0u, 0u};
    int i = 0;
    if constexpr (ROLL) {
        u32x4 t[U];
#pragma unroll
        for (int j = 0; j < U; ++j) { t[j] = ntload(base + (long long)(j < n ? j : 0) * 4096); ORDER(); }
        for (; i + U < n; i += U) {   // each step uses the oldest access and issues the next one
#pragma unroll
            for (int j = 0; j < U; ++j) {
                acc ^= t[j]; ORDER();
                const int nx = i + U + j;
                t[j] = ntload(base + (long long)(nx < n ? nx : 0) * 4096); ORDER();
            }
        }
#pragma unroll
        for (int j = 0; j < U; ++j) acc ^= t[j];
    } else {
        for (; i + U <= n; i += U) {
            u32x4 t[U];
#pragma unroll
            for (int j = 0; j < U; ++j) t[j] = ntload(base + (long long)(i + j) * 4096);
#pragma unroll
            for (int j = 0; j < U; ++j) acc ^= t[j];
        }
        for (; i < n; ++i) acc ^= ntload(base + (long long)i * 4096);
    }
    if (acc[0] == 0x12345678u && acc[3] == 0x9abcdef0u) sink[blockIdx.x] = acc[1];   // keeps the loads alive
}
#define KREAD(U, R) __global__ void __launch_bounds__(256) kread_u##U##_r##R(const uint8_t* p, long long per_block, int n, \
                                                                              uint32_t* sink) { kread_body<U, R>(p, per_block, n, sink); }
KREAD(8, 0) KREAD(16, 0) KREAD(32, 0) KREAD(8, 1) KREAD(16, 1) KREAD(32, 1)
#undef KREAD

// kind: unroll (8, 16, 32) + 100 for the rolling form.
extern "C" int fmoe_spike_read(const void* p, long long nbytes, int gx, int kind, void* sink, void* stream) {
    const long long per_block = nbytes / gx / 4096 * 4096;   // whole 4096-byte rows of 256 lanes x 16 B
    if (per_block <= 0) return 1;
    const uint8_t* pp = (const uint8_t*)p; const int n = (int)(per_block / 4096); uint32_t* sk = (uint32_t*)sink;
    hipStream_t st = (hipStream_t)stream;
    switch (kind) {
        case 16: hipLaunchKernelGGL(kread_u16_r0, dim3(gx), dim3(256), 0, st, pp, per_block, n, sk); break;
        case 32: hipLaunchKernelGGL(kread_u32_r0, dim3(gx), dim3(256), 0, st, pp, per_block, n, sk); break;
        case 108: hipLaunchKernelGGL(kread_u8_r1, dim3(gx), dim3(256), 0, st, pp, per_block, n, sk); break;
        case 116: hipLaunchKernelGGL(kread_u16_r1, dim3(gx), dim3(256), 0, st, pp, per_block, n, sk); break;
        case 132: hipLaunchKernelGGL(kread_u32_r1, dim3(gx), dim3(256), 0, st, pp, per_block, n, sk); break;
        default: hipLaunchKernelGGL(kread_u8_r0, dim3(gx), dim3(256), 0, st, pp, per_block, n, sk); break;
    }
    return hipGetLastError() == hipSuccess ? 0 : 2;
}
