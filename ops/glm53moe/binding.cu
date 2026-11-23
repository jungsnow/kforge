// glm53moe: the op's fixed pure-read kernel, the floor of the harness. Not editable; part of the evaluator hash.
// gx blocks of 256 lanes read nbytes of contiguous memory, 16 B per lane per access, nontemporal, with 8 accesses in
// flight all the time (issue one, use one): the fastest read form measured on MI355X (spike of 2026-11-11).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
#define ORDER() __builtin_amdgcn_sched_barrier(0)   // pins the VMEM issue order
__device__ __forceinline__ u32x4 ntload(const uint8_t* p) { return __builtin_nontemporal_load((const u32x4*)p); }

__global__ void __launch_bounds__(256) kf_floor_read(const uint8_t* p, long long per_block, int n, uint32_t* sink) {
    constexpr int U = 8;
    const uint8_t* base = p + (long long)blockIdx.x * per_block + threadIdx.x * 16;
    u32x4 acc = {0u, 0u, 0u, 0u};
    u32x4 t[U];
#pragma unroll
    for (int j = 0; j < U; ++j) { t[j] = ntload(base + (long long)(j < n ? j : 0) * 4096); ORDER(); }
    for (int i = 0; i + U < n; i += U) {   // each step uses the oldest access and issues the next one
#pragma unroll
        for (int j = 0; j < U; ++j) {
            acc ^= t[j]; ORDER();
            const int nx = i + U + j;
            t[j] = ntload(base + (long long)(nx < n ? nx : 0) * 4096); ORDER();
        }
    }
#pragma unroll
    for (int j = 0; j < U; ++j) acc ^= t[j];
    if (acc[0] == 0x12345678u && acc[3] == 0x9abcdef0u) sink[blockIdx.x] = acc[1];   // keeps the loads alive
}

// Reads the first nbytes of p (rounded down to whole 4096-byte rows per block) with gx blocks, on `stream`.
extern "C" int fmoe_floor_read(const void* p, long long nbytes, int gx, void* sink, void* stream) {
    const long long per_block = nbytes / gx / 4096 * 4096;
    if (per_block <= 0) return 1;
    hipLaunchKernelGGL(kf_floor_read, dim3(gx), dim3(256), 0, (hipStream_t)stream, (const uint8_t*)p, per_block,
                       (int)(per_block / 4096), (uint32_t*)sink);
    return hipGetLastError() == hipSuccess ? 0 : 2;
}
