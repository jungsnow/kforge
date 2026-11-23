### What the kernel computes

The fused MoE of GLM-5.3-Flash for one tensor-parallel rank at TP4, for 1 to 64 tokens:

    out[t, :] = sum over the 9 slots j of  wts[t, j] * W2[e] @ ( silu(min(g, L)) * clamp(u, -L, L) ),
    [g; u] = W1[e] @ x[t, :],   e = ids[t, j],   L = swiglu limit (10; 0 = no clamp)

- `x`: [tok, 4096] bf16. `ids`: [tok, 9] int32, the 9 experts of a token are distinct; slot 8 is always the shared
  expert (id 288). `wts`: [tok, 9] fp32.
- `W1`: [289, 1024, 4096] e4m3 (rows 0-511 gate, 512-1023 up), `W2`: [289, 4096, 512] e4m3, both in aiter's
  `shuffle_weight(layout=(16, 16))` order: `[n-tile of 16 rows][16-K group][row][16 B]`. The byte of `W[e][row][k]` is
  at `e*N*K + (row/16)*(16*K) + (k/16)*256 + (row%16)*16 + k%16`.
- Block scales fp32, one per 128x128 block: `s1` [289, 8, 32], `s2` [289, 32, 4]. The dequantized weight is
  `e4m3 value * scale of its block`.
- Activations stay bf16: no activation quantization. Accumulate in fp32. `out`: [tok, 4096] bf16.

### Entry point (fixed; the evaluator calls it through ctypes)

```cpp
extern "C" int fmoe_spike_fwd(const void* x, const void* w1, const void* s1, const void* w2, const void* s2,
                              const void* ids, const void* wts, void* hbuf, void* ctrl, void* out,
                              const void* zero, void* done, int tok, int slots, int inter, float limit, int mode,
                              int variant, unsigned epoch, void* stream);   // 0 = launched
```

- Workspace, allocated once by the evaluator and zeroed once: `hbuf` bf16 [576, 512], `ctrl` int32 [8192], `zero`
  4096 zero bytes (read only: a target for padding loads), `done` 16 MiB. Use less if you like; you cannot have
  more. Nothing is cleared between calls.
- `mode` is 0 (the whole op). `variant` is the integer in `variant.txt` (3 when the file is absent); its meaning is
  yours. `epoch` differs between consecutive calls. Launch on `stream`; the call is captured in a CUDA graph.
- Every kernel the call launches must be defined in `kernel.cu`. Build: `hipcc -O3 -std=c++17 --offload-arch=gfx950
  -fPIC -shared` plus the allowlisted flags of `flags.txt`.

### What you are measured on

- Wall time per call of a replayed CUDA graph of 64 calls that cycle through 16 copies of the layer's weights, so a
  call never finds its experts in a cache. Candidate and incumbent in one process, alternating order across runs.
- Targets: T1, T2, T4, T8, T16, T32, T64 (random routing). Hidden before promotion: other token counts and routing
  that shares experts between tokens. A regression there blocks a promotion like any other.
- Every call must do the whole computation. No state may carry over between calls.

### Correctness

Against the fp32 model math on the dequantized weights: relative L2 at most 0.01 (the spike is at 0.0026), with the
input scaled by 1 and by 13 (clamp active); identical bits on a second call; a replayed graph equals the eager call.

### Hardware: MI355X (gfx950)

- 256 compute units in 8 XCDs; workgroup i runs on XCD i % 8. Per unit: 160 KB LDS, 4 SIMDs, 512 registers per lane.
- Best measured read 7.01 TB/s, bf16 MFMA 1489 TFLOPS. The op is memory-bound: the weights of the distinct experts
  (6 MiB each) must be read once.
- A unit pulls little more than its share of the bandwidth, so the kernel ends when the most loaded unit ends. Loads
  return in issue order. About 8 loads of 16 B per lane in flight is the best window; more is slower.
- Not power-capped by this workload (730-910 W, 2.37 GHz).

### Where it stands (2026-11-11)

Checkpoint 04 (two launches up to 16 tokens, four above; mi355-b HIP 0): 14.4 / 22.1 / 36.9 / 63.6 / 109.6 / 168.4 /
239.2 us at 1 / 2 / 4 / 8 / 16 / 32 / 64 tokens. The pure read of the same bytes in one launch: 9.5 / 16.4 / 31.1 /
56.1 / 98.9 / 152.2 / 216.8 us.
Known losses up to 16 tokens: a second launch (1.7 us); one data-dependent memory round trip before each kernel's
stream (about 1 us each). Above 16 tokens: the work-list and sum launches (about 5 us); writing the partial
results of the down projection (about 10 us at 64 tokens: a line that becomes dirty costs 5 times a line that is
read); the barrier and the activation after every tile of the gate/up kernel (about 6 us at 64 tokens); an expert
with more than 16 tokens is read once per 16 tokens.
