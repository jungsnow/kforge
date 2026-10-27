### What the kernel computes

For every query row t of a decode graph batch:

    out[t, h, :] = softmax_k(scale * q[t, h, :] . K_t[k, :]) @ K_t,    K_t = kv[indices[indptr[t] : indptr[t + 1]], :]

- `q`: [T, 64, 512] bf16, contiguous; T is a decode graph size (1 to 256). 64 heads; NoPE latent 512, and K = V.
- `kv`: [rows, 512] bf16 pool view, unit last stride, 16-byte-aligned row stride (the pool rows are wider; only the
  first 512 values are read). `indices` are int32 global row ids, ragged by `indptr` (int32, T + 1 entries).
- Each row has 0 to 2048 keys; graph-padding rows have 0 keys and are written as zeros. More than 2048 keys is
  outside the contract.
- `scale` is passed in (256^-0.5 in production). Softmax in fp32. `out`: [T, 64, 512] bf16.

### Entry point (fixed; the evaluator's binding calls it)

```cpp
void decode(torch::Tensor q, torch::Tensor kv, torch::Tensor idx, torch::Tensor indptr, double scale,
            torch::Tensor out, torch::Tensor part_o, torch::Tensor part_lse, torch::Tensor row_off, int64_t num_groups,
            int64_t variant);
```

- The binding allocates the split workspace for every call: `part_o` fp32 [U, 64, 512], `part_lse` fp32 [U, 64],
  `row_off` int32 [2 T + 1] (row offsets in the first T + 1; the rest is free for per-row counters), with
  U = min(max(T, 260), 32 T); it passes num_groups = U and variant = 0. Nothing is zeroed: clear what you rely on
  with `hipMemsetAsync` in the launcher. Use less of it if you like; you cannot have more. Keep the signature.
- Launch on the current HIP stream. Every kernel the call launches (main and merge) must be defined in `kernel.cu`.
  `hipMemsetAsync` / `hipMemcpyAsync` are allowed. Do not define a `PYBIND11_MODULE` (the binding does).

### What you are measured on

- The MV-5181 decode trace configs of GLM-5.3-Flash at ISL 8K (T = 192, 129 rows with keys) and 100K (T = 128,
  112 rows with keys): aiter perftest device time, cache-cold KV rotation, candidate and incumbent in one process.
- Before promotion, hidden cases: a graph-size sweep (T = 1, 16, 256 at both ISLs) where small T is latency-bound,
  plus other seeds and a Q scale. A small-T regression blocks a promotion like any other.
- Every call must do the whole computation. Caching results or work across calls is not allowed.

### Correctness

Against an fp32 reference: at least 99 % of elements within rtol = atol = 2e-2; cosine difference at most 1e-4 over
the output and at most 1e-5 for every (row, head) pair (production reaches about 1.8e-6); outputs identical across
repeated calls; rows with no keys exactly zero.

### Hardware: MI300X (gfx942)

- **Layout:** 304 CUs in 8 XCDs (38 CUs each, 4 MB L2 per XCD, 256 MB Infinity Cache). Workgroup i runs on XCD i % 8.
- **Per CU:** 64 KB LDS, 4 SIMDs, 512 VGPR + AGPR per lane per SIMD. Wave64.
- **Measured peaks:** 4.06 TB/s HBM, 614 TFLOPS bf16. **Power:** the card is capped at 750 W; this kernel ran
  fastest with about 258 of 304 CUs busy (S = clamp(260 / rows, 1, 32) splits per row).

### Where it stands

- v10.5 (this checkpoint): 8K trace ~151.5 us (4.82x production, 48 % of measured HBM), 100K ~154.2 us (40 %);
  3.5-13x production at every graph size; T = 1-2 at 0.86-0.89x of the best vendor candidates (~25 us).
- The prefill sibling (MV-5243, kforge run mv5243-a) shares this tile loop and is 17 % past it: see the run's
  checkpoints 01-08 (each with diff.patch and NOTES.md).
