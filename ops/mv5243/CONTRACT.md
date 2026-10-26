### What the kernel computes

For every query row t of a prefill chunk:

    out[t, h, :] = softmax_k(scale * q[t, h, :] . K_t[k, :]) @ K_t,    K_t = kv[indices[indptr[t] : indptr[t + 1]], :]

- `q`: [T, 64, 512] bf16, contiguous. 64 heads; NoPE latent 512, and K = V (the same 512 values are the key and
  the value).
- `kv`: [rows, 512] bf16 pool, unit last stride, 16-byte-aligned row stride. `indices` are int32 global row ids,
  ragged by `indptr` (int32, T + 1 entries).
- Each row has 0 to 2048 keys (GLM-5.3-Flash index_topk). A row with 0 keys is written as zeros. More than 2048 keys
  is outside the contract (writing NaN there is fine).
- `scale` is passed in (256^-0.5 in production). Softmax in fp32. `out`: [T, 64, 512] bf16.

### Entry point (fixed; the evaluator's binding calls it)

```cpp
void glm53flash_sparse_mla_prefill(torch::Tensor q, torch::Tensor kv, torch::Tensor indices, torch::Tensor indptr,
                                   torch::Tensor out, double scale);
```

- Launch on the current HIP stream (`c10::hip::getCurrentHIPStream()`).
- Do not allocate memory inside the call: everything the call launches is timed.
- Every kernel the call launches must be defined in `kernel.cu`. `hipMemsetAsync` / `hipMemcpyAsync` are allowed.

### What you are measured on

- Production prefill chunks of GLM-5.3-Flash at ISL 8K and 100K, from the MV-5181 traces: T = 16384 rows per
  chunk, causal and ragged.
  - A row at position p has min(p + 1, 2048) keys.
  - The rows of one request share most of their keys, and the indexer picks runs of 4 contiguous tokens.
- Timing is aiter perftest device time over repeated calls with the same inputs: at these sizes the harness does
  not rotate them. The candidate and the incumbent are timed in the same process, writing the same output buffer.
- Every call must do the whole computation. Caching results or work across calls is not allowed.
- Other shapes, seeds and inputs that you cannot see are run before anything is promoted.

### Correctness

Against an fp32 reference:
- at least 99 % of elements within rtol = atol = 2e-2;
- cosine difference at most 1e-4 over the output;
- at most 1e-5 for every (row, head) pair (production reaches about 3e-6);
- outputs identical across repeated calls, which catches races;
- rows with no keys exactly zero.

### Hardware: MI300X (gfx942)

- **Layout:** 304 CUs in 8 XCDs (38 CUs each, 4 MB L2 per XCD, 256 MB Infinity Cache). Workgroup i is dispatched
  to XCD i % 8.
- **Per CU:** 64 KB LDS, 4 SIMDs. Per SIMD: 512 VGPR + AGPR per lane, allocated in 8-register granules, at most
  8 waves. Wave64.
- **MFMA bf16:** `v_mfma_f32_16x16x16bf16_1k` and `v_mfma_f32_32x32x8bf16_1k`.
- **Measured peaks on this platform:** 4.06 TB/s HBM, 614 TFLOPS bf16.
- **Power:** the card is capped at 750 W, so clocks fall as more CUs are busy. The MV-5244 decode kernel ran
  fastest with about 258 of 304 CUs busy.

### Where it stands

- Checkpoint 01 (d7's ff3aa1de): 11.8 ms (8K) and 13.1 ms (100K) per chunk in d7's counter pass, about 69 % of
  measured HBM on useful bytes at 100K. kforge's own A/A on mi300-9 measured 11.8-12.4 / 13.7-14.0 ms.
- Production Triton: about 45 / 56-59 ms.
- Target: at least 80 % of measured HBM on useful bytes at 100K, which is about 11.3 ms.
- d7's diagnosis: the limit is how fast one wave per SIMD issues its ~280 instructions per 16-key tile.
