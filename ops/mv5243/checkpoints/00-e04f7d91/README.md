# 00: e04f7d91, the starting point

Source: vllm-moreh commit `e04f7d91` (`src/aiter_moreh/csrc/glm53flash_sparse_mla/sparse_mla_prefill.cu`, branch
`dungthai/mv5243-sparse-mla-hip-prefill`, local, not pushed). The code is unchanged; only the header comment was made
self-contained. `flags.txt` carries `-mllvm -amdgpu-mfma-vgpr-form=1`, which the aiter JIT build of that commit
also passes.

## Design

- One workgroup per query row: 4 waves × 16 heads, 256 threads. Each KV row is gathered once for all 64 heads.
- 16-key tiles move through a register ring (depth 2) into double-buffered LDS. Each tile is stored twice:
  - K row-major (16 KB);
  - V^T built with `v_perm` (16 KB).

  That makes 64 KB of LDS, so one workgroup fits per CU.
- `S^T = K Q^T` on `v_mfma_f32_16x16x16bf16_1k` feeds the PV MFMA B operand directly.
- Lazy softmax rescale (threshold 2^8). l sums the bf16-rounded p that PV uses, so a dominant key stays exact.
- Rows are grouped per XCD (workgroup i runs on XCD i % 8), so the rows of one request share an L2.

## Numbers so far (not measured by kforge yet)

From the d7 session, mi300-9 GPU 7, 2026-10-26, MV-5181 trace steps:

| ISL | this kernel | production Triton | sglang_triton_pad576 |
|---|---|---|---|
| 8K | 13.6 ms | 44.6 ms | 27.1 ms |
| 100K | 15.1 ms | 54.9-57.3 ms | 29.1-29.6 ms |

That is about 59 % of measured HBM (4.06 TB/s) on useful bytes; the target is 80 % (about 11.3 ms at 100K). Without
the VGPR-form flag the kernel takes 15.2 / 16.8 ms: the lazy-rescale branch copies all 128 O accumulators from AGPRs
to VGPRs on every tile.

Re-measure with `kforge noise <run>` before trusting these numbers. The aiter JIT build is about 0.6 % slower than a
plain torch-extension build, which is what kforge uses.
