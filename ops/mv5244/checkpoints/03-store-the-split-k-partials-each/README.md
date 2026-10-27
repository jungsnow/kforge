# 03-store-the-split-k-partials-each

Published 2026-10-28 from run `mv5244-a` checkpoint `01-store-the-split-k-partials-each`; previous checkpoint `02-hybrid-v7-v8` (`diff.patch`).

## 0004: Store the split-K partials (each split's O already divided by its own l) as fp16 instead of fp32 in both main kernels, and have the merge read fp16, which halves the bytes partials write and read back.

Beam `near-miss`, parent `0001`, replaces `ckpt-02-hybrid-v7-v8`.

Why: At both trace configs S = 2, so 224-258 units each write 64x512 fp32 partials (29-34 MB) that the merge reads back: 58-68 MB next to ~230-270 MB of KV gathers, about 20 % of HBM traffic. At the 750 W cap time follows energy and bytes, so halving that traffic (-10 % of bytes) should cut time by about 6 %. The fp16 hand measurement was +6.6 % cold, and this session's rough bench gave 1.055x (100K) and 1.061x (8K). fp16 is safe because each partial is a convex combination of bf16 V rows (|O| <= max|v|), and it has 3 more mantissa bits than bf16.

Expected: 5.5 %.

| case | before us | after us | speedup |
|---|---|---|---|
| D100k_B128r112_tr | 150.6 | 139.3 | 1.081x |
| D8K_B192r129_tr | 152.5 | 142.2 | 1.072x |
| D100k_B1 | 25.1 | 24.3 | 1.032x |
| D100k_B16 | 46.4 | 42.0 | 1.104x |
| D100k_B256 | 262.7 | 262.4 | 1.001x |
| D8K_B1 | 25.0 | 24.2 | 1.034x |
| D8K_B16 | 45.9 | 42.1 | 1.091x |
| D8K_B256 | 235.7 | 235.2 | 1.002x |

## 0005: Tidy only: drop the T<96 kernel's dead template switches (kVA/kOpt branches, store_tile, s1), share the unit-lookup code between both main kernels, and use the same names in both kernels; same ISA counts as the parent.

Beam `tidy`, parent `0004`, replaces `0004` (readability pass).

Why: The kernel is limited by power and HBM: it runs at the 750 W cap with about 258 busy CUs, at 45-51 % of speed of light. This change does not touch the algorithm, tiles, memory layout or instruction order. VGPR/AGPR, LDS and the MFMA, LDS, global-load, waitcnt and AGPR-copy counts match the parent in all three kernels, so the expected change is 0 % within noise.

Expected: 0 %.

| case | before us | after us | speedup |
|---|---|---|---|
| D100k_B128r112_tr | 140.8 | 140.2 | 1.004x |
| D8K_B192r129_tr | 141.6 | 141.6 | 1.000x |
| D100k_B1 | 24.3 | 24.4 | 0.999x |
| D100k_B16 | 42.1 | 42.3 | 0.995x |
| D100k_B256 | 260.9 | 261.4 | 0.998x |
| D8K_B1 | 24.5 | 24.3 | 1.008x |
| D8K_B16 | 42.1 | 41.9 | 1.004x |
| D8K_B256 | 235.0 | 234.7 | 1.001x |

## Reproduce

- With kforge: `./repro.sh <host>`.
- Without kforge, in the pod: `python ops/mv5244/run_optest.py --ckpt ops/mv5244/checkpoints/03-store-the-split-k-partials-each --optests <optests dir> -- --mode time --phase decode --window trace --candidates ckpt,vllm_ragged_kernel`.
