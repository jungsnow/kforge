# 04-row-table-merge-word-early-exit

Published 2026-10-28 from run `mv5244-a` checkpoint `02-operator-re-submission-of`; previous checkpoint `03-store-the-split-k-partials-each` (`diff.patch`).

## What changed (vs 03)

The loop found these changes one at a time as near misses (+0.6 to +1.6 % each) and then stacked them:

1. **One scan finds the units** (0023): `find_unit` returns the (row, split) unit count from its single scan, and
   both main kernels' unit loops test `unit < units`. Each workgroup exits after its last unit, without a second
   `indptr` load, block scan and two barriers.
2. **Ranked row table in LDS** (0017): the row scan in `find_unit` writes each row with keys to
   `ranked[rank] = {t, start, n}` in LDS, and a unit reads its row from there.
3. **One-int merge descriptor** (0013, 0017): per row, `first_unit << 6 | nsplit` (-1 = no keys); the merge takes
   4 rows per step (Q = 4).
4. **Buffer loads for the merge's fp16 partials** (0020).
5. **Conflict-free row-id quads** (0014): the dim-split kernel stores each tile's 4 group quads contiguously (one
   conflict-free 64-byte LDS read) and pads the table by 2 kDepth tiles. A step's read is then a per-pass base
   plus an instruction offset, with no per-tile clamp or wrap.

Stacked, they are +49 lines over 03. The loop held the stack (0025, +4.00 %) as too complex: at 0.1 % per line,
49 lines need +4.9 %. The decode session waived the line rule and re-submitted the same kernel as 0028, because
every run was positive and D100k alone gained +3.4 %.

**Limit:** the ranked row table uses 16 bytes of LDS per row, so the dim-split kernel needs 16 T + 16 <= 49664 bytes,
i.e. T <= 3103 (03: T <= 12348; the decode session's arithmetic). The op contract has T <= 256, and vLLM caps T at 1024.

**Status:** provisional until a repro on a second quiet GPU. During the confirm, another team's jobs briefly used
mi300-8 GPUs 0-3 (not GPU 5).

## 0028: Operator re-submission of attempt 0025 (near-miss beam, parent 0024) with the complexity rule waived; same kernel.cu.

Beam `human`, parent `0005`, replaces `0005`.

| case | before us | after us | speedup |
|---|---|---|---|
| D100k_B128r112_tr | 140.5 | 136.1 | 1.032x |
| D8K_B192r129_tr | 142.6 | 135.2 | 1.055x |
| D100k_B1 | 24.1 | 23.0 | 1.045x |
| D100k_B16 | 42.0 | 39.6 | 1.058x |
| D100k_B256 | 258.9 | 255.5 | 1.013x |
| D8K_B1 | 24.0 | 23.1 | 1.041x |
| D8K_B16 | 41.8 | 39.6 | 1.054x |
| D8K_B256 | 235.4 | 228.4 | 1.031x |

## Reproduce

- With kforge: `./repro.sh <host>`.
- Without kforge, in the pod: `python ops/mv5244/run_optest.py --ckpt ops/mv5244/checkpoints/04-row-table-merge-word-early-exit --optests <optests dir> -- --mode time --phase decode --window trace --candidates ckpt,vllm_ragged_kernel`.
