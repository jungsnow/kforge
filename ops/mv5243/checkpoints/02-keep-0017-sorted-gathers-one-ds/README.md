# 02-keep-0017-sorted-gathers-one-ds

Published 2026-10-27 from run `mv5243-a` checkpoint `04-keep-0017-sorted-gathers-one-ds`; previous checkpoint `01-ff3aa1de` (`diff.patch`).

## 0019: Keep 0017 (sorted gathers + one ds_read_b128 per V^T pair feeding two PV MFMAs) but delete the duplicate bf16x2 helper: the epilogue packs with pack_bf16x2(bf16_round(.), bf16_round(.)), same bits, -8 lines vs the parent, so the change is net shorter than the incumbent

Beam `near-miss`, parent `0017`, replaces `0014`.

Why: With one wave per SIMD the tile loop is bound by LDS reads and MFMA issue running together, at the 750 W cap. The b128 V^T reads halve the PV-phase read instructions per tile (32 -> 16 per wave); 0012/0013 measured +1.1-1.2 % for that and 0017 measured +1.3 % over the incumbent. This attempt adds no work: the ISA stats match the parent exactly (256+37 registers, 256 MFMA, 130 LDS reads, 165 waitcnt). It only removes the 6 lines that put 0017 below its +1.3 % bar; the change is now about 2 lines shorter than the incumbent, so the bar falls to about 1 %.

Expected: 1.2 %.

| case | before us | after us | speedup |
|---|---|---|---|
| P100k_s20 | 11758.6 | 11289.4 | 1.042x |
| P100k_s21 | 11984.2 | 11844.0 | 1.012x |
| P100k_s22 | 12091.1 | 11967.4 | 1.010x |
| P100k_s23 | 12178.5 | 12054.7 | 1.010x |
| P100k_s24 | 11132.0 | 11017.7 | 1.010x |
| P8K_s20 | 9834.9 | 9725.5 | 1.011x |
| P8K_s21 | 9854.4 | 9771.2 | 1.009x |
| P8K_s22 | 10014.1 | 9934.3 | 1.008x |
| P8K_s23 | 9897.4 | 9803.1 | 1.010x |
| P8K_s24 | 9858.4 | 9750.8 | 1.011x |
| P100k_s0 | 11004.8 | 10892.1 | 1.010x |
| P100k_s1 | 11251.0 | 11124.6 | 1.011x |
| P100k_s2 | 11901.6 | 11742.8 | 1.014x |
| P100k_s3 | 12032.1 | 11896.7 | 1.011x |
| P100k_s4 | 12145.4 | 12018.3 | 1.011x |
| P100k_s5 | 12211.9 | 12092.4 | 1.010x |
| P100k_s6 | 11025.0 | 10913.0 | 1.010x |
| P10k_s0 | 9941.0 | 9844.8 | 1.010x |
| P10k_s1 | 10065.5 | 10013.7 | 1.005x |
| P10k_s443 | 9967.4 | 9849.6 | 1.012x |
| P10k_s510 | 9948.2 | 9850.9 | 1.010x |
| P32K_s0 | 10998.5 | 10885.5 | 1.010x |
| P32K_s1 | 11263.7 | 11132.5 | 1.012x |
| P32K_s2 | 10994.3 | 10877.5 | 1.011x |
| P8K_s0 | 9943.9 | 9825.5 | 1.012x |
| P8K_s1 | 10009.9 | 9893.7 | 1.012x |
| P8K_s493 | 9967.7 | 9857.0 | 1.011x |
| P8K_s82 | 10004.0 | 9889.4 | 1.012x |

## 0020: Tidy 0019 without changing what it computes or its schedule: rename softmax locals v/mx/pr/pb to logit/tile_max/prob/prob_bf16 and the bucket loop variable v to b, zero-initialize o[32], s0 and s1 with {} instead of loops and spelled-out literals, and give vt_read_base a const two-element initializer like k_read_base (-2 lines)

Beam `tidy`, parent `0019`, replaces `0019` (readability pass).

Why: The limits are unchanged: gathers and MFMA energy at the 750 W cap, with MFMA and LDS reads saturated together in the S and PV phases. This attempt only renames variables and simplifies initialization. The compile tool's ISA table matches the parent's on every column (256+37 registers, 0 spills, 65536 B LDS, 256 MFMA, 130 LDS reads, 42 LDS writes, 52 global loads, 165 waitcnt, 38 AGPR copies). The check suite passes in full (ALL PASS), so I expect timing within noise.

Expected: 0 %.

| case | before us | after us | speedup |
|---|---|---|---|
| P100k_s20 | 11321.0 | 11380.8 | 0.995x |
| P100k_s21 | 11863.5 | 11855.7 | 1.001x |
| P100k_s22 | 11984.7 | 11971.8 | 1.001x |
| P100k_s23 | 12068.6 | 12054.0 | 1.001x |
| P100k_s24 | 11030.8 | 11017.1 | 1.001x |
| P8K_s20 | 9729.5 | 9716.0 | 1.001x |
| P8K_s21 | 9771.9 | 9746.5 | 1.003x |
| P8K_s22 | 9972.1 | 9917.4 | 1.006x |
| P8K_s23 | 9803.4 | 9781.2 | 1.002x |
| P8K_s24 | 9766.1 | 9739.2 | 1.003x |
| P100k_s0 | 10896.2 | 10868.5 | 1.003x |
| P100k_s1 | 11134.4 | 11129.2 | 1.000x |
| P100k_s2 | 11734.0 | 11729.9 | 1.000x |
| P100k_s3 | 11891.2 | 11891.1 | 1.000x |
| P100k_s4 | 12024.4 | 12005.3 | 1.002x |
| P100k_s5 | 12079.0 | 12062.7 | 1.001x |
| P100k_s6 | 10910.0 | 10886.7 | 1.002x |
| P10k_s0 | 9833.4 | 9822.1 | 1.001x |
| P10k_s1 | 10017.0 | 10019.0 | 1.000x |
| P10k_s443 | 9870.0 | 9849.8 | 1.002x |
| P10k_s510 | 9852.7 | 9839.2 | 1.001x |
| P32K_s0 | 10893.9 | 10877.9 | 1.001x |
| P32K_s1 | 11142.4 | 11131.1 | 1.001x |
| P32K_s2 | 10892.1 | 10881.9 | 1.001x |
| P8K_s0 | 9821.3 | 9798.7 | 1.002x |
| P8K_s1 | 9899.3 | 9880.6 | 1.002x |
| P8K_s493 | 9852.0 | 9834.3 | 1.002x |
| P8K_s82 | 9871.3 | 9856.4 | 1.002x |

## Reproduce

- With kforge: `./repro.sh <host>`.
- Without kforge, in the pod: `python ops/mv5243/run_optest.py --ckpt ops/mv5243/checkpoints/02-keep-0017-sorted-gathers-one-ds --optests <optests dir> -- --mode time --phase prefill --window trace --candidates ckpt,vllm_ragged_kernel`.

## Lineage since 01-ff3aa1de (run mv5243-a, mi300-9 GPU 6, 2026-10-27)

| attempt | change | geomean gain over its incumbent |
|---|---|---|
| 0002 (agent, exploit) | the next tile's LDS store issued under the last 4 QK MFMA pairs, where no K reads remain | +2.0 % |
| 0007 (operator try) | rows go to the 8 XCDs in round-robin blocks of 32 instead of contiguous ranges: requests that start at position 0 left two XCDs with ~62 % of the work at 8K | +8.7 % |
| 0009 (agent, tidy) | readability pass of 0007 | simpler |
| 0014 (operator try, complexity bar waived) | each wave visits its key groups in bucketed KV row-id order when they span more than 12288 rows, so rows that run in step share L2 lines (P100k_s20 L2 hits 17 % -> 50 %) | +2.2 % |
| 0019 (agent, near-miss of 0017) | 0014 plus one ds_read_b128 per stored V^T pair feeding two PV MFMAs, output stores widened to 16 B | +1.3 % |
| 0020 (agent, tidy) | readability pass of 0019 | simpler |

The GPU runs this kernel at its 750 W cap (GFX clock ~1.4-1.5 GHz), so time follows energy per call, not stalls;
see `knowledge/PRIORS.md` and the run's notes. Against checkpoint 01 the geomean of the ten target cases went from
12.24 to 10.67 ms; P100k_s20 is 11.29 ms, 79.9 % of measured HBM on useful bytes (the ticket's 80 % is 11.28 ms).
