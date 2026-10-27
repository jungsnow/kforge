# 03-three-small-changes-on-0036-each

Published 2026-10-28 from run `mv5243-a` checkpoint `08-three-small-changes-on-0036-each`; previous checkpoint `02-keep-0017-sorted-gathers-one-ds` (`diff.patch`).

## 0039: Three small changes on 0036, each measured alone on GPU 5 (bench mode, dim-split kernel). (1) Each XCD runs its rows last first (xcd_slot = ((T - xcd + 7) >> 3) - 1 - (blockIdx.x >> 3)): a chunk's short rows come at the end, longest first, so the CUs finish together (longest processing time first); 3 runs: P8K_s20 +2.0 to +2.2 %, P100k_s20 0 (full rows only). (2) P^T and the rescale factor cross LDS as one 16-B record per lane (one ds_write_b128, 3 ds_read_b128 instead of b64 + b32 pairs); 3 runs: +0.3 to +0.5 % P100k, +0.6 to +0.8 % P8K. (3) 16 sort buckets instead of 32 (fewer ballot rounds per row); 2 runs: +0.2 % P100k, +0.3 to +0.6 % P8K. Together vs 0036: P100k_s20 +0.7 %, P8K_s20 +2.6 %; edge suite + P8K_s20 check pass. Not taken: kSortSpan 4096 (+0.3 % P8K only), own-block MFMA split 2/6, 6/2, 8/0 around the barrier (0.97-0.998x vs 4/4), the other blocks' PV one tile behind under the softmax (0.99x, 153 AGPR copies).

Beam `human`, parent `0036`, replaces `0036`.

| case | before us | after us | speedup |
|---|---|---|---|
| P100k_s20 | 10848.5 | 10798.8 | 1.005x |
| P100k_s21 | 11412.9 | 11333.9 | 1.007x |
| P100k_s22 | 11521.6 | 11443.7 | 1.007x |
| P100k_s23 | 11601.5 | 11501.2 | 1.009x |
| P100k_s24 | 10590.8 | 10338.3 | 1.024x |
| P8K_s20 | 9346.9 | 9207.4 | 1.015x |
| P8K_s21 | 9375.7 | 9215.0 | 1.017x |
| P8K_s22 | 9529.7 | 9511.3 | 1.002x |
| P8K_s23 | 9400.0 | 9325.6 | 1.008x |
| P8K_s24 | 9369.5 | 9209.5 | 1.017x |
| P100k_s0 | 10460.1 | 9755.6 | 1.072x |
| P100k_s1 | 10676.8 | 10646.4 | 1.003x |
| P100k_s2 | 11278.3 | 11230.2 | 1.004x |
| P100k_s3 | 11454.0 | 11372.8 | 1.007x |
| P100k_s4 | 11553.5 | 11460.4 | 1.008x |
| P100k_s5 | 11616.1 | 11520.8 | 1.008x |
| P100k_s6 | 10485.1 | 10030.1 | 1.045x |
| P10k_s0 | 9455.3 | 9148.5 | 1.034x |
| P10k_s1 | 9665.3 | 9354.2 | 1.033x |
| P10k_s443 | 9459.3 | 9164.2 | 1.032x |
| P10k_s510 | 9432.9 | 9228.9 | 1.022x |
| P32K_s0 | 10467.4 | 9765.6 | 1.072x |
| P32K_s1 | 10686.6 | 10652.8 | 1.003x |
| P32K_s2 | 10462.0 | 9738.2 | 1.074x |
| P8K_s0 | 9427.8 | 9133.7 | 1.032x |
| P8K_s1 | 9479.4 | 9288.5 | 1.021x |
| P8K_s493 | 9446.9 | 9140.8 | 1.033x |
| P8K_s82 | 9485.4 | 9262.5 | 1.024x |

## Reproduce

- With kforge: `./repro.sh <host>`.
- Without kforge, in the pod: `python ops/mv5243/run_optest.py --ckpt ops/mv5243/checkpoints/03-three-small-changes-on-0036-each --optests <optests dir> -- --mode time --phase prefill --window trace --candidates ckpt,vllm_ragged_kernel`.

## Lineage since 02-keep-0017-sorted-gathers-one-ds (run mv5243-a, mi300-9 GPU 6, 2026-10-27)

| attempt | change | geomean gain over its incumbent |
|---|---|---|
| 0028 (operator re-run of agent 0027, lost to a network outage) | the S phase accumulates into one MFMA chain instead of two chains summed afterwards (4 fewer adds and 4 fewer live VGPRs per tile) | +0.8 % |
| 0031 (agent, near-miss port of 0022) | keys masked only in a row's last tile; the softmax scale folded into the exp argument's fma | +0.7 % (simpler, -2 lines) |
| 0033 (agent, tidy) | readability pass of 0031 | neutral |
| 0034 (operator try, complexity bar waived) | **PV split by dims**: QK and the softmax stay 16 heads per wave, each wave owns PV for 64 heads x 128 dims, gathers only its 256-B slice of every key and builds the V^T operands with v_perm, so V^T leaves LDS; P^T and the rescale factor cross LDS once per tile; the tile's one barrier sits between the softmax and PV with the own head block's MFMAs around it; a lane chunk permutation keeps the output stores coalesced | +2.5 % |
| 0036 (agent, tidy) | readability pass of 0034 | simpler |
| 0039 (operator try) | longest rows first on each XCD, the P^T + alpha exchange as one 16-B record, 16 sort buckets (this checkpoint) | +1.1 % |

Against checkpoint 02 the geomean of the ten target cases went from 10.67 to 10.14 ms (and from 12.24 ms at
checkpoint 01): P100k_s20 10.80 ms = 83.6 % of measured HBM on useful bytes, P100k_s21-s23 78.5-79.6 %, P8K
83.7-86.5 %, 4.75-5.09x production on every case. The dim split raised the clock 4.5 % at the same 750 W: V^T no
longer crosses LDS (LDS reads per unrolled body 130 -> ~90, writes 42 -> 27).
