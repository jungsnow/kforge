# 02-hybrid-v7-v8

From the MV-5244 session's kit (`~/work/mv5244-loop/kf02`, 2026-10-28). It is v10.5's entry point and merge with two
main kernels chosen by graph size T:
- T < 96: `smla_decode_kernel<2, 8, 7>`, the v10.5 tile loop plus MV-5243 prefill run checkpoints 01, 05 and 06
  (next tile's store under the QK tail, one S chain, last-tile mask with the scale in the exp fma);
- T >= 96: `smla_decode_ds_kernel<2>`, PV split by dims (prefill run checkpoint 07) with 08's 16-B P/alpha record.

Measured by that session on mi300-8 GPU 7 (MV-5181 harness, cache-cold, interleaved):
- **Trace configs** (3 rounds): 8K 152.7 -> 147.1 us, 100K 153.7 -> 150.9 us.
- **13-size sweep, both ISLs** (2 rounds): 1.023-1.099x over v10.5 at every size. The dim split wins from T = 96
  (8K 1.020 / 1.011 / 1.024 / 1.048 at 96 / 128 / 192 / 256) and loses 1-11 % below it.
- **Correctness:** `kforge dev check` against checkpoint 01 passed every case (D8K_B192r129_tr head cos diff 4.89e-6).
