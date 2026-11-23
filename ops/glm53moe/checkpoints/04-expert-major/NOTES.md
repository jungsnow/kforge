# 04 expert-major path above 16 tokens (2026-11-11)

`variant.txt` = 19: checkpoint 00 up to 16 tokens, and above 16 tokens four launches that read every expert once per
16 of its tokens, in both projections. Bits 8-15 of the variant hold `threshold + 1` (0 = 16; 275 = the new path at
every token count).

- `kx0_s9`: one block, one lane per expert. Token masks per expert with LDS atomics (`ds_or_b64`), entry indices
  with ballots, then every pair writes itself into its entry. Entry = (expert, up to 16 tokens).
- `kx1_i512`: gate/up + clamped SiLU. 256 blocks, each an equal run of the N * 32 tiles (entry, 16 columns). x rows of
  the entry in LDS, staged once per entry. Rolling window of 8 blocks of 128 K per wave across tiles.
- `kx2_i512`: down. 1024 blocks, each an equal run of the N * 256 (entry, band) pairs. A wave owns a whole band
  (8 chunks in flight, use one, issue one). Partial result of every pair to `y` (fp32, in the `done` workspace).
- `kx3_s9`: out = sum of the 9 partial results of a token.

Workspace: `ctrl` 32 KiB, `done` 16 MiB (the evaluator and `spike/fmoe_spike.py` allocate them).

## Numbers

mi355-b HIP 0, `kforge dev explore`, 3 runs, 44 of 44 checks (L2 to the model math 0.0026 at most):

| tokens | experts | 04 us | 00 us | gain | pure read, 1 launch | 04 / read |
|---|---|---|---|---|---|---|
| 1 | 9 | 14.37 | 14.27 | 0.99x | 9.5 | 1.51 |
| 2 | 17 | 22.05 | 22.04 | 1.00x | 16.4 | 1.34 |
| 4 | 33 | 36.89 | 36.88 | 1.00x | 31.1 | 1.19 |
| 8 | 61 | 63.59 | 63.69 | 1.00x | 56.1 | 1.13 |
| 16 | 109 | 109.63 | 109.70 | 1.00x | 98.9 | 1.11 |
| 32 | 167 | 168.40 | 185.17 | 1.10x | 152.2 | 1.11 |
| 64 | 239 | 239.23 | 329.48 | 1.38x | 216.8 | 1.10 |

Kernels at 64 tokens (device us of a profiled replay): kx1 150.3, kx2 84.5, kx3 4.0, kx0 3.7. At 32: 106.0, 58.2, 3.9, 3.6.
Memory read of one call: kx1 1019.6 MB and kx2 511.2 MB at 64 tokens (1.005x and 1.007x of entries x bytes).

Other cases against checkpoint 00 (ad-hoc, same process, before the window of 8): 17 tokens 117.0 / 116.4, 20:
132.0 / 129.4, 24: 152.2 / 155.3, 33: 186.9 / 201.3, 48: 217.6 / 260.3; 16 hot experts: 32 tokens 93.8 / 118.2,
48: 135.2 / 177.5, 64: 163.0 / 242.1; one expert set for 64 tokens: 55.2 / 141.1.

Against shipped aiter 0.1.28.post1 in the same process (`spike/run_spike.sh`, results/spike/20261111T111434Z and
...T111529Z), spike / shipped us:

| tokens | 1 | 2 | 4 | 8 | 12 | 16 | 17 | 20 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 14.3 / 33.7 | 22.1 / 42.8 | 37.2 / 59.8 | 64.1 / 84.0 | 86.1 / 104.1 | 110.3 / 120.2 | 117.2 / 122.2 | 132.5 / 136.0 | 152.3 / 166.1 | 169.5 / 177.2 | 214.6 / 246.5 | 241.4 / 271.3 |
| 16 hot experts | | | 29.2 / 56.5 | 44.4 / 76.4 | 59.3 / 66.2 | 67.7 / 72.2 | 67.4 / 71.5 | 65.7 / 69.8 | 82.5 / 100.6 | 93.4 / 105.9 | 134.3 / 135.6 | 160.9 / 212.0 |

## What the experiments showed (all on mi355-b HIP 0, replayed graph; logs in
`~/work/glm53flash-moe/results/kforge/adhoc_mi355b/`)

- **Threshold.** The new path costs about 5 us more than the old one at equal work (kx0 + kx3 and two launches):
  8 tokens 69.1 / 63.4, 12: 89.9 / 85.1, 16: 113.7 / 108.9. With random routing the paths tie near 22 tokens; with 16
  hot experts the new path wins from 17 tokens (17: 66.2 / 70.2, 20: 64.6 / 73.7, 24: 81.6 / 94.7). 16 stays.
- **Blocks of kx2.** 256 blocks 90.2 us at 64 tokens, 512: 87.3, 1024: 83.8, 2048: 83.4, 4096: 82.8; at 32 tokens
  61.4, 59.2, 57.2, 58.0, 58.9. 1024 is used.
- **Window of kx1** (blocks of 128 K in flight a wave; kx1 us at 24 / 32 / 48 / 64 tokens): 1: 115 / 128 / 164 / 185,
  2: 95 / 107 / 136 / 152, 4: 95 / 108 / 137 / 154, 8: 96 / 106 / 134 / 150, 16: 98 / 108 / 136 / 151. 8 is used.
- **Writing y costs kx2 about 10 us at 64 tokens** (stores to one sink: 75.0 against 84.8 us; 4.3 us at 32). The
  cost follows the lines that become dirty: half of the store operations with the same lines, 8.8 us; a quarter of
  the lines, 2.4 us; scale loads removed, no change. A contiguous run costs less per line (124,000 lines 11.2 us,
  against 73,700 scattered lines 9.7 us).
  - Whole lines from one store (4 bands of a token gathered in the lanes of one register, `quads_kernel.cu`): no
    gain (85.9 against 85.3).
  - bf16 partial results: 82.0 to 82.7 us (3 us less) and L2 0.0031 to 0.0032 (0.0026 with fp32). Not used.
- **The activation step of kx1 costs about 6 us at 64 tokens** (run in 1 tile of 4: 148.7 against 153.6 us; 105.2
  against 107.1 at 32): the four waves meet at a barrier after every tile, and wave 0 then does the activation.
- **No effect:** unconditional stores (a conditional store makes the compiler's wait counts one too small; fixing that
  with a sink store and a matching store before the loop changed nothing).

## Traps

- A runtime debug switch around the MFMAs made the compiler drain the window at every step (kx1 188 us against
  108). Removing the MFMAs at compile time did the same. Use switches that keep the uses, and read the wait counts
  (`dis.sh`) before a timing is believed.
- Removing all stores of a kernel removes its loads too (dead code): store to a sink instead.
- An array behind a pointer argument (`const int* ee`) ended on the stack: a `scratch_load` in the loop, followed by
  `s_waitcnt vmcnt(0)`. Pass scalars.
- A load issued before the use of the register it replaces needs a copy at the loop end, and the copy waits for
  the load: use, then issue, as the pure read does. Inside one unrolled tile the issue-first order is fine.
- A profiled single call (counters, thread trace) runs at a lower clock than the replay: use its shares, not its
  times.

## Open levers (estimates from the measurements above)

1. kx1 without the per-tile barrier (every wave owns 8 columns, gate and up, and does its own activation): about
   5 us at 64 tokens, 2.5 at 32.
2. kx0 inside kx1 (every block builds the list in LDS; block 0 writes it for kx2 and kx3): about 2 us; the new path
   could then start at about 8 tokens.
3. y written in the order of production (one contiguous run per block): about 3 us at 64 tokens, 1.5 at 32.
4. bf16 partial results: 3 us at 64 tokens for L2 0.0032.
5. Hot experts: kx2 can keep 64 tokens of an expert in LDS (65 KB) and read its weights once; kx1 cannot (x of 16
   tokens is 131 KB). At 64 tokens with 16 hot experts 14 % of the bytes are second reads.
