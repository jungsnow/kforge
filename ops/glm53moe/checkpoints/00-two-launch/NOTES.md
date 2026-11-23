# 00 two launches (the spike of 2026-11-11)

`kernel.cu` is `~/work/glm53flash-moe/spike/fmoe_spike.cu` as of 2026-11-11 06:55Z; `variant.txt` = 3 (8-column work
items up to 4 tokens, 16-column above; two launches at every token count).

Kernel 1 (gate/up + clamped SiLU) and kernel 2 (down), no sort, no activation quantization, no atomics.

mi355-a HIP 0, `kforge dev explore`, 3 runs, 44 of 44 checks:

| tokens | experts | us | pure read, 1 launch | pure read, 2 launches | us / 1-launch read |
|---|---|---|---|---|---|
| 1 | 9 | 14.14 | 9.5 | 11.2 | 1.49 |
| 2 | 17 | 21.84 | 16.4 | 18.4 | 1.33 |
| 4 | 33 | 36.44 | 31.4 | 32.3 | 1.16 |
| 8 | 61 | 62.97 | 56.5 | 57.3 | 1.11 |
| 16 | 109 | 108.29 | 99.2 | 101.3 | 1.09 |
| 32 | 167 | 183.04 | 153.0 | 156.2 | 1.20 |
| 64 | 239 | 327.83 | 218.3 | 217.6 | 1.50 |
