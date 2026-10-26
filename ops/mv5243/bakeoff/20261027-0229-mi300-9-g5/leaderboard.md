# mv5243 bake-off on mi300-9-g5, 20261027-0229

Geomean speedup vs production over the target cases (higher is better); median of the runs per case.

| candidate | x prod (targets) | status | note |
|---|---|---|---|
| kforge_ckpt00 | 3.42x | ok 63 |  |
| kf_warm | 3.38x | ok 63 |  |
| aiter_main_autotune@9059673 | 2.29x | ok 63 | same kernel, 48-config autotune at T = 16384 (outside the timed region) |
| sglang_triton_pad576 | 1.73x | ok 63 | SGLang 08f15e76 Triton; needs a 576-wide KV entry (+12.5 % bytes), not drop-in |
| aiter_sparse_mla_fwd | 1.21x | ok 63 | aiter 2ae52469 Gluon (kernel files equal aiter main 90596736) |
| aiter_main_default@9059673 | 1.21x | ok 63 | aiter main: USE_EXP2 / EVEN_H / EVEN_D, autotune off by default (#5590), so its first config |
| aiter_pa_prefill_sparse | 1.13x | ok 63 | aiter 2e38b240 Triton, runtime autotune (unstable: 387 vs 504 us across runs at the decode trace config) |
| vllm_ragged_kernel | 1.00x | ok 63 | production: vLLM ced6857a ragged Triton kernel |
| vllm_up_ragged | 1.00x | ok 63 | vLLM f46021a7, output written in place |

| case | best | best us | kforge_ckpt00 | kf_warm | aiter_main_autotune@9059673 | sglang_triton_pad576 | aiter_sparse_mla_fwd | aiter_main_default@9059673 | aiter_pa_prefill_sparse | vllm_ragged_kernel | vllm_up_ragged |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P100k_s0 | kf_warm | 14135.0 | 14163.4 | 14135.0 | 21525.8 | 28395.9 | 40792.7 | 40882.2 | 44030.3 | 48750.8 | 48769.9 |
| P100k_s1 | kforge_ckpt00 | 14738.0 | 14738.0 | 15094.5 | 23773.9 | 29536.4 | 44110.2 | 44486.4 | 49565.0 | 54647.9 | 54684.3 |
| P100k_s2 | kforge_ckpt00 | 15103.3 | 15103.3 | 15528.2 | 23941.4 | 29759.8 | 45442.8 | 44711.1 | 49910.4 | 55045.9 | 55177.6 |
| P100k_s20 * | kforge_ckpt00 | 15035.6 | 15035.6 | 15389.8 | 23896.7 | 29703.5 | 45240.6 | 44597.2 | 49800.5 | 54995.2 | 55093.2 |
| P100k_s21 * | kforge_ckpt00 | 15122.6 | 15122.6 | 15618.4 | 24022.3 | 29869.5 | 45858.2 | 44905.9 | 50091.2 | 55241.1 | 55281.1 |
| P100k_s22 * | kforge_ckpt00 | 15179.1 | 15179.1 | 15616.2 | 24161.4 | 29975.0 | 45337.4 | 45073.0 | 50293.6 | 55294.6 | 55447.8 |
| P100k_s23 * | kforge_ckpt00 | 15193.4 | 15193.4 | 15636.5 | 23813.0 | 30052.6 | 45392.4 | 45198.7 | 50382.6 | 55337.6 | 55397.2 |
| P100k_s24 * | kf_warm | 14663.6 | 14681.2 | 14663.6 | 21781.9 | 28758.6 | 41573.3 | 41552.4 | 44611.4 | 50426.1 | 50513.2 |
| P100k_s3 | kforge_ckpt00 | 15160.2 | 15160.2 | 15598.8 | 23689.4 | 29912.5 | 45160.1 | 44988.9 | 50174.6 | 55335.8 | 55335.3 |
| P100k_s4 | kforge_ckpt00 | 15194.6 | 15194.6 | 15565.5 | 23794.7 | 30028.2 | 45385.4 | 45112.7 | 50350.5 | 55411.0 | 55469.3 |
| P100k_s5 | kforge_ckpt00 | 15201.3 | 15201.3 | 15614.4 | 24242.6 | 30084.1 | 46303.1 | 45204.5 | 50423.9 | 55360.6 | 55441.4 |
| P100k_s6 | kf_warm | 14374.9 | 14410.8 | 14374.9 | 21904.3 | 28569.4 | 40964.9 | 41310.3 | 44211.0 | 49075.8 | 49071.1 |
| P8K_s0 | kf_warm | 13594.5 | 13694.2 | 13594.5 | 20064.3 | 27492.8 | 37468.9 | 38064.3 | 38528.8 | 44650.3 | 44747.7 |
| P8K_s1 | kf_warm | 13689.8 | 13712.9 | 13689.8 | 19964.5 | 27549.5 | 37789.3 | 38096.2 | 39131.7 | 44909.5 | 44928.1 |
| P8K_s20 * | kf_warm | 13898.9 | 13917.1 | 13898.9 | 19836.2 | 27548.0 | 37510.3 | 38058.0 | 39106.9 | 45220.5 | 45244.2 |
| P8K_s21 * | kf_warm | 13900.4 | 13937.6 | 13900.4 | 19845.0 | 27520.8 | 37504.1 | 38106.4 | 39133.4 | 45276.7 | 45271.4 |
| P8K_s22 * | kf_warm | 13932.7 | 13945.6 | 13932.7 | 20019.9 | 27504.7 | 37492.8 | 38069.3 | 39105.6 | 45236.7 | 45316.4 |
| P8K_s23 * | kf_warm | 13943.9 | 13968.5 | 13943.9 | 20038.9 | 27549.9 | 37545.2 | 38086.4 | 39115.9 | 45238.3 | 45240.4 |
| P8K_s24 * | kf_warm | 13962.4 | 13982.8 | 13962.4 | 19986.9 | 27598.4 | 37506.5 | 38088.1 | 39138.1 | 45257.2 | 45235.6 |
| P8K_s493 | kf_warm | 13703.1 | 13715.3 | 13703.1 | 19811.1 | 27637.1 | 37512.5 | 38076.6 | 39070.6 | 44967.5 | 45002.8 |
| P8K_s82 | kf_warm | 13578.3 | 13623.3 | 13578.3 | 20016.6 | 27549.4 | 37804.8 | 38076.2 | 39141.5 | 45352.2 | 45375.5 |

`*` = target case. Failures and unavailable candidates keep their reason in the JSON next to this file.
