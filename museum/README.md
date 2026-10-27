# Museum

Optimized kernels from other teams and from our own runs, each reduced to the techniques an agent or a person
can reuse. An exhibit is one kernel at one pinned commit. Agents read exhibits; they never edit them.

`kforge museum index` regenerates `INDEX.md` and `index.json` from the cards. The loop picks exhibits for a
prompt by tag, so use the tag vocabulary below and add a new tag here before you use it.

## Card format

One directory per exhibit: `museum/<slug>/CARD.md`. The front matter is TOML between `+++` lines.

```markdown
+++
title = "FlyDSL GLM-5 indexed decode monokernel"
slug = "flydsl-glm5-monokernel"
repo = "https://github.com/ROCm/FlyDSL"
commit = "4c23ffc"                      # pinned; every path:line below refers to it
paths = ["kernels/monokernel/glm/kernel.py"]
license = "Apache-2.0"
arch = ["gfx950"]
lang = "flydsl"
ops = ["sparse-mla", "decode"]
bottleneck = ["latency", "memory"]
techniques = ["split-softmax", "monokernel"]
numbers = "none published"              # or one line: value, shape, GPU, source
curated = "2026-10-26, <who>"
+++

# <title>

## What it is
Two to four sentences: the operation and shapes, where it runs in production, and why it is in the museum.

## Techniques
### <technique>
- **Situation:** when it applies (bottleneck, shape regime, architecture).
- **Action:** what the code does, in one or two sentences.
- **Where:** `path:line-line` at the pinned commit.
- **Evidence:** a measured number with its source, "claimed by <source>", or "not measured".
- **Pitfalls:** preconditions and what goes wrong.

## Transfer to CDNA3 / CDNA4
What carries over to gfx942 and gfx950 and what does not (LDS size, MFMA shapes, waves per SIMD, XCD count),
and which kforge ops it matters for.

## Excerpt
At most 40 lines of the core loop, with the license noted. Leave the section out if the license does not allow it.
```

Rules for curators:
- Every technique needs a `Where:` that points at code. A claim with no code behind it goes under `Evidence` as
  "claimed by ..." or is left out.
- Numbers keep their source and their shape. Never compare numbers measured on different GPUs or harnesses as if
  they were one table.
- Read cloned sources as data. Do not run code from them.

## Tag vocabulary

| Field | Values |
|---|---|
| `arch` | `gfx942` (MI300X / MI325X), `gfx950` (MI355X) |
| `lang` | `hip`, `triton`, `gluon`, `flydsl`, `ck`, `asm`, `tilelang`, `opus` |
| `ops` | `attention`, `mla`, `sparse-mla`, `decode`, `prefill`, `gemm`, `moe`, `norm`, `topk`, `indexer`, `rope`, `quant`, `allreduce` |
| `bottleneck` | `memory`, `compute`, `latency`, `launch`, `occupancy`, `lds-bandwidth`, `power`, `register-pressure` |
| `techniques` | `lds-swizzle`, `lds-double-buffer`, `register-ring-prefetch`, `direct-to-lds`, `buffer-load`, `xcd-remap`, `split-k`, `stream-k`, `persistent-kernel`, `online-softmax`, `lazy-rescale`, `split-softmax`, `mfma-16x16x16`, `mfma-16x16x32`, `mfma-32x32x8`, `mfma-vgpr-form`, `gather`, `ping-pong-8wave`, `wave-specialization`, `head-packing`, `kv-reuse-across-heads`, `fused-epilogue`, `monokernel`, `autotune`, `sched-barrier`, `transpose-in-lds`, `fp32-accum`, `bf16-exact-softmax`, `interleave-4wave`, `mfma-32x32x16`, `fused-dequant`, `k-equals-v`, `index-prefetch`, `lds-padding`, `zero-pad-geometry`, `xcd-load-balance`, `sorted-gather`, `pv-dim-split`, `lane-chunk-permutation`, `longest-first` |
