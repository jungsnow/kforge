# glm53moe: GLM-5.3-Flash FP8 small-batch fused MoE on MI355X

The op behind the campaign in `~/work/glm53flash-moe` (the fastest MoE decode for GLM-5.3-Flash on MI355X). It was
added on 2026-11-11 to measure the headroom of the two-kernel spike with kforge's tools. No agent run exists yet.

## What is here

- `op.toml`: cases `T<n>` = n tokens with random routing (`T<n>s` = 16 hot experts, `T<n>x` = one expert set).
  Targets T1, T2, T4, T8, T16, T32, T64. `[node]` holds the MI355X peaks and the counter passes.
- `CONTRACT.md`: what a `kernel.cu` must compute and export.
- `node_eval.py`: the evaluator. It builds `kernel.cu` with hipcc into a shared library (ctypes entry, as the spike),
  not into a torch extension. `variant.txt` holds the variant argument of the entry point.
- `node_moe.py`, `node_harness.py`, `node_profile_run.py`: the GPU processes. The weights, the routing table, the
  reference and the clock are those of the campaign's op test (`bench/op/test_moe_decode.py`, path in `hosts.toml`).
- `binding.cu`: the op's fixed pure-read kernel. Its time for the bytes of a case is the read floor of the harness.
- `checkpoints/`: 00 two launches (the spike), 01 one launch at 1-2 tokens, 02 and 03 two start-up experiments on
  kernel 2, 04 the expert-major path above 16 tokens (the best one; `start` in `op.toml`). Each has a `NOTES.md`
  with its result.

## Host

`mi355-a-g0` and `mi355-b-g0` in `hosts.toml`: ssh to the node, then `docker exec` into the long-lived container
`user08-moe-kforge` (the `container` key of a host; ssh only). Start and stop it on the node with
`/mnt/nvme3/user08/glm53-moe/bench/kforge_container.sh start|stop` (copy of
`~/work/glm53flash-moe/bench/kforge/kforge_container.sh`). The container sleeps and holds no GPU memory.
The node is shared: get Dung's go for a GPU window, and run an idle check as its own step before every job.

## Commands

```bash
cd ~/work/kforge
uv run kforge sync mi355-a-g0 --op glm53moe
C=ops/glm53moe/checkpoints
uv run kforge dev compile  $C/00-two-launch $C/01-one-launch --op glm53moe --host mi355-a-g0   # no GPU
uv run kforge dev check    $C/00-two-launch $C/01-one-launch --op glm53moe --host mi355-a-g0   # 44 cases, 40 s
uv run kforge dev explore  $C/00-two-launch $C/01-one-launch --op glm53moe --host mi355-a-g0 --repeats 3   # 80 s
uv run kforge dev counters $C/00-two-launch $C/00-two-launch --op glm53moe --host mi355-a-g0 --cases T16:0+1:cand
uv run kforge dev trace    $C/00-two-launch $C/00-two-launch --op glm53moe --host mi355-a-g0 --cases T1
uv run kforge dev power    $C/00-two-launch $C/01-one-launch --op glm53moe --host mi355-a-g0 --cases T1 --seconds 8
```

- A counters case is `CASE[:PASS+PASS[:ALIAS+ALIAS]]`. Passes are the lists of `pmc` in `op.toml` (0 = L2 and memory
  reads, 1 = wave time, 2 = active time by class). Aliases are `cand`, `base`, `floor`. One profiled run takes about
  35 s, so select passes and aliases to keep a job short.
- A base that is the same program as the candidate is not profiled twice.
- Results: `dev/glm53moe/eval/<job>/result.json` and `dev/glm53moe/ledger.jsonl`. `timings[case]` also holds
  `read1_us` (all bytes in one launch), `read2_us` (the bytes of each kernel in its own launch), `sol_us` (bytes at
  7.01 TB/s), `floor_us` (bytes at 8 TB/s) and the kernels of a profiled replay.

## Facts the tools need (measured 2026-11-11)

- One memory read request (`TCC_EA0_RDREQ_sum`) is 128 B on this stack: the pure read of 56.6 MB counts 445,033.
- `SQ_WAVE_CYCLES = SQ_WAIT_ANY + SQ_WAIT_INST_ANY + SQ_ACTIVE_INST_ANY` (units of 4 cycles). `SQ_WAIT_INST_ANY` is
  the time a wave waits to issue an instruction.
- The thread trace needs the decoder directory with the unversioned library name (`_rocm_sdk_devel/lib`). With the
  wrong path rocprofv3 aborts in a child process and a crash handler hangs: the evaluator kills a profiled run after
  300 s.
- The MI355X is not power-capped by this workload: 730-910 W at 2.37-2.38 GHz. The sentence about the 750 W cap that
  `kforge dev power` and `trace` print is for MI300X.
- A harness process holds up to 56 GiB. The driver releases it a moment after the process exits, so the evaluator
  waits until the memory use stops falling before the job's co-tenant check.

Analysis of 2026-11-11: `~/work/glm53flash-moe/results/kforge/HEADROOM.md` (section 7: the expert-major path).

## Quick experiments outside the evaluator

`~/work/glm53flash-moe/results/kforge/adhoc_variants.py` times kernel libraries with the op's clock:
`python3 adhoc_variants.py <op dir on the node> <optests> T64,T32 a.so@19 b.so@19`. `adhoc_mi355b/build_var.sh`
builds one library per `-D` switch set in a few seconds (CPU only) and `dis.sh` prints the wait counts of a
kernel. Run them in the kforge container with `HIP_VISIBLE_DEVICES=<gpu>`; the GPU rules are the same as for a job.
Compile-time switches only: a runtime switch around the MFMAs changes the wait counts (checkpoint 04 notes).
