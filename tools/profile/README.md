# Profiling a kforge kernel build (MV-5243 tools, mi300-9)

The scripts on the GPU pod (`dung-thai-v029-mi300-9:/workspace/kforge-att/`) take the module `.so` that kforge built.
Find it with `python tools/profile/so_of.py <kernel dir>` after `kforge dev compile` (or any dev / loop job) on that dir.
Run them on your own GPU only, and only when `rocm-smi` shows it idle. They run P100k_s20 or P8K_s20 trace cases of
the MV-5181 harness (prefill op `glm53flash_sparse_mla_prefill`).

| What | Command (on the pod: `kubectl exec dung-thai-v029-mi300-9 -- bash -c '...'`) | Output |
|---|---|---|
| L2 counters | `bash /workspace/kforge-att/ctr.sh <tag> <so> <isl 100000/8192> <gpu>` | TCC_REQ / HIT / MISS / EA reads, L2 hit rate |
| Power and clock | `ISL=<isl> bash /workspace/kforge-att/power.sh <so> <gpu> 12` | socket W and mean GFX clock (run back to back) |
| Thread trace | `bash /workspace/kforge-att/att.sh <tag> <so> <gpu>` (P100k_s20) | `/workspace/kforge-att/<tag>/stats_*.csv` |

Local analysis of a thread-trace stats CSV (copy it with `kubectl exec ... cat`):
- `python tools/profile/phases.py stats.csv` — cycles per tile, per instruction class, top stalls.
- `python tools/profile/segments.py stats.csv` — one tile split into MFMA runs and gaps (where the MFMA idles).
- `bash tools/profile/fetch_isa.sh <kernel dir> out.s` then `python tools/profile/isa_seq.py out.s` — the tile loop
  as a letter string (M mfma, R/W LDS read/write, G global load, w waitcnt, B barrier, P v_perm, E exp, n nop).

Reading them: at the 750 W cap a cycle saved only buys ~30 % of a cycle of time; energy (bytes moved, instructions)
is what pays. TCC_REQ must not grow when an output or gather layout changes (MV-5243 pvds1: +50 M requests, 0.93x).
