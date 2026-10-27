"""Cycles per segment of one tile (barrier to barrier) in a thread-trace stats CSV of the kforge MV-5243 kernel.
Segments: post-barrier (to the first MFMA), each run of MFMA-dominated code, softmax, loads, etc., printed as
(start_vaddr, n_insts, cycles, class histogram)."""
import csv, collections, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if not r["Instruction"].startswith(";")]
H = max(int(r["Hitcount"]) for r in rows)
body = [r for r in rows if int(r["Hitcount"]) >= H * 0.9]
def cls(ins):
    m = ins.split()[0]
    for p, c in (("v_mfma","M"),("ds_read","R"),("ds_write","W"),("s_waitcnt","w"),("global_load","G"),("s_barrier","B"),("v_exp","E"),("v_perm","P"),("s_nop","n")):
        if m.startswith(p): return c
    return "v" if m.startswith("v_") else "s"
lat = [int(r["Latency"]) / int(r["Hitcount"]) for r in body]
seq = [cls(r["Instruction"]) for r in body]
bars = [i for i, c in enumerate(seq) if c == "B"]
a, b = bars[0], bars[1]          # one tile: from a barrier to the next
seg_start, cur, out = a, None, []
def kind(c):
    return "mfma" if c in "MP" else ("load" if c == "G" else ("lds" if c in "RW" else "other"))
# coarse segmentation: split where an MFMA run starts or ends (runs allow interleaved R/W/P/w)
i = a
while i < b:
    j = i
    if seq[i] == "M":
        while j < b and seq[j] in "MPRWwn":
            j += 1
        while j > i and seq[j - 1] != "M":
            j -= 1
        name = "mfma-run"
    else:
        while j < b and seq[j] != "M":
            j += 1
        name = "gap"
    cyc = sum(lat[i:j])
    hist = collections.Counter(seq[i:j])
    out.append((name, int(body[i]["Vaddr"]), j - i, cyc, "".join(f"{k}{v}" for k, v in sorted(hist.items()))))
    i = j
tot = sum(o[3] for o in out)
print(f"tile cycles {tot:.0f}")
for o in out:
    print(f"  {o[0]:9s} @{o[1]:6d} n={o[2]:3d} cycles={o[3]:7.0f} {o[4]}")
