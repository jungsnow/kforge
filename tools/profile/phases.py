"""Per-iteration timeline of a thread-trace stats CSV: cycles between barriers, MFMA busy share, top stalls."""
import csv, collections, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if not r["Instruction"].startswith(";")]
hits = collections.Counter(int(r["Hitcount"]) for r in rows)
print("hit counts:", hits.most_common(6))
H = int(sys.argv[2]) if len(sys.argv) > 2 else max(h for h, c in hits.items() if c > 50 and h > 300)
body = [r for r in rows if int(r["Hitcount"]) >= H * 0.9]
print(f"body: {len(body)} insts at ~{H} hits")
def cls(ins):
    m = ins.split()[0]
    for p, c in (("v_mfma","M"),("ds_read","R"),("ds_write","W"),("s_waitcnt","w"),("global_load","G"),("s_barrier","B"),("v_exp","E"),("v_perm","P"),("s_nop","n")):
        if m.startswith(p): return c
    return "v" if m.startswith("v_") else "s"
lat = [int(r["Latency"]) / int(r["Hitcount"]) for r in body]
st = [int(r["Stall"]) / int(r["Hitcount"]) for r in body]
seq = [cls(r["Instruction"]) for r in body]
tot = sum(lat)
n_m = seq.count("M")
print(f"cycles per body pass {tot:.0f}; MFMAs {n_m}; tiles per pass ~{n_m/64:.1f}; cycles per tile {tot/(n_m/64):.0f}")
by = collections.defaultdict(lambda: [0, 0.0, 0.0])
for c, l, s in zip(seq, lat, st):
    by[c][0] += 1; by[c][1] += l; by[c][2] += s
for c, (n, l, s) in sorted(by.items(), key=lambda kv: -kv[1][1]):
    print(f"  {c}: n={n:4d} cycles={l:8.0f} ({100*l/tot:4.1f}%) stall={s:8.0f}")
print("top stalls:")
for r, l, s in sorted(zip(body, lat, st), key=lambda x: -x[2])[:25]:
    print(f"  {int(r['Vaddr']):6d} lat={l:6.1f} st={s:6.1f}  {r['Instruction'][:90]}")
