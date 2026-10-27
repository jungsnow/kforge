import sys
lines = open(sys.argv[1]).read().splitlines()
def cls(l):
    m = l.strip().split()[0] if l.strip() else ""
    for p, c in (("v_mfma","M"),("ds_read","R"),("ds_write","W"),("s_waitcnt","w"),("global_load","G"),("s_barrier","B"),("v_exp","E"),("v_perm","P"),("s_nop","n"),("v_accvgpr","a"),("s_cbranch","b"),("s_branch","b")):
        if m.startswith(p): return c
    if m.startswith("v_"): return "v"
    if m.startswith("s_"): return "s"
    if m.endswith(":"): return "|"
    return ""
seq = "".join(cls(l) for l in lines)
bs = [i for i, ch in enumerate(seq) if ch == "B"]
for a, b in zip(bs[1:4], bs[2:5]):
    print(seq[a+1:b+1]); print()
