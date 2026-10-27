"""Print the GPU-host path of the module .so that kforge last built for a kernel directory (from its eval results).

usage: python tools/profile/so_of.py <kernel dir>
"""
import glob
import json
import os
import sys

files = sorted(glob.glob(os.path.join(sys.argv[1], "eval", "*", "result.json")), key=os.path.getmtime)
for f in reversed(files):
    so = json.load(open(f)).get("build", {}).get("cand", {}).get("so")
    if so:
        print(so)
        break
else:
    sys.exit(f"no build with a .so under {sys.argv[1]}/eval (run `kforge dev compile` first)")
