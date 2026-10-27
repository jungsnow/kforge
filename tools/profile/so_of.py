"""Print the GPU-host path of the module .so that kforge last built for a kernel directory: from its eval results,
or, for a directory inside ops/ (whose dev results go to dev/<op>/eval), from the dev ledgers.

usage: python tools/profile/so_of.py <kernel dir>
"""
import glob
import json
import os
import sys

d = os.path.abspath(sys.argv[1])
files = glob.glob(os.path.join(d, "eval", "*", "result.json"))
repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for ledger in glob.glob(os.path.join(repo, "dev", "*", "ledger.jsonl")):
    for line in open(ledger):
        row = json.loads(line)
        if row.get("cand") == d and row.get("out"):
            files.append(os.path.join(row["out"], "result.json"))
for f in sorted((f for f in files if os.path.exists(f)), key=os.path.getmtime, reverse=True):
    so = json.load(open(f)).get("build", {}).get("cand", {}).get("so")
    if so:
        print(so)
        break
else:
    sys.exit(f"no build with a .so for {d} (run `kforge dev compile` on it first)")
