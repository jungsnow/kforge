"""Node entry points. The package root (kforge/ + ops/) is two levels above this file.

  python -m kforge.node run <job_dir>     evaluate one job, write <job_dir>/result.json
  python -m kforge.node gpu <index>       print the GPU's busy / VRAM state
  python -m kforge.node sha <op>          print the evaluator hash for an op
"""
import json
import sys
from pathlib import Path

from . import gpu, job

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list) -> int:
    if len(argv) != 2 or argv[0] not in ("run", "gpu", "sha"):
        print(__doc__, file=sys.stderr)
        return 2
    cmd, arg = argv
    if cmd == "run":
        print(json.dumps({"status": job.run(Path(arg), ROOT)["status"]}))
    elif cmd == "gpu":
        print(json.dumps(gpu.state(int(arg))))
    else:
        print(job.evaluator_sha(ROOT, arg))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
