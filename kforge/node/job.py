"""One evaluation job on the GPU host: gate, lock, run the op's node_eval.py, write result.json.

The evaluator is the set of files `evaluator_sha` hashes. The Mac computes the same hash and rejects any result
from a different evaluator, so a pod that was not re-synced after a change cannot produce a verdict.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import time
import traceback
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from . import gpu

GPU_MODES = ("quick", "bench", "explore", "confirm", "noise", "bakeoff", "counters", "power", "trace",
             "roofline")
LOCK_WAIT_S = {"quick": 420, "bench": 420,        # an agent's own jobs give up sooner than the run's evaluations
               "counters": 420, "power": 420, "trace": 420, "roofline": 900}
RESERVED = ("job", "mode", "evaluator_sha", "started", "finished", "gpu")


def evaluator_files(root: Path, op: str) -> list:
    root = Path(root)
    files = sorted(p for p in (root / "kforge" / "node").rglob("*.py") if "__pycache__" not in p.parts)
    files += sorted((root / "ops" / op).glob("node_*.py")) + sorted((root / "ops" / op).glob("binding.*"))
    return files


def harness_sha(cfg: dict) -> str | None:
    """Hash of the op's external harness sources (cfg["optests"]): its edits change the clock or the reference."""
    d = Path(cfg.get("optests", ""))
    if not cfg.get("optests") or not d.exists():
        return None
    h = hashlib.sha256()
    for p in sorted(list(d.glob("common/*.py")) + list(d.glob("ops/*.py"))):
        h.update(p.relative_to(d).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def prune(root: Path, keep: int) -> None:
    """Keep the newest `keep` entries of a directory (old job dirs, old builds)."""
    if not root.exists():
        return
    entries = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in entries[keep:]:
        shutil.rmtree(p, ignore_errors=True)


def evaluator_sha(root: Path, op: str) -> str:
    h = hashlib.sha256()
    for p in evaluator_files(root, op):
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:16]


@dataclass
class Job:
    id: str
    mode: str
    op: str
    arch: str
    root: Path                       # package root on this host: kforge/ and ops/
    dir: Path                        # job directory: job.json, cand/, inc/, result.json
    cache: Path                      # build cache shared by jobs on this host
    gpu: int = 0
    cases: list = field(default_factory=list)
    repeats: int = 1
    cfg: dict = field(default_factory=dict)       # op [node] + host per-op settings
    confirm: dict = field(default_factory=dict)   # hidden settings, confirm mode only
    extra: dict = field(default_factory=dict)     # mode-specific inputs (the bake-off's vendor list)
    op_arch: str = ""                # the op's own arch; `arch` is the host's when the host sets one
    machine: str = ""                # the host's machine model (knowledge/machines/<machine>.toml), if it names one

    @property
    def cand(self) -> Path:
        return self.dir / "cand"

    @property
    def inc(self) -> Path:
        return self.dir / "inc"

    @property
    def work(self) -> Path:
        w = self.dir / "work"
        w.mkdir(exist_ok=True)
        return w

    def log(self, msg: str) -> None:
        with open(self.dir / "node.log", "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _load_node_eval(root: Path, op: str):
    path = Path(root) / "ops" / op / "node_eval.py"
    spec = importlib.util.spec_from_file_location(f"kforge_node_eval_{op}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(job_dir: Path, res: dict) -> dict:
    res["finished"] = _now()
    tmp = job_dir / "result.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, default=str))
    os.replace(tmp, job_dir / "result.json")
    return res


def run(job_dir: Path, root: Path) -> dict:
    job_dir, root = Path(job_dir), Path(root)
    spec = json.loads((job_dir / "job.json").read_text())
    job = Job(id=spec["id"], mode=spec["mode"], op=spec["op"], arch=spec.get("arch", "gfx942"), root=root,
              dir=job_dir, cache=Path(spec.get("cache") or root.parent / "cache"), gpu=int(spec.get("gpu", 0)),
              cases=spec.get("cases", []), repeats=int(spec.get("repeats", 1)), cfg=spec.get("cfg", {}),
              confirm=spec.get("confirm", {}), extra=spec.get("extra", {}),
              op_arch=spec.get("op_arch") or spec.get("arch", "gfx942"), machine=spec.get("machine", ""))
    res = {"job": job.id, "mode": job.mode, "evaluator_sha": evaluator_sha(root, job.op),
           "harness_sha": harness_sha(job.cfg), "status": "error", "started": _now()}
    gpu_mode = job.mode in GPU_MODES
    gate = spec.get("gate", True) and gpu_mode          # the idle checks; the lock is taken by every GPU mode
    try:
        mod = _load_node_eval(root, job.op)
        if hasattr(mod, "prebuild"):
            mod.prebuild(job)                    # CPU work: done before the GPU lock is taken
        # Lock first: our own jobs queue on the lock, so the idle check below only ever sees other tenants.
        with gpu.lock(job.gpu, wait_s=LOCK_WAIT_S.get(job.mode, 1800)) if gpu_mode else nullcontext():
            limits = {"max_vram": float(spec.get("max_vram", gpu.MAX_VRAM)),
                      "max_busy": float(spec.get("max_busy", gpu.MAX_BUSY)),
                      "min_free_gb": float(spec.get("min_free_gb", 0))}
            if gate:
                before = gpu.state(job.gpu)
                res["gpu"] = {"before": before, "limits": limits}
                if not gpu.idle(before, **limits):
                    res.update(status="gpu_busy", reason=f"GPU {job.gpu} is not idle at job start: {before}")
                    return _write(job_dir, res)
            out = mod.evaluate(job)
            res.update({k: v for k, v in out.items() if k not in RESERVED})
            res["status"] = out.get("status", "ok")
            prof = out.get("profile")
            if isinstance(prof, dict) and prof.get("artifacts"):     # files in the job dir the Mac fetches
                res["artifacts"] = [str(a) for a in prof["artifacts"]]
            if gate:
                after = gpu.state(job.gpu)
                res["gpu"]["after"] = after
                if res["status"] == "ok" and not gpu.idle(after, **limits):
                    res.update(status="contaminated", reason=f"GPU {job.gpu} was busy right after the job: {after}")
    except TimeoutError as e:
        res.update(status="gpu_busy", reason=str(e))
    except Exception:  # noqa: BLE001 - any evaluator crash is an inconclusive result, with its traceback
        res.update(status="error", reason=traceback.format_exc()[-4000:])
    out = _write(job_dir, res)
    prune(job_dir.parent, keep=300)
    prune(job.cache, keep=400)
    return out
