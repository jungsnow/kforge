"""Is the GPU free, and hold it while we time. GPUs are shared with other teams: the gate runs at job start, not
minutes before, and a co-tenant that shows up during the job makes the result inconclusive."""
from __future__ import annotations

import fcntl
import json
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

KFD = Path("/sys/class/kfd/kfd/topology/nodes")
DRM = Path("/sys/class/drm")
MAX_VRAM = 0.02
MAX_BUSY = 0.05


def _props(path: Path) -> dict:
    out = {}
    for ln in path.read_text().splitlines():
        k, _, v = ln.partition(" ")
        out[k] = v.strip()
    return out


def _hip_order() -> list:
    """sysfs device dirs in HIP order. HIP enumerates GPUs in KFD node order; rocm-smi / amd-smi use PCI order,
    which differs on some nodes (mi355-b), so map through the KFD unique_id. Where the driver gives a KFD node and
    its DRM card different unique ids (g28, amdgpu 6.16.13), map through the node's DRM render minor instead."""
    drm = {}
    for uid in DRM.glob("card*/device/unique_id"):
        try:
            drm[int(uid.read_text().strip(), 16)] = uid.parent
        except ValueError:
            continue
    nodes = sorted((int(p.name), p) for p in KFD.iterdir() if p.name.isdigit())
    out = []
    for _, p in nodes:
        try:
            pr = _props(p / "properties")
        except OSError:
            continue        # a GPU this container may not open (device cgroup): the HIP runtime does not see it either
        if int(pr.get("simd_count", "0")) > 0:
            dev = drm.get(int(pr.get("unique_id", "-1")))
            minor = pr.get("drm_render_minor", "")
            if dev is None and minor.isdigit() and (DRM / f"renderD{minor}" / "device").exists():
                dev = DRM / f"renderD{minor}" / "device"
            out.append(dev)
    return out


def smi_index(index: int) -> int:
    """amd-smi's number for HIP GPU `index`: amd-smi counts in PCI order, HIP in KFD order (they differ on some
    nodes). Matched through the PCI address of the device's sysfs directory."""
    dev = _hip_order()[index]
    if dev is None:
        raise LookupError(f"no DRM device for HIP GPU {index}")
    bdf = Path(dev).resolve().name
    out = subprocess.run(["amd-smi", "list", "--json"], capture_output=True, text=True, timeout=60).stdout
    for g in json.loads(out):
        if g.get("bdf") == bdf:
            return int(g["gpu"])
    raise LookupError(f"amd-smi lists no GPU at {bdf}")


def _sysfs(index: int) -> dict:
    dev = _hip_order()[index]
    if dev is None:
        raise LookupError(f"no DRM device for HIP GPU {index}")
    samples = []                       # busy % is instantaneous: take the worst of three
    for _ in range(3):
        samples.append(int((dev / "gpu_busy_percent").read_text()))
        time.sleep(0.2)
    busy = max(samples)
    used = int((dev / "mem_info_vram_used").read_text())
    total = int((dev / "mem_info_vram_total").read_text())
    return {"busy": busy / 100, "vram": used / total, "free_gb": (total - used) / 2**30, "source": f"sysfs {dev}"}


def _rocm_smi(index: int) -> dict:
    out = subprocess.run(["rocm-smi", "--showuse", "--showmemuse", "--json"], capture_output=True, text=True,
                         timeout=60).stdout
    card = json.loads(out)[f"card{index}"]
    busy = next(v for k, v in card.items() if "GPU use" in k)
    vram = next(v for k, v in card.items() if "VRAM%" in k or "Memory Allocated" in k)
    return {"busy": float(busy) / 100, "vram": float(vram) / 100,
            "source": f"rocm-smi card{index} (PCI order, may differ from HIP order)"}


def state(index: int) -> dict:
    errors = []
    for probe in (_sysfs,):                 # fail closed: rocm-smi numbers GPUs in PCI order, not HIP order
        try:
            return probe(index)
        except Exception as e:  # noqa: BLE001 - try the next probe, report all if none works
            errors.append(f"{probe.__name__}: {type(e).__name__}: {e}")
    return {"busy": None, "vram": None, "source": "unknown; " + "; ".join(errors)}


def idle(st: dict, max_vram: float = MAX_VRAM, max_busy: float = MAX_BUSY, min_free_gb: float = 0) -> bool:
    """Not computing, and memory to spare. min_free_gb needs sysfs (rocm-smi gives no free bytes)."""
    if st.get("busy") is None or st["busy"] > max_busy or st["vram"] > max_vram:
        return False
    return min_free_gb <= 0 or st.get("free_gb", 0) >= min_free_gb


@contextmanager
def lock(index: int, wait_s: float = 1800, poll_s: float = 5.0):
    """Exclusive use of one GPU among kforge jobs in this container."""
    f = open(f"/tmp/kforge-gpu{index}.lock", "w")
    deadline = time.time() + wait_s
    try:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > deadline:
                    raise TimeoutError(f"GPU {index} lock held by another kforge job for {wait_s:.0f} s")
                time.sleep(poll_s)
        yield
    finally:
        f.close()
