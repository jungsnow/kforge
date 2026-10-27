import json
import shutil

import pytest

from conftest import REPO
from kforge.node import gpu, hipext, job


@pytest.fixture
def root(tmp_path):
    """A host-side package copy with one op whose evaluator is trivial."""
    shutil.copytree(REPO / "kforge" / "node", tmp_path / "pkg" / "kforge" / "node")
    op = tmp_path / "pkg" / "ops" / "t"
    op.mkdir(parents=True)
    (op / "node_eval.py").write_text(
        "def evaluate(job):\n"
        "    if job.cfg.get('boom'):\n"
        "        raise RuntimeError('boom')\n"
        "    return {'timings': {}, 'seen': (job.cand / 'kernel.cu').read_text()}\n")
    return tmp_path / "pkg"


def make_job(tmp_path, mode="compile", **cfg):
    d = tmp_path / "jobs" / f"j-{mode}"
    (d / "cand").mkdir(parents=True)
    (d / "cand" / "kernel.cu").write_text("// k\n")
    (d / "job.json").write_text(json.dumps({"id": d.name, "mode": mode, "op": "t", "gpu": 3, "cfg": cfg}))
    return d


def test_compile_job_writes_result_with_evaluator_sha(root, tmp_path):
    d = make_job(tmp_path)
    res = job.run(d, root)
    assert res["status"] == "ok" and res["seen"] == "// k\n"
    assert json.loads((d / "result.json").read_text())["evaluator_sha"] == job.evaluator_sha(root, "t")


def test_evaluator_crash_is_an_error_with_traceback(root, tmp_path):
    res = job.run(make_job(tmp_path, boom=True), root)
    assert res["status"] == "error" and "boom" in res["reason"]


def test_gate_refuses_a_busy_gpu(root, tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "state", lambda i: {"busy": 0.9, "vram": 0.5, "source": "test"})
    monkeypatch.setattr(gpu, "lock", lambda i, **kw: __import__("contextlib").nullcontext())
    res = job.run(make_job(tmp_path, mode="explore"), root)
    assert res["status"] == "gpu_busy" and res["gpu"]["before"]["busy"] == 0.9
    assert "seen" not in res


def test_co_tenant_during_the_job_is_contamination(root, tmp_path, monkeypatch):
    states = iter([{"busy": 0.0, "vram": 0.01, "source": "t"}, {"busy": 0.8, "vram": 0.4, "source": "t"}])
    monkeypatch.setattr(gpu, "state", lambda i: next(states))
    monkeypatch.setattr(gpu, "lock", lambda i, **kw: __import__("contextlib").nullcontext())
    assert job.run(make_job(tmp_path, mode="explore"), root)["status"] == "contaminated"


def test_evaluator_sha_tracks_the_op_evaluator(root):
    a = job.evaluator_sha(root, "t")
    (root / "ops" / "t" / "node_eval.py").write_text("def evaluate(job):\n    return {}\n")
    assert job.evaluator_sha(root, "t") != a


def test_flags_allowlist(tmp_path):
    (tmp_path / "flags.txt").write_text("-O2 -mllvm -amdgpu-mfma-vgpr-form=1\n")
    assert hipext.read_flags(tmp_path) == ["-O2", "-mllvm", "-amdgpu-mfma-vgpr-form=1"]
    for bad in ("-ffast-math", "; rm -rf /", "-mllvm -inline-threshold=9", "-mllvm"):
        (tmp_path / "flags.txt").write_text(bad)
        with pytest.raises(ValueError):
            hipext.read_flags(tmp_path)


def test_global_names_and_source_sha(tmp_path):
    src = ("template <int kDepth>\n__global__ __launch_bounds__(256, 1) void prefill_kernel(int* x) {}\n"
           "__global__ void merge(int* y) {}\n")
    assert hipext.global_names(src) == ["merge", "prefill_kernel"]
    f = tmp_path / "kernel.cu"
    f.write_text(src)
    assert hipext.source_sha([f], ["-O3"], "t") != hipext.source_sha([f], ["-O2"], "t")


def test_idle_needs_free_memory_when_asked():
    st = {"busy": 0.0, "vram": 0.83, "free_gb": 33.0}
    assert gpu.idle(st, max_vram=0.95, min_free_gb=30)
    assert not gpu.idle(st, max_vram=0.95, min_free_gb=40)
    assert not gpu.idle(st)


def test_failed_build_reports_the_compiler_error_again(tmp_path, monkeypatch):
    """The job builds twice (prebuild, then evaluate). torch skips the second build of the same sources and fails at
    import, so the compiler's error must come from the first failure, not from the import."""
    import sys
    import types
    calls = []

    def load(**kw):
        calls.append(kw["name"])
        if len(calls) == 1:
            raise RuntimeError("Error building extension:\nkernel.cu:3:1: error: expected ';'")
        raise ImportError("kf_x.so: cannot open shared object file: No such file or directory")

    monkeypatch.setattr(hipext, "_FAILED", {})
    torch = types.ModuleType("torch")
    torch.__version__, torch.version = "2.0", types.SimpleNamespace(hip="7.0")
    cpp = types.ModuleType("torch.utils.cpp_extension")
    cpp.load = load
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.utils", types.ModuleType("torch.utils"))
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", cpp)
    src = tmp_path / "src"
    src.mkdir()
    (src / "kernel.cu").write_text("__global__ void k() {}  // broken in the test's load()\n")
    binding = tmp_path / "binding.cpp"
    binding.write_text("// binding\n")
    first = hipext.build(src, binding, "gfx942", tmp_path / "cache")
    second = hipext.build(src, binding, "gfx942", tmp_path / "cache")
    assert not first.ok and not second.ok
    assert "error: expected ';'" in first.log and second.log == first.log
    assert len(calls) == 1
