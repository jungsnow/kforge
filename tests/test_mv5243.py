import importlib.util

import pytest

from conftest import REPO
from kforge.config import load_op
from kforge.node import hipext


@pytest.fixture(scope="module")
def ne():
    spec = importlib.util.spec_from_file_location("mv5243_node_eval", REPO / "ops" / "mv5243" / "node_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CFG = {"prod": "vllm_ragged_kernel", "measured_hbm_tbps": 4.06, "measured_bf16_tflops": 614.0,
       "spec_bf16_tflops": 1307.4}
TARGETS = ["P8K_s2[0-4]", "P100k_s2[0-4]"]


def row(case, cand, us, status="ok", hd=2e-6, names=("_ZN12_GLOBAL__N_125sparse_mla_prefill_kernelILi2EEEvPKtS2_",)):
    return {"kind": "time", "case": case, "candidate": cand, "status": status, "us": us, "head_cos_diff_max": hd,
            "kernel_names": list(names), "flops_model": 4.4e12, "bytes_model": 36.6e9, "notes": "err_ratio 0.3"}


def test_op_and_checkpoint_load():
    op = load_op(REPO, "mv5243")
    assert op.target_cases == ("P8K_s2[0-4]", "P100k_s2[0-4]") and op.gates.max_head_cos_diff == 1e-5
    assert hipext.read_flags(op.start) == ["-mllvm", "-amdgpu-mfma-vgpr-form=1"]
    assert hipext.global_names((op.start / "kernel.cu").read_text()) == ["sparse_mla_prefill_kernel"]


def test_harness_argv(ne):
    assert ne.harness_argv("time", "trace", [8192, 100000], "P8K_s2[0-4]", ["kf_cand", "kf_inc"], False) == [
        "--mode", "time", "--phase", "prefill", "--window", "trace", "--isl", "8192", "100000",
        "--cases", "P8K_s2[0-4]", "--candidates", "kf_cand,kf_inc", "--no-check"]


def test_floors(ne):
    floor, sol = ne.floors(row("P100k_s20", "kf_cand", 15100.0), CFG)
    assert floor == pytest.approx(3365.4, rel=1e-3)          # FLOPs at the spec MFMA rate
    assert sol == pytest.approx(9014.8, rel=1e-3)            # useful bytes at measured HBM


def test_identity(ne):
    ok = [row("A", "kf_cand", 1.0, names=("void (anonymous namespace)::sparse_mla_prefill_kernel<2>(...)",
                                          "__amd_rocclr_fillBufferAligned"))]
    assert ne.identity(ok, ["sparse_mla_prefill_kernel"])["ok"]
    bad = [row("A", "kf_cand", 1.0, names=("void at::native::vectorized_elementwise_kernel<...>",))]
    assert not ne.identity(bad, ["sparse_mla_prefill_kernel"])["ok"]
    assert ne.identity([row("A", "vllm_ragged_kernel", 1.0, names=("_sparse_attn",))], ["k"])["ok"]
    # A plain (non-template) kernel's demangled name has no return type (attempt 0004 of mv5243-a was rejected so).
    plain = "(anonymous namespace)::sparse_mla_prefill_kernel(unsigned short const*, unsigned int, float)"
    assert ne.launched_base(plain) == "sparse_mla_prefill_kernel"
    assert ne.identity([row("A", "kf_cand", 1.0, names=(plain,))], ["sparse_mla_prefill_kernel"])["ok"]
    assert ne.launched_base("void (anonymous namespace)::k<(anonymous namespace)::Cfg<2>>(int) [clone .kd]") == "k"
    assert ne.launched_base("void ns::k<2, 8>(float*)") == "k"


def test_merge_runs_targets_and_checks(ne):
    timings, checks = {}, []
    r0 = [row("P8K_s20", "kf_cand", 13000.0), row("P8K_s20", "kf_inc", 13600.0),
          row("P8K_s20", "vllm_ragged_kernel", 44900.0), row("P8K_s0", "kf_cand", 9000.0),
          row("P8K_s0", "kf_inc", 9100.0)]
    assert ne.merge(r0, 0, "visible", TARGETS, CFG, timings, checks) == ""
    assert timings["P8K_s20"]["target"] and not timings["P8K_s0"]["target"]
    assert timings["P8K_s20"]["runs"] == [{"cand_us": 13000.0, "inc_us": 13600.0, "prod_us": 44900.0}]
    assert [c["case"] for c in checks] == ["P8K_s0", "P8K_s20"] and all(c["passed"] for c in checks)
    assert checks[0]["inc_head_cos_diff_max"] == 2e-6

    r1 = [row("P8K_s20", "kf_inc", 13500.0), row("P8K_s20", "kf_cand", 13100.0)]
    ne.merge(r1, 1, "visible", TARGETS, CFG, timings, checks)
    assert len(timings["P8K_s20"]["runs"]) == 2 and len(checks) == 2

    hidden = [row("P8K_s20", "kf_cand", 1.0), row("P8K_s20", "kf_inc", 1.0)]
    ne.merge(hidden, 0, "hidden", TARGETS, CFG, timings, checks)
    assert len(timings["P8K_s20"]["runs"]) == 2               # a sweep step that is also a trace step stays visible


def test_merge_blames_the_right_side(ne):
    timings, checks = {}, []
    err = ne.merge([row("P8K_s20", "kf_cand", 1.0), row("P8K_s20", "kf_inc", None, status="error")], 0, "visible",
                   TARGETS, CFG, timings, checks)
    assert "incumbent error" in err
    timings, checks = {}, []
    ne.merge([row("P8K_s20", "kf_cand", 1.0, status="fail_check"), row("P8K_s20", "kf_inc", 1.0)], 0, "visible",
             TARGETS, CFG, timings, checks)
    assert checks == [{"case": "P8K_s20", "set": "visible", "passed": False, "head_cos_diff_max": 2e-6,
                       "inc_head_cos_diff_max": 2e-6, "note": "fail_check: err_ratio 0.3"}]
    assert timings == {}
