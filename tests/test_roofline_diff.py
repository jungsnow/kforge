import json

import pytest

from kforge.roofline.diff import report
from kforge.roofline.timeline import label
from kforge.roofline.trace import Code, Event, Launch, Wave, WaveId
from roofline_util import model, prog

MODEL = model()
LOAD = "global_load_dwordx4 v[2:5], v[6:7], off"
ADD = "v_add_f32 v1, v2, v3"
LAU_TL = prog([[LOAD, "s_waitcnt vmcnt(0)", ADD], [ADD] * 3], waves=[(0, 0), (1, 0)], waits={1: [0]})
TL, LAU = LAU_TL


def one_wave(texts, times, stages, waits):
    code = [Code(t, 10 + i, "/w/kernel.cu", 4 * i) for i, t in enumerate(texts)]
    w = Wave(WaveId(0, 0, 0, 0), times[0][0], times[-1][0] + times[-1][1],
             [Event(i, s, d, 0, 0, i) for i, (s, d) in enumerate(times)], waits)
    lau = Launch("k2", code, [w], [], 1000.0)
    tl = label(lau, [])
    tl.waves[0].stages = list(stages)
    return lau, tl


CHAIN_LAU, CHAIN_TL = one_wave(
    ["s_load_dwordx2 s[4:5], s[0:1], 0x0", "v_mov_b32 v6, s4", "global_load_dword v2, v[6:7], off",
     "s_waitcnt vmcnt(0)", "v_add_u32 v8, v2, v9", "global_load_dwordx4 v[10:13], v[8:9], off", "s_waitcnt vmcnt(0)",
     "v_mfma_f32_16x16x32_bf16 v[20:23], v[10:13], v[14:17], 0"],
    [(0, 4), (4, 4), (8, 4), (12, 388), (404, 4), (500, 4), (504, 800), (1304, 16)],
    ["args", "args", "routing", "routing", "weights", "weights", "weights", "mfma"], {3: (2,), 6: (5,)})
STORE_LAU, STORE_TL = one_wave([LOAD, "s_waitcnt vmcnt(0)", "global_store_dwordx4 v[0:1], v[2:5], off"],
                               [(0, 4), (4, 400), (404, 4)], ["weights", "weights", "result-store"], {1: (0,)})


def test_gaps_are_exact_differences():
    r = report(LAU, TL, MODEL, 1.0)["roles"][0]
    assert r["structure_loss"] == pytest.approx(r["predicted"] - r["roof"])
    assert r["unexplained"] == pytest.approx(r["empirical"] - r["predicted"])
    assert r["roof"] == max(r["bounds"].values()) and r["binding"] == max(r["bounds"], key=r["bounds"].get)


def test_two_roles_are_reported():
    rep = report(LAU, TL, MODEL, 1.0)
    assert [r["name"] for r in rep["roles"]] == ["A", "B"] and [r["waves"] for r in rep["roles"]] == [1, 1]
    assert rep["waves"] == 2 and rep["kernel"] == "k" and rep["cycles_per_us"] == 1000.0


def test_topdown_and_stage_times_add_up():
    r = report(LAU, TL, MODEL, 1.0)["roles"][0]
    assert sum(r["topdown"].values()) == pytest.approx(r["empirical_wave"])     # mean wave lifetime of the role
    assert sum(s["empirical"] for s in r["stages"]) == pytest.approx(r["empirical_wave"] - r["topdown"]["idle"])


def test_predicted_stage_times_add_up_to_the_predicted_wave():
    r = report(CHAIN_LAU, CHAIN_TL, MODEL, 1.0)["roles"][0]
    assert sum(s["predicted"] for s in r["stages"]) == pytest.approx(r["predicted"])


def test_reorderable_and_chained_split():
    st = {s["name"]: s for s in report(CHAIN_LAU, CHAIN_TL, MODEL, 1.0)["roles"][0]["stages"]}
    assert st["weights"]["reorderable"] == 92 and st["weights"]["chained"] > 0 and st["routing"]["chained"] == 0


def test_if_free_gain_is_the_predicted_saving():
    st = {s["name"]: s for s in report(CHAIN_LAU, CHAIN_TL, MODEL, 1.0)["roles"][0]["stages"]}
    assert st["weights"]["if_free_gain"] > st["mfma"]["if_free_gain"] >= 0


def test_longest_wait_chain_is_reported():
    ch = report(CHAIN_LAU, CHAIN_TL, MODEL, 1.0)["roles"][0]["chains"][0]
    assert [s["text"].split()[0] for s in ch["steps"]] == ["global_load_dwordx4", "v_add_u32", "global_load_dword",
                                                          "v_mov_b32", "s_load_dwordx2"]
    assert ch["wait_cycles"] == 800 and ch["steps"][0]["line"] == 15 and ch["steps"][0]["stage"] == "weights"


def test_first_data_carrying_load_latency_is_reported():
    r = report(CHAIN_LAU, CHAIN_TL, MODEL, 1.0)["roles"][0]
    assert r["first_load"] == {"issue": 8, "arrival": 400, "latency": 392, "waves": 1}


def test_stage_using_a_target_parameter_is_marked():
    st = {s["name"]: s for s in report(STORE_LAU, STORE_TL, MODEL, 1.0)["roles"][0]["stages"]}
    assert st["result-store"]["from_target"] and not st["weights"]["from_target"]


def test_occupancy_comes_from_the_resources():
    r = report(LAU, TL, MODEL, 1.0, resources={"vgpr": 120, "lds": 4096, "waves_per_simd": 4, "limit": "vgpr"})
    assert r["occupancy"] == {"waves_per_simd": 4, "limit": "vgpr", "vgpr": 120, "lds": 4096}


def test_occupancy_limit_is_derived_from_isa_resources():
    r = report(LAU, TL, model().__class__("gfx950", MODEL.params), 1.0,
               resources={"vgpr": 256, "agpr": 0, "lds": 4096, "threads": 256, "waves_per_simd": 2})
    assert r["occupancy"] == {"waves_per_simd": 2, "limit": "vgpr", "vgpr": 256, "lds": 4096}


def test_a_kernel_without_lds_is_limited_by_the_wave_slots_not_by_lds():
    """g28's pure read: 40 VGPRs, no LDS, 8 waves per SIMD. The page said "limited by lds"."""
    r = report(LAU, TL, model().__class__("gfx942", MODEL.params), 1.0,
               resources={"vgpr": 40, "agpr": 0, "lds": 0, "threads": 256, "waves_per_simd": 8})
    assert r["occupancy"]["limit"] == "wave slots"


def test_report_is_plain_json_with_its_parameters():
    rep = report(CHAIN_LAU, CHAIN_TL, MODEL, 1.0)
    assert json.loads(json.dumps(rep)) == rep and rep["occupancy"] is None
    p = {x["name"]: x for x in rep["params"]}
    assert p["simd_share"]["value"] == [1.0, 1.5] and p["dirty_line_factor"]["from_target"]


def test_if_free_ranks_the_memory_stage_above_the_consumer_whose_line_the_wait_carries():
    tl, lau = prog([LOAD, "s_waitcnt vmcnt(0)", "v_mfma_f32_16x16x32_bf16 v[20:23], v[2:5], v[14:17], 0"],
                   waits={1: [0]}, stages=["weights", "mfma", "mfma"])
    st = {s["name"]: s for s in report(lau, tl, MODEL, 1.0)["roles"][0]["stages"]}
    assert st["weights"]["if_free_gain"] > 900 and st["mfma"]["if_free_gain"] == 4      # the MFMA's issue slot


def test_a_roof_above_the_prediction_is_noted_not_hidden():
    """Loads nothing waits for: the replay lets the wave end before the stream has served them. The report keeps the
    numbers (negative structure loss) and says the model is inconsistent for the role."""
    m = MODEL.replace(load_window=64, first_load_ns=0, load_latency_ns=0, load_gap_ns=0)
    tl, lau = prog([LOAD] * 4)
    r = report(lau, tl, m, 0.01)["roles"][0]
    assert r["roof"] == pytest.approx(400) and r["predicted"] == 16 and r["structure_loss"] == pytest.approx(-384)
    assert "roof above predicted: the model is inconsistent for this role" in r["notes"]
    assert report(LAU, TL, MODEL, 1.0)["roles"][0]["notes"] == []


def test_a_launch_that_beats_a_bound_of_the_model_is_named():
    """MI355X, kx1 at 64 tokens: 128 us measured against a memory bound of 156 us. A bound is the least time the
    model allows, so the measurement shows the model is wrong there, and the page must say so."""
    tl, lau = prog([LOAD] * 64, waits=None)
    slow = MODEL.replace(unit_bytes_per_us=1024)                        # 64 KiB at 1 KiB/us: far above the trace
    notes = report(lau, tl, slow, 1.0)["roles"][0]["notes"]
    assert any("beat the model's memory bound" in n for n in notes)
    assert not any("beat the model" in n for n in report(lau, tl, MODEL.replace(unit_bytes_per_us=10 ** 9), 1.0)["roles"][0]["notes"])
