import pytest

from kforge.roofline.predict import RESOURCES, bounds, predict, unit_share
from roofline_util import model, prog

MODEL = model()
LOAD = "global_load_dwordx4 v[2:5], v[6:7], off"
ADD = "v_add_f32 v1, v2, v3"
MFMA = "v_mfma_f32_16x16x32_bf16 v[20:23], v[10:13], v[14:17], 0"


def test_alu_instructions_issue_back_to_back():
    p = predict(*prog([ADD, "v_add_f32 v4, v1, v3"]), MODEL)
    assert p.start[0] == [0, 4] and p.end[0] == [4, 8]


def test_two_waves_on_one_simd_share_issue():
    p = predict(*prog([ADD], waves=[(0, 0), (0, 1)]), MODEL)      # (simd, slot)
    assert p.end[0] == [6] and p.end[1] == [6]


def test_first_load_pays_the_start_up_latency_and_the_wait_ends_at_arrival():
    p = predict(*prog([LOAD, "s_waitcnt vmcnt(0)"], waits={1: [0]}), MODEL)
    assert p.end[0][0] == 4 and p.done[0][0] == 1004 and p.end[0][1] == 1004
    assert p.wait_split[0]["waiting_for_data"] == 996          # 1004 minus the wait's start (4) and its own issue (4)


def test_later_loads_arrive_in_issue_order_one_gap_apart():
    p = predict(*prog([LOAD] * 2 + ["s_waitcnt vmcnt(0)"], waits={2: [0, 1]}), MODEL)
    assert p.done[0][:2] == [1004, 1054] and p.end[0][2] == 1054


def test_a_full_window_stalls_the_next_load_at_issue():
    p = predict(*prog([LOAD] * 3), MODEL)       # window 2
    assert p.start[0][2] == 1004 and p.wait_split[0]["stalled_at_issue"] == 1004 - 8


def test_hot_loads_use_the_hot_latency():
    p = predict(*prog([LOAD], stage="x", mem={"x": "hot"}), MODEL)
    assert p.done[0][0] == 104


def test_scalar_loads_use_the_hot_latency_and_leave_the_first_cold_load_alone():
    p = predict(*prog(["s_load_dwordx2 s[4:5], s[0:1], 0x0", LOAD]), MODEL)
    assert p.done[0] == [104, 1008]


def test_the_byte_rate_limits_a_long_stream():
    p = predict(*prog([LOAD] * 64), MODEL.replace(load_window=64, load_gap_ns=0), share=0.01)
    assert p.done[0][-1] >= 64 * 1024 / (1024 * 0.01)       # 64 KiB at 10.24 bytes per cycle


def test_a_store_occupies_the_stream_with_its_dirty_lines():
    tl, lau = prog(["global_store_dwordx4 v[0:1], v[2:5], off", LOAD])
    p = predict(tl, lau, MODEL.replace(first_load_ns=0), share=0.01)
    assert p.end[0][0] == 4 and p.done[0][1] == 500 + 100       # the store's 5 KiB, then the load's 1 KiB


def test_barrier_waits_for_the_slowest_wave_of_the_group():
    p = predict(*prog([[ADD, "s_barrier"], [ADD] * 10 + ["s_barrier"]], waves=[(0, 0), (1, 0)]), MODEL)
    assert p.end[0][-1] == p.end[1][-1] == 44 and p.wait_split[0]["barrier"] == 36


def test_barriers_of_a_bad_group_are_not_replayed():          # Review Focus 3
    tl, lau = prog([["s_barrier"], [ADD] * 10 + ["s_barrier"]], waves=[(0, 0), (1, 0)])
    tl.bad_groups = [0]
    assert predict(tl, lau, MODEL).end[0][-1] == 4


READ = "ds_read_b128 v[70:73], v41"


def _groups(tl, groups):
    tl.groups = [list(g) for g in groups]
    for g, members in enumerate(groups):
        for i in members:
            tl.waves[i].group = g
    return tl


def test_lds_operations_of_different_workgroups_do_not_wait_for_each_other():
    tl, lau = prog([READ], waves=[(0, 0), (1, 0)])
    p = predict(_groups(tl, [[0], [1]]), lau, MODEL)
    assert p.end == [[4], [4]] and p.done == [[64], [64]]
    assert [s["stalled_at_issue"] for s in p.wait_split] == [0, 0]


def test_lds_operations_of_one_wave_complete_one_latency_apart():
    p = predict(*prog([READ, READ, "s_waitcnt lgkmcnt(0)"], waits={2: [0, 1]}), MODEL)
    assert p.done[0][:2] == [64, 124] and p.end[0] == [4, 8, 124]


def test_lds_latency_grows_with_the_waves_of_the_workgroup_that_use_lds():
    m = MODEL.replace(lds_read=(60, 67, 74))
    p = predict(*prog([READ], waves=[(s, 0) for s in range(4)]), m)       # one workgroup of 4 waves
    assert [d[0] - e[0] for d, e in zip(p.done, p.end)] == [67] * 4
    tl, lau = prog([READ], waves=[(s % 4, s // 4) for s in range(8)])
    p = predict(_groups(tl, [range(8)]), lau, m)                               # a workgroup of 8 waves
    assert [d[0] - e[0] for d, e in zip(p.done, p.end)] == [74] * 8
    tl, lau = prog([[READ], ["v_add_f32 v1, v2, v3"]], waves=[(0, 0), (1, 0)])
    assert predict(tl, lau, m).done[0][0] - 4 == 60     # its partner uses no LDS: one wave uses LDS


def test_a_free_lds_operation_costs_nothing_and_leaves_the_chain_alone():
    p = predict(*prog([READ, READ], stages=["x", None]), MODEL, free=frozenset({"x"}))
    assert p.end[0] == [0, 4] and p.done[0] == [0, 64]


def test_mfma_costs_its_chain_time():
    assert predict(*prog([MFMA] * 2), MODEL).end[0] == [20, 40]


def test_a_free_stage_costs_nothing():
    a = prog([LOAD, "s_waitcnt vmcnt(0)"], waits={1: [0]}, stages=["weights", None])
    assert predict(*a, MODEL, free=frozenset({"weights"})).end[0] == [0, 4]   # the load is free, the wait only issues


def test_waves_start_at_their_offset_in_the_batch():
    p = predict(*prog([ADD], waves=[(0, 0), (1, 0)], begins=[100, 102]), MODEL)
    assert p.start == [[0], [2]]


def test_bounds_are_free_of_dependencies():
    tl, lau = prog([LOAD] * 4 + ["ds_read_b128 v[70:73], v41"] * 2 + [MFMA])
    b = bounds(tl, lau, MODEL, tl.batches[0])
    assert b == {"memory": 4.0, "lds": 120.0, "mfma": 20.0, "issue": 28.0} and tuple(b) == RESOURCES


def test_the_lds_bound_is_the_busiest_wave_at_the_one_wave_latency():
    m = MODEL.replace(lds_read=(60, 67, 74))
    tl, lau = prog([READ, READ])
    assert bounds(tl, lau, m, tl.batches[0])["lds"] == 120.0
    tl, lau = prog([[READ] * 2, [READ] * 3], waves=[(0, 0), (1, 0)])
    assert bounds(tl, lau, m, tl.batches[0])["lds"] == 180.0


def test_bounds_take_the_busiest_simd_and_skip_hot_bytes():
    tl, lau = prog([[ADD] * 3, [ADD], [LOAD]], waves=[(0, 0), (0, 1), (1, 0)], stage="x", mem={"x": "hot"})
    b = bounds(tl, lau, MODEL, tl.batches[0])
    assert b["issue"] == pytest.approx((3 + 1) * 4 * 1.5) and b["memory"] == 0.0


def test_unit_share():
    m = MODEL.replace(chip_bytes_per_us=2048000)
    assert unit_share(m, 1000.0, active_units=256) == pytest.approx(2048 / 256 / 1024)
    assert unit_share(MODEL, 1000.0, active_units=1) == 1.0


def test_freeing_the_consumer_stage_keeps_the_wait_for_data():
    """An s_waitcnt carries the line of the instruction that consumes the data: freeing that stage must not free the
    wait for the load (the wait is charged to the load's stage)."""
    a = prog([LOAD, "s_waitcnt vmcnt(0)", MFMA], waits={1: [0]}, stages=["weights", "mfma", "mfma"])
    assert predict(*a, MODEL, free=frozenset({"mfma"})).end[0] == [4, 1004, 1004]
    assert predict(*a, MODEL, free=frozenset({"weights"})).end[0] == [0, 4, 24]


def test_only_sync_frees_a_barrier():
    tl, lau = prog([["v_add_f32 v1, v2, v3", "s_barrier"], ["v_add_f32 v1, v2, v3"] * 10 + ["s_barrier"]],
                   waves=[(0, 0), (1, 0)])
    tl.waves[0].stages = ["act", "act"]
    assert predict(tl, lau, MODEL, free=frozenset({"act"})).end[0][-1] == 44      # the barrier still waits for wave 1
    p = predict(tl, lau, MODEL, free=frozenset({"sync"}))
    assert p.end[0][-1] == 4 and p.end[1][-1] == 40
