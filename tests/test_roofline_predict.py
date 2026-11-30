import math

import pytest

from kforge.roofline.predict import (RESOURCES, Costs, bounds, first_share, group_bytes, predict, stream_shares,
                                     unit_share)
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


def test_hot_loads_after_the_first_use_the_hot_latency():
    p = predict(*prog([LOAD, LOAD], stages=[None, "x"], mem={"x": "hot"}), MODEL.replace(first_load_ns=0))
    assert p.done[0] == [4, 108]                    # the second vector load is hot: end 8 + hot_load 100


def test_the_first_vector_load_pays_the_start_up_latency_whatever_it_reads():
    """HEADROOM.md section 3: the first data-carrying load of a kernel takes about 1.0 us, whatever it reads."""
    p = predict(*prog([LOAD, "s_waitcnt vmcnt(0)", LOAD], waits={1: [0]}, stages=["x", None, None],
                      mem={"x": "hot"}), MODEL)
    assert p.done[0][0] == 4 + 1000 and p.done[0][2] == 1008 + 200      # then a cold load at load_latency


def test_a_load_held_by_a_full_window_does_not_take_the_stream_ahead_of_time():
    """Wave A's second load waits for its first (window 1); wave B issues its load in between and must be served
    first."""
    m = MODEL.replace(load_window=1, first_load_ns=0, load_latency_ns=0, load_gap_ns=0)
    p = predict(*prog([[LOAD, LOAD], [ADD] * 12 + [LOAD]], waves=[(0, 0), (1, 0)]), m, share=0.01)
    assert p.done[0][0] == 100 and p.done[1][-1] == 200 and p.done[0][1] == 300
    assert p.start[0][1] == 100 and p.wait_split[0]["stalled_at_issue"] == 100 - 4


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


def test_lds_operations_of_one_wave_are_in_flight_together():
    """MI355X traces, 2026-11-25: an LDS read is back 48 to 72 cycles after its own issue, also when the wave issued
    another one just before. One latency apart (the rule until then) made 1920 reads of a wave cost 115,000 cycles."""
    p = predict(*prog([READ, READ, "s_waitcnt lgkmcnt(0)"], waits={2: [0, 1]}), MODEL)
    assert p.done[0][:2] == [64, 68] and p.end[0] == [4, 8, 68]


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


def test_an_mfma_takes_one_issue_slot_and_its_unit_runs_one_at_a_time():
    """MI355X traces, 2026-11-25: 91 to 100 % of the MFMA events last 4 cycles, the wave goes on while the MFMA runs.
    The model had charged every MFMA its full time (20 here) and was 36 us too slow on a 128 us kernel."""
    p = predict(*prog([MFMA] * 2), MODEL)
    assert p.end[0] == [4, 24] and p.done[0] == [20, 40]            # the second starts when the unit is free


def test_the_wave_goes_on_while_an_mfma_runs():
    assert predict(*prog([MFMA, ADD, ADD]), MODEL).end[0] == [4, 8, 12]


def test_a_reader_of_an_mfma_result_waits_for_it():
    p = predict(*prog([MFMA, "v_add_f32 v1, v20, v3", ADD]), MODEL)
    assert p.start[0][1] == 20 and p.end[0] == [4, 24, 28]


def test_a_chained_mfma_waits_for_the_accumulator():
    acc = "v_mfma_f32_16x16x32_bf16 v[20:23], v[10:13], v[14:17], v[20:23]"
    assert predict(*prog([acc, ADD, acc]), MODEL).end[0] == [4, 8, 24]


def test_two_waves_on_one_simd_share_its_mfma_unit():
    p = predict(*prog([MFMA], waves=[(0, 0), (0, 1)]), MODEL)        # f = 1.5 for two slots on the SIMD
    assert sorted(e[0] for e in p.end) == [6, 26]
    p = predict(*prog([MFMA], waves=[(0, 0), (1, 0)]), MODEL)        # two SIMDs: two units
    assert [e[0] for e in p.end] == [4, 4]


def test_a_free_stage_costs_nothing():
    a = prog([LOAD, "s_waitcnt vmcnt(0)"], waits={1: [0]}, stages=["weights", None])
    assert predict(*a, MODEL, free=frozenset({"weights"})).end[0] == [0, 4]   # the load is free, the wait only issues


def test_waves_start_at_their_offset_in_the_batch():
    p = predict(*prog([ADD], waves=[(0, 0), (1, 0)], begins=[100, 102]), MODEL)
    assert p.start == [[0], [2]]


def test_bounds_are_free_of_dependencies():
    tl, lau = prog([LOAD] * 4 + ["ds_read_b128 v[70:73], v41"] * 2 + [MFMA])
    b = bounds(tl, lau, MODEL, tl.batches[0])
    assert b == {"memory": 4.0, "lds": 68.0, "mfma": 4.0, "issue": 28.0} and tuple(b) == RESOURCES


def test_the_lds_bound_is_the_busiest_wave_issued_in_a_row_plus_one_latency():
    m = MODEL.replace(lds_read=(60, 67, 74))
    tl, lau = prog([READ, READ])
    assert bounds(tl, lau, m, tl.batches[0])["lds"] == 2 * 4 + 60.0       # issued one after another, the last one back
    tl, lau = prog([[READ] * 2, [READ] * 3], waves=[(0, 0), (1, 0)])
    assert bounds(tl, lau, m, tl.batches[0])["lds"] == 3 * 4 + 60.0


def test_the_issue_bound_is_per_wave_the_mfma_bound_per_simd_and_hot_bytes_are_skipped():
    """The replay slows every wave of a shared SIMD by f and runs them side by side: the issue bound is the busiest
    wave, not the sum over the SIMD (which would count the sharing twice). The SIMD has one MFMA unit: its bound is
    one MFMA time between two starts, over all the waves of the SIMD."""
    tl, lau = prog([[ADD] * 3, [ADD], [LOAD]], waves=[(0, 0), (0, 1), (1, 0)], stage="x", mem={"x": "hot"})
    b = bounds(tl, lau, MODEL, tl.batches[0])
    assert b["issue"] == pytest.approx(3 * 4 * 1.5) and b["memory"] == 0.0
    tl, lau = prog([[MFMA] * 2, [MFMA] * 3], waves=[(0, 0), (0, 1)])
    b = bounds(tl, lau, MODEL, tl.batches[0])
    assert b["mfma"] == pytest.approx(4 * 20 + 4 * 1.5) and b["issue"] == pytest.approx(3 * 4 * 1.5)


STORE = "global_store_dwordx4 v[0:1], v[2:5], off"


def test_a_store_is_done_when_the_stream_has_served_it_and_the_wave_drains_it():
    p = predict(*prog([STORE, ADD]), MODEL, share=0.01)               # 1 KiB x 5 at 10.24 bytes per cycle
    assert p.end[0] == [4, 500] and p.done[0][0] == 500
    p = predict(*prog([STORE, "s_waitcnt vmcnt(0)", ADD], waits={1: [0]}), MODEL, share=0.01)
    assert p.end[0] == [4, 500, 504]


def test_a_free_store_costs_nothing_and_leaves_the_stream_alone():
    tl, lau = prog([STORE, LOAD, "s_waitcnt vmcnt(0)"], waits={2: [1]}, stages=["x", None, None])
    p = predict(tl, lau, MODEL.replace(first_load_ns=0), share=0.01, free=frozenset({"x"}))
    assert p.end[0][0] == 0 and p.done[0][1] == 100


def _span(p, batch):
    return max(p.end[i][-1] for i in batch) - min(p.start[i][0] for i in batch)


BARRIER_MIX = [[LOAD, "s_waitcnt vmcnt(0)", ADD, "s_barrier", READ, "s_waitcnt lgkmcnt(0)", MFMA, STORE, "s_endpgm"],
               [ADD] * 6 + ["s_barrier", READ, READ, "s_waitcnt lgkmcnt(0)", MFMA, MFMA, "s_endpgm"]]


@pytest.mark.parametrize("texts, waves, waits", [
    ([ADD] * 5, [(0, 0)], None),                                                            # alu only
    ([LOAD] * 3 + ["s_waitcnt vmcnt(0)", ADD], [(0, 0)], {3: [0, 1, 2]}),                   # loads with waits
    ([LOAD] * 3 + ["s_waitcnt vmcnt(0)", ADD], [(0, 0), (0, 1), (1, 0), (1, 1)], {3: [0, 1, 2]}),   # 4 waves, 2 SIMDs
    ([READ] * 3 + ["s_waitcnt lgkmcnt(0)", ADD], [(0, 0), (1, 0)], {3: [0, 1, 2]}),         # LDS reads with waits
    ([MFMA] * 4, [(0, 0), (0, 1)], None),                                                   # MFMA, one SIMD
    ([ADD, ADD, STORE, STORE], [(0, 0), (1, 0)], None),                                     # stores at the end
    (BARRIER_MIX, [(0, 0), (1, 0)], {1: [0], 5: [4], 9: [7, 8]})])                          # a mix with a barrier
@pytest.mark.parametrize("share", [1.0, 0.01])
def test_no_single_resource_bound_exceeds_the_replay(texts, waves, waits, share):
    tl, lau = prog(texts, waves=waves, waits=waits)
    p = predict(tl, lau, MODEL, share)
    for batch in tl.batches:
        assert max(bounds(tl, lau, MODEL, batch, share).values()) <= _span(p, batch) + 1


def test_waves_that_follow_each_other_in_a_slot_follow_each_other_in_the_replay():
    """X then Y in one slot (Y began 10 cycles after X ended in the trace); Z in another slot overlaps both."""
    tl, lau = prog([[ADD] * 2, [ADD] * 2, [ADD] * 40], waves=[(0, 0), (0, 0), (1, 0)], begins=[0, 110, 0])
    lau.waves[0].end = 100                            # X ran longer on the hardware than the model says
    assert len(tl.batches) == 1 and sorted(tl.batches[0]) == [0, 1, 2]
    p = predict(tl, lau, MODEL)
    assert p.end[0] == [4, 8] and p.start[1][0] == 8 + 10


def test_the_simd_share_counts_slots_not_waves():
    m = MODEL.replace(simd_share=(1.0, 1.5, 2.0, 3.0))
    tl, lau = prog([[ADD], [ADD], [ADD], [ADD], [ADD] * 40], waves=[(0, 0), (0, 1), (0, 0), (0, 1), (1, 0)],
                   begins=[0, 0, 20, 20, 0])
    p = predict(tl, lau, m)
    assert [e[0] for e in p.end[:4]] == [6, 6, 6 + 16 + 6, 6 + 16 + 6]    # f for 2 slots; recorded gap 20 - 4 = 16


# -- the chip's stream is split over the units that are still streaming (g28, 2026-11-25) -----------------------------
SHARED = model(unit_bytes_per_us=102400, chip_bytes_per_us=5570000)


def test_no_more_workgroups_than_units_gives_one_share():
    assert stream_shares(SHARED, 256, 304, 1000.0) == pytest.approx(5570000 / 256 / 102400)
    assert stream_shares(SHARED, 8, 304, 1000.0) == 1.0                    # a unit never gets more than its own rate
    assert stream_shares(SHARED, 608, 304, 1000.0) == pytest.approx(5570000 / 304 / 102400)   # two on every unit


def test_more_workgroups_than_units_gives_two_phases():
    """512 workgroups on 304 units: 96 units hold one and finish first, the 208 with two then share the stream."""
    s = stream_shares(SHARED, 512, 304, 405504.0)
    assert s == [(405504.0, pytest.approx(5570000 / 304 / 102400)), (math.inf, pytest.approx(5570000 / 208 / 102400))]
    assert first_share(s) == pytest.approx(5570000 / 304 / 102400) and first_share(0.25) == 0.25
    q7 = stream_shares(SHARED, 2048, 304, 1000.0)                         # 6 on 80 units, 7 on 224
    assert q7[0][0] == 6000.0 and q7[1][1] == pytest.approx(5570000 / 224 / 102400)


def test_the_stream_follows_the_phases():
    _, lau = prog([LOAD])
    cs = Costs(lau, MODEL, [(2048.0, 0.5), (math.inf, 1.0)])               # 1024 bytes per cycle at share 1
    assert cs.stream(0.0, 1024.0) == pytest.approx(2.0) and cs.stream(2048.0, 1024.0) == pytest.approx(1.0)
    assert cs.stream(1024.0, 2048.0) == pytest.approx(2.0 + 1.0)          # crosses the limit
    assert cs.stream(0.0, 0.0) == 0.0
    with pytest.raises(ValueError, match="unlimited"):
        Costs(lau, MODEL, [(2048.0, 0.5)])


def test_a_unit_with_one_workgroup_more_speeds_up_when_the_others_finish():
    m = MODEL.replace(load_window=64, load_gap_ns=0, first_load_ns=0, load_latency_ns=0)
    tl, lau = prog([LOAD] * 32, waves=[(s % 4, s // 4) for s in range(8)])          # two workgroups, 64 KiB
    per_group = group_bytes(tl, lau, m)
    assert per_group == 32 * 1024 * 4 and len(tl.groups) == 2
    fixed = predict(tl, lau, m, 0.01)
    phased = predict(tl, lau, m, [(per_group, 0.01), (math.inf, 0.02)])
    end = lambda p: max(d[-1] for d in p.done)
    assert end(phased) == pytest.approx(end(fixed) * 0.75, rel=0.02)       # the second half at twice the rate
    for batch in tl.batches:                                               # the bound follows the same phases
        b = bounds(tl, lau, m, batch, [(per_group, 0.01), (math.inf, 0.02)])
        assert b["memory"] == pytest.approx(per_group / 10.24 + per_group / 20.48)
        assert max(b.values()) <= end(phased) + 1


# -- start-up (2026-11-30): the pipe, the wave's first instruction, the kernel arguments -------------------------------
def test_loads_issued_together_arrive_one_latency_in_and_then_at_the_stream_rate():
    """Four waves of one unit issue a load at once. The trace shows the first arrival one latency after the issue and
    the next ones at the stream rate; serving the stream from the issue returned all four together at the latency."""
    p = predict(*prog([LOAD], waves=[(s, 0) for s in range(4)]), MODEL, share=0.01)      # 100 cycles per KiB
    assert sorted(d[0] for d in p.done) == [1004, 1104, 1204, 1304]


def test_a_wave_starts_at_its_recorded_first_instruction():
    """The time from a wave's dispatch to its first instruction is launch context, taken from the trace."""
    import dataclasses
    tl, lau = prog([ADD, ADD])
    w = tl.waves[0].wave
    w.events = [dataclasses.replace(e, start=e.start + 700) for e in w.events]       # first instruction 700 later
    w.end += 700
    p = predict(tl, lau, MODEL)
    assert p.start[0][0] == 700 and p.end[0] == [704, 708]


def test_kernel_argument_reads_take_their_recorded_latency():
    """Scalar loads before any other memory or LDS instruction, covered by a wait that stalled: launch context."""
    import dataclasses
    from kforge.roofline.predict import Costs, argument_reads
    texts = ["s_load_dwordx2 s[4:5], s[0:1], 0x0", "s_waitcnt lgkmcnt(0)", LOAD, "s_load_dword s6, s[0:1], 0x8"]
    tl, lau = prog(texts, waits={1: [0]})
    ev = tl.waves[0].wave.events
    ev[1] = dataclasses.replace(ev[1], dur=900)                                   # the wait stalled 900 cycles
    for k in (2, 3):
        ev[k] = dataclasses.replace(ev[k], start=ev[k].start + 896)
    cs = Costs(lau, MODEL, 1.0)
    assert argument_reads(tl.waves[0], cs) == {0: 904}                            # from the issue to the wait's end
    p = predict(tl, lau, MODEL)
    assert p.done[0][0] == 904 and p.end[0][1] == 904
    assert p.done[0][3] == p.end[0][3] + 100                                      # a later scalar load: hot latency
    ev[1] = dataclasses.replace(ev[1], dur=4)                                     # a wait that did not stall: no record
    assert argument_reads(tl.waves[0], cs) == {}


def test_the_report_shows_the_start_up_it_took_from_the_trace():
    import dataclasses
    from kforge.roofline.diff import report
    tl, lau = prog([ADD, ADD])
    w = tl.waves[0].wave
    w.events = [dataclasses.replace(e, start=e.start + 300) for e in w.events]
    w.end += 300
    r = report(lau, tl, MODEL, 1.0)
    assert r["startup"] == {"first_instruction": 300, "arguments": None, "waves": 1}
    assert r["roles"][0]["startup"]["first_instruction"] == 300
    assert r["roles"][0]["empirical"] == r["roles"][0]["predicted"] == 308          # both count it, so it cancels
