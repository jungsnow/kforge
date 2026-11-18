from kforge.roofline.arcs import Arc, arrival, chain, is_chained, ready, register_arcs, slack, wait_arcs
from kforge.roofline.trace import Code, Event, Wave, WaveId


def c(text: str) -> Code:
    return Code(text, 0, "k.cu", 0)


def W(code, waits=None, times=None):
    """One event per code row, 4 cycles each unless `times` gives (start, dur) per row."""
    times = times or [(4 * i, 4) for i in range(len(code))]
    events = [Event(i, s, d, 0, 0, i) for i, (s, d) in enumerate(times)]
    waits = {k: tuple(v) for k, v in (waits or {}).items()}
    return Wave(WaveId(0, 0, 0, 0), times[0][0] if times else 0, times[-1][0] + times[-1][1] if times else 0, events,
                waits)


CODE = [c("s_load_dwordx2 s[4:5], s[0:1], 0x0"),         # 0  kernel argument
        c("v_mov_b32 v6, s4"),                           # 1
        c("global_load_dword v2, v[6:7], off"),          # 2  routing table
        c("s_waitcnt vmcnt(0)"),                         # 3  waits for 2; ends at 400
        c("v_add_u32 v8, v2, v9"),                       # 4  address from the routing data
        c("global_load_dwordx4 v[10:13], v[8:9], off"),  # 5  weights, issued at 500 although 4 ended at 408
        c("s_waitcnt vmcnt(0)"),                         # 6  waits for 5
        c("v_mfma_f32_16x16x32_bf16 v[20:23], v[10:13], v[14:17], 0")]   # 7
TIMES = [(0, 4), (4, 4), (8, 4), (12, 388), (404, 4), (500, 4), (504, 300), (804, 16)]
WAVE = W(CODE, waits={3: [2], 6: [5]}, times=TIMES)


def test_register_arcs_link_last_writer_to_reader():
    regs, unknown = register_arcs(WAVE, CODE)
    assert Arc(0, 1, "reg", "s4") in regs and Arc(1, 2, "reg", "v6") in regs
    assert Arc(2, 4, "reg", "v2") in regs and Arc(4, 5, "reg", "v8") in regs and Arc(5, 7, "reg", "v10") in regs
    assert unknown == []


def test_a_later_write_replaces_the_writer():
    code = [c("v_mov_b32 v1, 0"), c("v_mov_b32 v1, 1"), c("v_add_u32 v2, v1, v1")]
    regs, _ = register_arcs(W(code), code)
    assert [a for a in regs if a.dst == 2] == [Arc(1, 2, "reg", "v1")]


def test_unknown_opcodes_are_listed_once():
    code = [c("x_frob v1, v2, 7"), c("x_frob v3, v1, 7"), c("y_zap v4, v3")]
    regs, unknown = register_arcs(W(code), code)
    assert unknown == ["x_frob", "y_zap"] and Arc(0, 1, "reg", "v1") in regs


def test_wait_arcs_point_at_the_latest_earlier_instance():
    waits, missing = wait_arcs(WAVE)
    assert waits == [Arc(2, 3, "wait"), Arc(5, 6, "wait")] and missing == 0


def test_wait_in_a_loop_points_at_the_latest_earlier_load():
    code = [c("global_load_dword v1, v[2:3], off"), c("s_waitcnt vmcnt(0)"), c("s_cbranch_scc1 0")]
    w = Wave(WaveId(0, 0, 0, 0), 0, 24, [Event(k, 4 * k, 4, 0, 0, i) for k, i in enumerate([0, 1, 2, 0, 1, 2])],
             {1: (0,), 4: (0,)})
    assert wait_arcs(w) == ([Arc(0, 1, "wait"), Arc(3, 4, "wait")], 0)


def test_wait_list_naming_code_never_executed_is_counted():
    waits, missing = wait_arcs(W(CODE[:4], waits={3: [2, 99]}))
    assert waits == [Arc(2, 3, "wait")] and missing == 1


def test_arrival_ready_slack():
    regs, _ = register_arcs(WAVE, CODE)
    waits, _ = wait_arcs(WAVE)
    assert arrival(WAVE, waits, 2) == 400 and arrival(WAVE, waits, 4) is None
    assert ready(WAVE, regs, 5) == 408 and slack(WAVE, regs, 5) == 92 and slack(WAVE, regs, 0) == 0


def test_chain_runs_back_to_the_kernel_argument():
    regs, _ = register_arcs(WAVE, CODE)
    assert chain(WAVE, CODE, regs, 5) == [5, 4, 2, 1, 0]
    assert is_chained(WAVE, CODE, regs, 5) and not is_chained(WAVE, CODE, regs, 2)


def test_a_load_whose_address_comes_from_a_load_is_ready_when_that_data_arrives():
    code = [c("global_load_dword v2, v[6:7], off"), c("s_waitcnt vmcnt(0)"),
            c("global_load_dwordx4 v[10:13], v[2:3], off")]
    w = W(code, waits={1: [0]}, times=[(0, 4), (4, 396), (500, 4)])
    regs, _ = register_arcs(w, code)
    waits, _ = wait_arcs(w)
    assert ready(w, regs, 2) == 4                          # without the wait arcs: the producer's issue end
    assert ready(w, regs, 2, waits) == 400 and slack(w, regs, 2, waits) == 100
