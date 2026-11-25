from kforge.roofline.arcs import register_arcs, wait_arcs
from kforge.roofline.insn import row_of
from kforge.roofline.marks import parse_marks
from kforge.roofline.timeline import Labelled, batches, label, stage_spans, stage_time, topdown, workgroups
from kforge.roofline.trace import Code, Event, Wave, WaveId, load_launch
from roofline_util import write_launch

SRC = """\
void k2() {
  // @role band
  // @stage args
  a = load_args();
  // @end
  // @loop tile
  for (;;) {
    // @stage weights cold
    w = ntload(p);
    // @end
  }
  // @end
  // @end
}
static inline u32x4 ntload(const uint8_t* p) {
  // @stage helper-load hot
  return __builtin_nontemporal_load(p);
  // @end
}
"""
PC_SRC = """\
// @stage x-to-lds hot
lds[t] = x;
// @end
__syncthreads();
// @stage mfma
a = lds[t ^ 1];
acc = mfma(a, b, acc);
// @end
"""
K = "/node/w/kernel.cu"


def wave(se=0, simd=0, slot=0, n=0, begin=0, end=None):
    return Wave(WaveId(se, simd, slot, n), begin, begin + 10 if end is None else end, [], {})


def ev(code, start, dur, stall=0):
    return (start, 0, stall, dur, code)


def test_workgroups_are_waves_that_start_together_on_different_simds():
    ws = [wave(simd=0, slot=0, begin=100), wave(simd=1, slot=0, begin=104), wave(simd=0, slot=1, begin=116),
          wave(simd=1, slot=1, begin=112)]
    assert sorted(map(sorted, workgroups(ws))) == [[0, 1], [2, 3]]


def test_workgroups_never_span_two_shader_engines():
    ws = [wave(se=0, simd=0, begin=100), wave(se=1, simd=1, begin=100)]
    assert sorted(map(sorted, workgroups(ws))) == [[0], [1]]


def test_four_waves_dispatched_four_cycles_apart_form_one_group():
    """As in the October trace: the waves of a 256-thread workgroup begin 4 cycles apart, the next group 16 later."""
    ws = [wave(simd=s, slot=g, begin=1000 + 16 * g + 4 * k) for g in range(2) for k, s in enumerate((0, 2, 1, 3))]
    assert sorted(map(sorted, workgroups(ws))) == [[0, 1, 2, 3], [4, 5, 6, 7]]


def two_waves_with_barrier(tmp_path, exits):
    code = [("v_add_f32 v1, v2, v3", 2, K, 0), ("s_barrier", 3, K, 4), ("s_endpgm", 4, K, 8)]
    waves = [{"simd": s, "begin": 0, "end": x + 4,
              "events": [ev(0, 0, 4), ev(1, 4, x - 4), ev(2, x, 4)]} for s, x in enumerate(exits)]
    return write_launch(tmp_path, waves, code)


def test_group_that_leaves_a_barrier_apart_is_flagged(tmp_path):     # Review Focus 3
    tl = label(load_launch(two_waves_with_barrier(tmp_path, exits=(300, 900))), [])
    assert tl.bad_groups == [0] and tl.groups == [[0, 1]]


def test_group_that_leaves_a_barrier_together_is_good(tmp_path):
    tl = label(load_launch(two_waves_with_barrier(tmp_path, exits=(300, 304))), [])
    assert tl.bad_groups == [] and tl.groups == [[0, 1]]


def test_batches_split_where_lifetimes_do_not_overlap():
    assert batches([wave(begin=0, end=50), wave(begin=40, end=90), wave(begin=200, end=260)]) == [[0, 1], [2]]


def test_batches_are_per_shader_engine():
    assert batches([wave(se=0, begin=0, end=50), wave(se=1, begin=10, end=60)]) == [[0], [1]]


def marked_launch(tmp_path):
    code = [("s_load_dwordx2 s[4:5], s[0:1], 0x0", 4, K, 0), ("s_waitcnt lgkmcnt(0)", 4, K, 4),
            ("global_load_dwordx4 v[2:5], v[6:7], off", 9, K, 8), ("s_waitcnt vmcnt(0)", 9, K, 12),
            ("s_cbranch_scc1 2", 7, K, 16), ("s_endpgm", 14, K, 20)]
    order = [0, 1, 2, 3, 4, 2, 3, 4, 5]
    events = [ev(c, 4 * i, 4) for i, c in enumerate(order)]
    return write_launch(tmp_path, [{"begin": 0, "end": 36, "events": events,
                                    "waits": [(1, [0]), (3, [2]), (3, [2])]}], code)


def test_stages_roles_and_passes(tmp_path):
    tl = label(load_launch(marked_launch(tmp_path)), parse_marks("kernel.cu", SRC))
    lab = tl.waves[0]
    assert lab.role == "band" and lab.stages[:2] == ["args", "args"] and "weights" in lab.stages
    assert max(lab.passes) == 1                       # the tile loop ran twice: passes 0 and 1
    assert lab.passes == [0, 0, 0, 0, 0, 1, 1, 1, 0]
    assert tl.mem == {"weights": "cold", "helper-load": "hot"}


def test_inline_frames_pick_the_call_site_stage(tmp_path):
    lau = load_launch(marked_launch(tmp_path))
    frames = {8: [(K, 9), (K, 17)], 20: [(K, 17)]}     # the load inlined from ntload at line 9; s_endpgm "in" ntload
    lab = label(lau, parse_marks("kernel.cu", SRC), frames).waves[0]
    assert lab.stages[2] == "weights" and lab.stages[-1] == "helper-load"


def test_the_decoders_own_chain_picks_the_call_site_stage(tmp_path):
    """No symbolizer chains (frames): the chain in the trace's source column names the stage of inlined code."""
    code = [("s_load_dwordx2 s[4:5], s[0:1], 0x0", 4, K, 0), ("s_waitcnt lgkmcnt(0)", 4, K, 4),
            ("global_load_dwordx4 v[2:5], v[6:7], off", 9, f"{K}:17 -> {K}", 8), ("s_endpgm", 14, K, 12)]
    d = write_launch(tmp_path, [{"begin": 0, "end": 16, "events": [ev(c, 4 * c, 4) for c in range(4)],
                                 "waits": [(1, [0])]}], code)
    lau = load_launch(d)
    assert lau.code[2].line == 17 and lau.code[2].frames == ((K, 9), (K, 17))
    assert label(lau, parse_marks("kernel.cu", SRC)).waves[0].stages[2] == "weights"      # not "helper-load"
    assert label(lau, parse_marks("kernel.cu", SRC), {8: [(K, 17)]}).waves[0].stages[2] == "helper-load"


def two_kinds_of_waves(tmp_path):
    code = [("v_add_f32 v1, v2, v3", 2, K, 0), ("global_load_dword v4, v[2:3], off", 3, K, 4),
            ("s_waitcnt vmcnt(0)", 4, K, 8), ("s_endpgm", 5, K, 12)]
    a = [ev(0, 0, 4), ev(3, 4, 4)]
    b = [ev(1, 0, 4), ev(2, 4, 4), ev(0, 8, 4), ev(3, 12, 4)]
    waves = [{"simd": 0, "begin": 0, "end": 8, "events": a}, {"simd": 1, "begin": 0, "end": 16, "events": b},
             {"simd": 2, "begin": 0, "end": 8, "events": a}]
    return write_launch(tmp_path, waves, code)


def test_waves_with_no_role_mark_are_named_by_stage_sequence(tmp_path):
    tl = label(load_launch(two_kinds_of_waves(tmp_path)), [])
    assert sorted({w.role for w in tl.waves}) == ["A", "B"] and [w.role for w in tl.waves] == ["A", "B", "A"]


def labelled(texts, times, stages=None, waits=None, stalls=None, begin=None, end=None):
    """A Labelled wave built directly: one code row per text, times (start, dur) per event."""
    code = [Code(t, 0, "k.cu", 4 * i) for i, t in enumerate(texts)]
    events = [Event(i, s, d, (stalls or [0] * len(texts))[i], 0, i) for i, (s, d) in enumerate(times)]
    w = Wave(WaveId(0, 0, 0, 0), times[0][0] if begin is None else begin,
             times[-1][0] + times[-1][1] if end is None else end, events,
             {k: tuple(v) for k, v in (waits or {}).items()})
    regs, _ = register_arcs(w, code)
    return Labelled(w, [row_of(t) for t in texts], list(stages or [None] * len(texts)), [0] * len(texts), "A", 0, regs,
                    wait_arcs(w)[0])


LAB = labelled(["v_add_f32 v1, v2, v3", "global_load_dword v4, v[2:3], off", "s_waitcnt vmcnt(0)", "s_barrier"],
               [(0, 4), (4, 12), (16, 44), (60, 20)], stalls=[0, 8, 40, 16], waits={2: [1]}, end=90)
LAB2 = labelled(["global_load_dwordx4 v[2:5], v[6:7], off", "s_waitcnt vmcnt(0)",
                 "v_mfma_f32_16x16x32_bf16 v[20:23], v[2:5], v[14:17], 0"],
                [(0, 12), (12, 44), (56, 8)], stages=["weights", "mfma", "mfma"], waits={1: [0]})


def test_topdown_sums_to_the_lifetime():
    td = topdown(LAB)   # alu dur 4; load dur 12 stall 8; wait dur 44 stall 40; barrier dur 20 stall 16; gap 10
    assert td == {"issue": 16, "stalled_at_issue": 8, "waiting_for_data": 40, "barrier": 16, "other_stall": 0,
                  "idle": 10}
    assert sum(td.values()) == LAB.wave.end - LAB.wave.begin


def test_a_wait_is_charged_to_the_stage_it_waited_for():
    assert stage_time(LAB2) == {"weights": 12 + 44, "mfma": 8}     # the wait sits on an mfma line


def test_unmarked_instructions_are_charged_to_their_native_row_and_barriers_to_sync():
    assert stage_time(LAB) == {"native alu": 4, "native memory": 12 + 44, "sync": 20}


def test_stage_spans_per_pass():
    assert stage_spans(LAB2) == [("weights", 0, 0, 56), ("mfma", 0, 56, 64)]


def producer_consumer(tmp_path):
    code = [("ds_write_b64 v3, v[6:7]", 2, K, 0), ("s_barrier", 4, K, 4), ("ds_read_b128 v[8:11], v3", 6, K, 8),
            ("v_mfma_f32_16x16x32_bf16 v[20:23], v[8:11], v[14:17], 0", 7, K, 12), ("s_endpgm", 8, K, 16)]
    events = [ev(0, 0, 4), ev(1, 4, 20), ev(2, 24, 60), ev(3, 84, 16), ev(4, 100, 4)]
    return write_launch(tmp_path, [{"simd": s, "begin": 0, "end": 104, "events": events} for s in (0, 1)], code)


def test_lds_link_crosses_a_barrier(tmp_path):
    tl = label(load_launch(producer_consumer(tmp_path)), parse_marks("kernel.cu", PC_SRC))
    assert tl.lds_links == [("x-to-lds", "mfma")]


CHAIN_SRC = """\
template <int B> float step(float acc) {
  // @loop tile
  return step<B + 1>(load(B) * acc);
  // @end
}
"""


def test_a_compile_time_chain_counts_its_passes_by_recursion_depth(tmp_path):
    """k2's expert loop is a recursive template chain: unrolled, so the code never branches back; each step is one
    more inline frame inside the loop's range."""
    code = [("global_load_dword v1, v[2:3], off", 9, K, 0), ("global_load_dword v4, v[2:3], off", 9, K, 4),
            ("global_load_dword v5, v[2:3], off", 9, K, 8)]
    d = write_launch(tmp_path, [{"begin": 0, "end": 12, "events": [ev(c, 4 * c, 4) for c in range(3)]}], code)
    frames = {4 * k: [(K, 3)] * (k + 1) + [(K, 40)] for k in range(3)}
    lab = label(load_launch(d), parse_marks("kernel.cu", CHAIN_SRC), frames).waves[0]
    assert lab.passes == [0, 1, 2]


def test_a_barrier_recorded_as_issue_and_wait_is_one_barrier(tmp_path):
    """MI355X, decoder 0.2: each s_barrier is two events. The waves reach it up to 900 cycles apart and leave it
    together; comparing the first events marked every workgroup of the MoE kernel as inconsistent."""
    code = [("v_add_f32 v1, v2, v3", 2, K, 0), ("s_barrier", 3, K, 4), ("s_endpgm", 5, K, 8)]
    arrive = [1312, 1456, 1512, 1392]                      # the wave on SIMD 2 arrives last; all leave at 1520
    waves = []
    for simd, a in enumerate(arrive):
        events = [(0, 0, 0, a, 0), (a, 0, 0, 4, 1), (a + 4, 0, 1516 - a, 1516 - a, 1), (1520, 0, 0, 4, 2)]
        waves.append({"simd": simd, "begin": 4 * simd, "end": 1524, "events": events})
    tl = label(load_launch(write_launch(tmp_path, waves, code)), [])
    assert tl.groups == [[0, 1, 2, 3]] and tl.bad_groups == []
