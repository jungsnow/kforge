# Roofline Profiler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `kforge dev roofline` turns one traced call of the FP8 MoE kernel into one HTML page per kernel launch that
shows the empirical timeline, the timeline a machine model predicts for the same instruction stream, a roof, and the
ranked gaps between them.

**Architecture:** The node side only captures: it builds a line-table copy of the kernel, proves the instruction
stream is unchanged, runs `rocprofv3 --att`, resolves inline chains, and packs the files. Everything else runs on the
Mac in a new package `kforge/roofline/`: trace reader, instruction rules, arcs, source marks, timeline, machine
model, replay predictor, diff, page. Each stage is a pure function of the previous one's output, so every part is
unit-tested on small synthetic traces with no GPU.

**Tech Stack:** Python 3.11 standard library only (json, tomllib, dataclasses, heapq, tarfile, html). pytest through
`uv run pytest`. On the node: the container's Python (>= 3.10), `hipcc`, `rocprofv3`, `llvm-symbolizer`.

**Spec:** `docs/superpowers/specs/2026-11-18-roofline-profiler-design.md`

## Global Constraints

- No runtime dependency in `kforge/` (dev: pytest only). `kforge/node/**` and `ops/**/node_*.py` must run on Python
  >= 3.10 and import nothing from the Mac-only modules.
- **No GPU run, no container start on a node, no commit and no push without Dung's go.** Tasks 12 and 13 start with
  a gate step. The other tasks need no node. Each task ends with a checkpoint step, not a commit; commit only if Dung
  allowed commits for this plan.
- The op `glm53moe`, `kforge/config.py`, `kforge/transport.py` and two test files are uncommitted work in this repo.
  Do not revert or reformat them.
- Tracing must not change the kernel: stage marks are comments, and a traced build whose `isa_sha` differs from the
  timed build's is an error, not a warning.
- Cycles are the unit. Microseconds come from the trace's own clock. A model parameter has kind `cycles` (scales with
  the core clock) or `time` (does not).
- The model is fitted on the pure-read kernel only. The MoE kernels are held out. A parameter measured on a MoE
  kernel has `from_target = true` and the page marks every stage that uses it.
- Exact names: command `kforge dev roofline`; marks `// @stage <name> [cold|hot]`, `// @role <name>`,
  `// @loop <name>`, `// @end`; model file `knowledge/machines/gfx950.toml`; output directory
  `dev/<op>/roofline/<build sha16>-<case>-<regime>/`.
- Acceptance values from the spec: 15 % on the pure-read hold-out; cases T1, T16, T64; first data-carrying load about
  1.0 us; kernel 1 at one token about 36 % stalled at issue and 38 % waiting for data; the chain arguments, routing
  table, weights behind kernel 2's first weight load.
- Every number on a page carries its source: trace, model, or estimate.

## Decisions the spec left open (made here; tell Dung at the handoff)

1. **Three levels per role.** Resource bounds are defined for the compute unit, so they are computed per *batch*: a
   maximal set of traced waves whose lifetimes overlap. A role's empirical, predicted and roof are the means over the
   batches that contain its waves.
2. **Top-down has a sixth bucket**, `other_stall` (stall on an instruction that is not a memory access, a wait or a
   barrier), so that the buckets sum to the wave's lifetime exactly.
3. **`kforge dev roofline CAND BASE`** keeps the two positional directories of `kforge dev`. Pass the same directory
   twice to profile one build; the node already skips a base that is the same program.
4. **Regimes** are `replay` (default: a call inside a replayed graph), `warm` (the fallback: an eager call after a
   warm-up loop) and `first` (what the old trace job did; used to compare with HEADROOM.md).
5. **Stage marks go into the checkpoint's own `kernel.cu`.** They are comments; Task 11 proves the instruction
   stream is unchanged.

## Review Focus

1. A wave the decoder did not fully stitch (`num_stitched < num_insts`): it is left out and named on the page, never
   drawn. (Test in Task 1.)
2. An opcode the register rules do not know: treated as "first operand written, the others read", and listed.
   (Test in Task 2.)
3. Workgroup inference that barriers contradict: the group is flagged and its barriers are not replayed.
   (Tests in Tasks 5 and 7.)
4. A broken mark (`// @end` with nothing open, an unclosed `// @stage`, a name with a space): an error that names
   file and line. (Test in Task 4.)
5. A launch with no wave on the traced unit (`kx0` is one workgroup): listed as "not traced", no page, no crash.
   (Tests in Tasks 1 and 10.)

---

## File Structure

| File | Responsibility |
|---|---|
| `kforge/roofline/__init__.py` | empty |
| `kforge/roofline/trace.py` | read one launch directory into `Launch` |
| `kforge/roofline/insn.py` | per-instruction rules from the text: row, bytes moved, registers written and read |
| `kforge/roofline/arcs.py` | wait arcs, register arcs, chains, ready time, slack |
| `kforge/roofline/marks.py` | parse marks in a source file; map an inline chain to a stage |
| `kforge/roofline/timeline.py` | workgroups, roles, loop passes, top-down, stage spans, LDS links |
| `kforge/roofline/model.py` | load and convert machine parameters |
| `kforge/roofline/predict.py` | replay simulator, single-resource bounds |
| `kforge/roofline/diff.py` | the report dictionary |
| `kforge/roofline/page.py` | one self-contained HTML page from a report |
| `kforge/roofline/run.py` | unpack a job's artifacts and build every page |
| `kforge/node/inline.py` | inline chains of code addresses through `llvm-symbolizer` |
| `knowledge/machines/gfx950.toml` | the machine parameters |
| `tests/roofline_util.py` | writes tiny launch directories in the decoder's format |
| `tests/test_roofline_*.py` | one test file per module |
| Modify `ops/glm53moe/node_eval.py`, `node_profile_run.py`, `op.toml` | capture: traced build, regimes, packing |
| Modify `kforge/node/job.py`, `kforge/evaluate.py`, `kforge/dev.py`, `kforge/cli.py`, `kforge/profile.py` | the new mode and artifact fetch |
| Modify `ops/glm53moe/checkpoints/04-expert-major/kernel.cu` | stage, role and loop marks (comments only) |

The decoder's format, checked on `~/work/att/smla_v24_att_rcv/d1/ui_output_agent_59624_dispatch_275`:

- `se<SE>_sm<SIMD>_sl<slot>_wv<n>.json` = `{"name", "duration", "num_insts", "num_stitched", "wave": {"begin", "end",
  "cu", "id", "simd", "slot", "instructions": [[time, class, stall, duration, code index], ...], "timeline":
  [[state, duration], ...], "waitcnt": [[code index of an s_waitcnt, [[code index waited for, flag], ...]], ...]}}`
- `code.json` = `{"code": [[text, _, line, source file, code object, vaddr, hit, latency, stall, idle], ...]}`;
  values are strings or integers.
- `realtime.json` = `{"SE10": [[cycle, tick], [cycle, tick]], ...}` with one tick = 10 ns.

---

### Task 1: Trace reader

**Files:**
- Create: `kforge/roofline/__init__.py`, `kforge/roofline/trace.py`, `tests/roofline_util.py`
- Test: `tests/test_roofline_trace.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class WaveId: se: int; simd: int; slot: int; n: int
  @dataclass(frozen=True)
  class Event: idx: int; start: int; dur: int; stall: int; cls: int; code: int
  @dataclass(frozen=True)
  class Code: text: str; line: int; file: str; vaddr: int
  @dataclass
  class Wave: id: WaveId; begin: int; end: int; events: list[Event]; waits: dict[int, tuple[int, ...]]
  @dataclass
  class Launch: kernel: str; code: list[Code]; waves: list[Wave]; skipped: list[tuple[WaveId, str]]; cycles_per_us: float | None
  def load_launch(path: Path, kernel: str = "") -> Launch
  ```
  `waves` is sorted by `(begin, se, simd, slot, n)`. `Event.end` is a property, `start + dur`.
- Produces (test helper): `write_launch(dir: Path, waves: list[dict], code: list[tuple[str, int, str, int]], realtime: dict | None = None) -> Path`
  where a wave dict is `{"se", "simd", "slot", "n", "begin", "end", "events": [(start, cls, stall, dur, code)], "waits": {code: [codes]}, "stitched": bool}`.

- [ ] **Step 1: Write `tests/roofline_util.py::write_launch`** so that it emits the three file kinds exactly in the
  format above (`num_stitched = num_insts - 1` when `stitched` is false; default realtime `{"SE0": [[0, 0], [2000, 100]]}`,
  which is 2000 cycles per microsecond).

- [ ] **Step 2: Write the failing tests**

```python
def test_reads_events_code_and_waits(tmp_path):
    code = [("s_load_dword s0, s[0:1], 0x0", 10, "/w/kernel.cu", 0),
            ("global_load_dwordx4 v[2:5], v[6:7], off", 12, "/w/kernel.cu", 4),
            ("s_waitcnt vmcnt(0)", 13, "/w/kernel.cu", 8)]
    d = write_launch(tmp_path, [{"se": 0, "simd": 1, "slot": 2, "n": 0, "begin": 100, "end": 160,
                                 "events": [(100, 1, 0, 4, 0), (104, 4, 8, 12, 1), (116, 9, 40, 44, 2)],
                                 "waits": {2: [1]}}], code)
    lau = load_launch(d, kernel="k1")
    w = lau.waves[0]
    assert (lau.kernel, len(lau.code), lau.cycles_per_us) == ("k1", 3, 2000.0)
    assert w.id == WaveId(0, 1, 2, 0) and (w.begin, w.end) == (100, 160)
    assert w.events[1] == Event(idx=1, start=104, dur=12, stall=8, cls=4, code=1) and w.events[1].end == 116
    assert w.waits == {2: (1,)} and lau.code[1] == Code("global_load_dwordx4 v[2:5], v[6:7], off", 12, "/w/kernel.cu", 4)

def test_unstitched_wave_is_skipped_and_named(tmp_path):      # Review Focus 1
    d = write_launch(tmp_path, [wave(n=0), wave(n=1, stitched=False)], CODE)
    lau = load_launch(d)
    assert [w.id.n for w in lau.waves] == [0] and lau.skipped == [(WaveId(0, 0, 0, 1), "not fully stitched")]

def test_launch_without_waves(tmp_path):                      # Review Focus 5
    assert load_launch(write_launch(tmp_path, [], CODE)).waves == []

def test_missing_realtime_means_no_clock(tmp_path):
    d = write_launch(tmp_path, [wave()], CODE); (d / "realtime.json").unlink()
    assert load_launch(d).cycles_per_us is None

@pytest.mark.skipif(not REAL.exists(), reason="the October trace is not on this machine")
def test_real_trace_matches_code_table():
    lau = load_launch(REAL)                                   # ~/work/att/smla_v24_att_rcv/d1/ui_output_agent_59624_dispatch_275
    assert len(lau.waves) == 72 and len(lau.code) == 8096 and 1900 < lau.cycles_per_us < 2000
```

- [ ] **Step 3: Run** `uv run pytest tests/test_roofline_trace.py -v`. Expected: FAIL, `No module named 'kforge.roofline'`.

- [ ] **Step 4: Implement `load_launch`.** `cycles_per_us` is the mean over shader engines of
  `(cycle1 - cycle0) / ((tick1 - tick0) * 0.01)`. Code rows may hold integers or strings; convert `line` and `vaddr`
  with `int`, treat an empty line as 0. A wave file whose name does not match the pattern is ignored.

- [ ] **Step 5: Run** the same command. Expected: 5 passed (4 where the real trace is absent).

- [ ] **Step 6: Checkpoint.** `uv run pytest -q` passes; list the new files.

### Task 2: Instruction rules

**Files:**
- Create: `kforge/roofline/insn.py`
- Test: `tests/test_roofline_insn.py`

**Interfaces:**
- Produces:
  ```python
  ROWS = ("wait", "barrier", "mfma", "lds", "memory", "alu", "control")
  def row_of(text: str) -> str
  def mem_kind(text: str) -> str | None            # "load" | "store" | None, for row "memory" and "lds"
  def bytes_moved(text: str) -> int                 # bytes of one memory instruction with 64 lanes; 0 for others
  def defs_uses(text: str) -> tuple[frozenset[str], frozenset[str], bool]   # (written, read, rule known)
  ```
  Register names are `v<n>`, `s<n>`, `scc`, `vcc`, `exec`. Ranges are expanded.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("text, row", [
    ("s_waitcnt vmcnt(3)", "wait"), ("s_barrier", "barrier"),
    ("v_mfma_f32_16x16x32_bf16 v[66:69], v[70:73], v[66:69], 0", "mfma"),
    ("ds_read_b128 v[70:73], v41", "lds"), ("ds_write_b64 v3, v[106:107] offset:542", "lds"),
    ("global_load_dwordx4 v[2:5], v[6:7], off offset:16", "memory"), ("global_store_dword v1, v2, s[2:3]", "memory"),
    ("s_load_dwordx2 s[12:13], s[0:1], 0x40", "memory"), ("s_cbranch_vccnz 1456", "control"), ("s_endpgm", "control"),
    ("v_pk_fma_f32 v[66:67], v[42:43], v[24:25], 0 op_sel_hi:[0,1,0]", "alu"), ("s_add_i32 s6, s2, 1", "alu")])
def test_row(text, row): assert row_of(text) == row

def test_bytes():
    assert bytes_moved("global_load_dwordx4 v[2:5], v[6:7], off") == 1024
    assert bytes_moved("global_load_dword v4, v[4:5], off") == 256
    assert bytes_moved("s_load_dwordx2 s[12:13], s[0:1], 0x40") == 8
    assert bytes_moved("ds_read_b128 v[70:73], v41") == 0 and bytes_moved("v_add_f32 v1, v2, v3") == 0

V = lambda *n: frozenset(f"v{i}" for i in n); S = lambda *n: frozenset(f"s{i}" for i in n)
@pytest.mark.parametrize("text, d, u", [
    ("global_load_dwordx4 v[2:5], v[6:7], off offset:16", V(2, 3, 4, 5), V(6, 7)),
    ("ds_write_b64 v3, v[106:107] offset:542", frozenset(), V(3, 106, 107)),
    ("ds_read_b128 v[70:73], v41", V(70, 71, 72, 73), V(41)),
    ("v_mfma_f32_16x16x32_bf16 v[66:69], v[70:73], v[66:69], 0", V(66, 67, 68, 69), V(66, 67, 68, 69, 70, 71, 72, 73)),
    ("s_bfe_i64 s[4:5], s[38:39], 0x200000", S(4, 5) | {"scc"}, S(38, 39)),
    ("s_cmp_lt_i32 s24, 1", frozenset({"scc"}), S(24)),
    ("s_cbranch_scc1 3964", frozenset(), frozenset({"scc"})),
    ("s_cbranch_vccnz 1456", frozenset(), frozenset({"vcc"})),
    ("v_cmp_lt_u32_e32 vcc, v1, v2", frozenset({"vcc"}), V(1, 2)),
    ("v_writelane_b32 v163, s10, 0", V(163), V(163) | S(10)),
    ("s_mov_b32 s5, s6", S(5), S(6)),
    ("s_waitcnt lgkmcnt(0)", frozenset(), frozenset()), ("s_barrier", frozenset(), frozenset())])
def test_defs_uses(text, d, u): assert defs_uses(text) == (d, u, True)

def test_unknown_opcode_uses_the_default_rule():              # Review Focus 2
    assert defs_uses("x_frob v1, v2, 7") == (V(1), V(2), False)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_roofline_insn.py -v`. Expected: FAIL, import error.

- [ ] **Step 3: Implement the four functions.** Rules, in this order:
  - Row by mnemonic prefix: `s_waitcnt` wait; `s_barrier` barrier; `v_mfma` mfma; `ds_` lds; `global_`, `buffer_`,
    `flat_`, `scratch_`, `s_load`, `s_buffer_load` memory; `s_cbranch`, `s_branch`, `s_endpgm`, `s_nop`, `s_sleep`
    control; everything else alu.
  - Bytes: vector loads and stores move 64 lanes times the width (`byte` 1, `short` 2, `dword` 4, `dwordxN` 4N);
    scalar loads move 4N once.
  - Registers: split operands on top-level commas; a token `v12`, `s3`, `v[2:5]`, `s[0:1]`, `vcc`, `exec` is a
    register, anything else is ignored. The first operand is written and the others are read, except:
    stores and `ds_write*` read every operand; `s_cmp*` and `s_bitcmp*` write only `scc`; `v_cmp*_e32` write `vcc`;
    `s_cbranch_scc*` / `_vcc*` / `_exec*` read that flag; `v_writelane*` and any `*_dpp` also read the first operand;
    `v_mfma*` reads its three sources; every scalar ALU op except `s_mov*`, `s_cmov*`, `s_load*`, `s_set*`, `s_get*`
    also writes `scc`; `s_cmov*`, `s_cselect*`, `s_addc*`, `s_subb*` also read `scc`; `v_cndmask*` also reads `vcc`.
  - A mnemonic that starts with none of `v_`, `s_`, `ds_`, `global_`, `buffer_`, `flat_`, `scratch_` is unknown:
    default rule, third value `False`.

- [ ] **Step 4: Run** the tests. Expected: all pass.

- [ ] **Step 5: Checkpoint.** `uv run pytest -q` passes.

### Task 3: Arcs, chains and slack

**Files:**
- Create: `kforge/roofline/arcs.py`
- Test: `tests/test_roofline_arcs.py`

**Interfaces:**
- Consumes: `Wave`, `Code`, `Event` (Task 1); `row_of`, `mem_kind`, `defs_uses` (Task 2).
- Produces:
  ```python
  @dataclass(frozen=True)
  class Arc: src: int; dst: int; kind: str; reg: str = ""       # event indices in one wave; kind "reg" | "wait"
  def register_arcs(wave: Wave, code: list[Code]) -> tuple[list[Arc], list[str]]   # arcs, unknown mnemonics (sorted, unique)
  def wait_arcs(wave: Wave) -> tuple[list[Arc], int]           # arcs, count of listed sources not executed before the wait
  def arrival(wave: Wave, waits: list[Arc], idx: int) -> int | None    # end of the first wait that covers event idx
  def ready(wave: Wave, regs: list[Arc], idx: int) -> int       # end of the last register producer; wave.begin if none
  def slack(wave: Wave, regs: list[Arc], idx: int) -> int       # max(0, events[idx].start - ready)
  def chain(wave: Wave, code: list[Code], regs: list[Arc], idx: int) -> list[int]
  def is_chained(wave: Wave, code: list[Code], regs: list[Arc], idx: int) -> bool
  ```

- [ ] **Step 1: Write the failing tests** on this wave (helper `W` builds it; one event per row, 4 cycles each unless
  noted):

```python
CODE = [c("s_load_dwordx2 s[4:5], s[0:1], 0x0"),         # 0  kernel argument
        c("v_mov_b32 v6, s4"),                           # 1
        c("global_load_dword v2, v[6:7], off"),          # 2  routing table
        c("s_waitcnt vmcnt(0)"),                         # 3  waits for 2; ends at 400
        c("v_add_u32 v8, v2, v9"),                       # 4  address from the routing data
        c("global_load_dwordx4 v[10:13], v[8:9], off"),  # 5  weights, issued at 500 although 4 ended at 408
        c("s_waitcnt vmcnt(0)"),                         # 6  waits for 5
        c("v_mfma_f32_16x16x32_bf16 v[20:23], v[10:13], v[14:17], 0")]   # 7

def test_register_arcs_link_last_writer_to_reader():
    regs, unknown = register_arcs(WAVE, CODE)
    assert Arc(0, 1, "reg", "s4") in regs and Arc(1, 2, "reg", "v6") in regs
    assert Arc(2, 4, "reg", "v2") in regs and Arc(4, 5, "reg", "v8") in regs and Arc(5, 7, "reg", "v10") in regs
    assert unknown == []

def test_a_later_write_replaces_the_writer():
    regs, _ = register_arcs(W([c("v_mov_b32 v1, 0"), c("v_mov_b32 v1, 1"), c("v_add_u32 v2, v1, v1")]), ...)
    assert [a for a in regs if a.dst == 2] == [Arc(1, 2, "reg", "v1")]

def test_wait_arcs_point_at_the_latest_earlier_instance():
    waits, missing = wait_arcs(WAVE)
    assert waits == [Arc(2, 3, "wait"), Arc(5, 6, "wait")] and missing == 0

def test_wait_list_naming_code_never_executed_is_counted():
    waits, missing = wait_arcs(W(CODE[:4], waits={3: [2, 99]}))
    assert waits == [Arc(2, 3, "wait")] and missing == 1

def test_arrival_ready_slack():
    regs, _ = register_arcs(WAVE, CODE); waits, _ = wait_arcs(WAVE)
    assert arrival(WAVE, waits, 2) == 400 and arrival(WAVE, waits, 4) is None
    assert ready(WAVE, regs, 5) == 408 and slack(WAVE, regs, 5) == 92 and slack(WAVE, regs, 0) == 0

def test_chain_runs_back_to_the_kernel_argument():
    regs, _ = register_arcs(WAVE, CODE)
    assert chain(WAVE, CODE, regs, 5) == [5, 4, 2, 1, 0]
    assert is_chained(WAVE, CODE, regs, 5) and not is_chained(WAVE, CODE, regs, 2)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_roofline_arcs.py -v`. Expected: FAIL, import error.

- [ ] **Step 3: Implement.**
  - `register_arcs`: one pass with a `last writer` dictionary per register name; for each event add one arc per
    register read that has a writer, then record the registers it writes.
  - `wait_arcs`: for each executed event whose code index is a key of `wave.waits`, and each listed source code
    index, take the latest earlier event with that code index.
  - `chain`: start at `idx`; repeatedly move to the register producer that ended last; stop when there is none.
  - `is_chained`: true when the chain, after its first element, holds an instruction whose row is `memory` with
    `mem_kind == "load"` and a vector destination, or an LDS read. A scalar `s_load` (a kernel argument) does not
    make a load chained.

- [ ] **Step 4: Run** the tests. Expected: 6 passed.

- [ ] **Step 5: Checkpoint.** `uv run pytest -q` passes.

### Task 4: Source marks

**Files:**
- Create: `kforge/roofline/marks.py`
- Test: `tests/test_roofline_marks.py`

**Interfaces:**
- Produces:
  ```python
  class MarkError(ValueError): ...                      # message starts with "<file>:<line>: "
  @dataclass(frozen=True)
  class Mark: kind: str; name: str; file: str; first: int; last: int; mem: str | None   # kind "stage" | "role" | "loop"
  def parse_marks(file: str, source: str) -> list[Mark]
  def find(frames: list[tuple[str, int]], marks: list[Mark], kind: str) -> Mark | None   # frames: outermost first
  ```
  `file` and frame files are compared by base name, because the trace holds the node's path.

- [ ] **Step 1: Write the failing tests**

```python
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
def test_parse():
    m = parse_marks("kernel.cu", SRC)
    assert Mark("stage", "weights", "kernel.cu", 8, 10, "cold") in m and Mark("role", "band", "kernel.cu", 2, 13, None) in m
    assert Mark("loop", "tile", "kernel.cu", 6, 12, None) in m

def test_call_site_mark_wins_over_helper_mark():
    m = parse_marks("kernel.cu", SRC)
    assert find([("/node/x/kernel.cu", 9), ("/node/x/kernel.cu", 17)], m, "stage").name == "weights"
    assert find([("/node/x/kernel.cu", 14), ("/node/x/kernel.cu", 17)], m, "stage").name == "helper-load"
    assert find([("/node/x/amd_device_functions.h", 692)], m, "stage") is None
    assert find([("/node/x/kernel.cu", 9)], m, "loop").name == "tile"

@pytest.mark.parametrize("src, where", [                  # Review Focus 4
    ("// @end\n", "kernel.cu:1: "), ("// @stage a\nx;\n", "kernel.cu:1: "),
    ("// @stage two words more\n// @end\n", "kernel.cu:1: "), ("// @stage a tepid\n// @end\n", "kernel.cu:1: ")])
def test_broken_marks_name_file_and_line(src, where):
    with pytest.raises(MarkError) as e: parse_marks("kernel.cu", src)
    assert str(e.value).startswith(where)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_roofline_marks.py -v`. Expected: FAIL, import error.

- [ ] **Step 3: Implement.** A mark line matches `^\s*//\s*@(stage|role|loop|end)\b(.*)$`. A name matches
  `[a-z0-9][a-z0-9-]*`. `@end` closes the innermost open mark; a range is the lines from the mark to its `@end`
  inclusive. `find` walks the frames from the outermost inward and returns, for the first frame that lies in a range
  of that kind, the innermost such range.

- [ ] **Step 4: Run** the tests. Expected: all pass.

- [ ] **Step 5: Checkpoint.** `uv run pytest -q` passes.

### Task 5: Timeline

**Files:**
- Create: `kforge/roofline/timeline.py`
- Test: `tests/test_roofline_timeline.py`

**Interfaces:**
- Consumes: Tasks 1 to 4.
- Produces:
  ```python
  @dataclass
  class Labelled:
      wave: Wave; rows: list[str]; stages: list[str | None]; passes: list[int]; role: str; group: int
      regs: list[Arc]; waits: list[Arc]
  @dataclass
  class Timeline:
      waves: list[Labelled]; groups: list[list[int]]; bad_groups: list[int]; batches: list[list[int]]
      unknown: list[str]; missing_waits: int; mem: dict[str, str]; lds_links: list[tuple[str, str]]
  def workgroups(waves: list[Wave], tol: int = 8) -> list[list[int]]         # indices into waves
  def batches(waves: list[Wave]) -> list[list[int]]                          # maximal sets of overlapping lifetimes
  def label(launch: Launch, marks: list[Mark], frames: dict[int, list[tuple[str, int]]] | None = None) -> Timeline
  def topdown(lab: Labelled) -> dict[str, int]
  def stage_time(lab: Labelled) -> dict[str, int]        # cycles per stage, waits charged to the awaited stage
  def stage_spans(lab: Labelled) -> list[tuple[str, int, int, int]]          # (stage, pass, first start, last end)
  ```
  `frames` maps a code address to its inline chain, outermost first (Task 10 provides it). Without it the only frame
  of an instruction is its `(file, line)` from the code table. `mem` maps a stage name to `"cold"` or `"hot"`.
  A stage name of an unmarked instruction is `None`; reports print it as `native <row>`.

- [ ] **Step 1: Write the failing tests** (each builds a launch with `write_launch`):

```python
def test_workgroups_are_waves_that_start_together_on_different_simds():
    ws = [wave(simd=0, slot=0, begin=100), wave(simd=1, slot=0, begin=104), wave(simd=0, slot=1, begin=116), wave(simd=1, slot=1, begin=112)]
    assert sorted(map(sorted, workgroups(ws))) == [[0, 1], [2, 3]]

def test_group_that_leaves_a_barrier_apart_is_flagged(tmp_path):     # Review Focus 3
    tl = label(load_launch(two_waves_with_barrier(tmp_path, exits=(300, 900))), [])
    assert tl.bad_groups == [0]

def test_batches_split_where_lifetimes_do_not_overlap():
    assert batches([wave(begin=0, end=50), wave(begin=40, end=90), wave(begin=200, end=260)]) == [[0, 1], [2]]

def test_stages_roles_and_passes(tmp_path):
    tl = label(load_launch(marked_launch(tmp_path)), parse_marks("kernel.cu", SRC))
    lab = tl.waves[0]
    assert lab.role == "band" and lab.stages[:2] == ["args", "args"] and "weights" in lab.stages
    assert max(lab.passes) == 1                       # the tile loop ran twice: passes 0 and 1
    assert tl.mem == {"weights": "cold", "helper-load": "hot"}

def test_waves_with_no_role_mark_are_named_by_stage_sequence(tmp_path):
    tl = label(load_launch(two_kinds_of_waves(tmp_path)), [])
    assert sorted({w.role for w in tl.waves}) == ["A", "B"]

def test_topdown_sums_to_the_lifetime():
    td = topdown(LAB)      # events: alu dur 4; load dur 12 stall 8; wait dur 44 stall 40; barrier dur 20 stall 16; gap 10
    assert td == {"issue": 16, "stalled_at_issue": 8, "waiting_for_data": 40, "barrier": 16, "other_stall": 0, "idle": 10}
    assert sum(td.values()) == LAB.wave.end - LAB.wave.begin

def test_a_wait_is_charged_to_the_stage_it_waited_for():
    assert stage_time(LAB2) == {"weights": 12 + 44, "mfma": 8}     # the wait sits on an mfma line

def test_lds_link_crosses_a_barrier(tmp_path):
    tl = label(load_launch(producer_consumer(tmp_path)), parse_marks("kernel.cu", PC_SRC))
    assert tl.lds_links == [("x-to-lds", "mfma")]
```

- [ ] **Step 2: Run** `uv run pytest tests/test_roofline_timeline.py -v`. Expected: FAIL, import error.

- [ ] **Step 3: Implement.**
  - `workgroups`: sort by begin; a wave joins the open group whose first wave began at most `tol` cycles earlier and
    that has no wave on the same SIMD yet; otherwise it opens a group.
  - A group is bad when its waves' ends of the k-th barrier event differ by more than `tol` for any k, or when they
    run a different number of barriers.
  - `passes`: for each loop mark, the pass number of an event rises by one each time the wave executes a lower code
    index than the previous event inside that loop's range. With several loop marks the innermost counts.
  - A role is the `@role` mark of any instruction the wave runs; without one, waves with the same ordered list of
    distinct stages share a letter, assigned in order of first appearance.
  - `topdown`: every event adds `dur - stall` to `issue` and `stall` to the bucket of its row (`memory` to
    `stalled_at_issue`, `wait` to `waiting_for_data`, `barrier` to `barrier`, the others to `other_stall`); `idle` is
    the lifetime minus the sum of durations.
  - `stage_time`: an event's duration goes to its own stage, except a wait, whose duration goes to the stage of the
    latest-issued event it has a wait arc from (its own stage when it has none); a barrier goes to stage `sync`.
  - `lds_links`: in a good group, for each barrier number k, every stage with an LDS write between barriers k-1 and
    k links to every stage with an LDS read between barriers k and k+1. Sorted, unique.

- [ ] **Step 4: Run** the tests. Expected: 8 passed.

- [ ] **Step 5: Checkpoint.** `uv run pytest -q` passes.

### Task 6: Machine model

**Files:**
- Create: `kforge/roofline/model.py`, `knowledge/machines/gfx950.toml`
- Test: `tests/test_roofline_model.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class Param: name: str; value: float | tuple[float, ...]; unit: str; kind: str; means: str; source: str; date: str; from_target: bool = False
  @dataclass
  class Model:
      arch: str; params: dict[str, Param]
      def cycles(self, name: str, cycles_per_us: float) -> float      # a "time" value in ns becomes cycles
      def bytes_per_cycle(self, name: str, cycles_per_us: float) -> float
      def replace(self, **values) -> "Model"
  def load_model(path: Path) -> Model
  ```
- The file holds `arch = "gfx950"` and one `[[param]]` table per parameter with the fields of `Param`. First values,
  all dated 2026-11-11 with source `notes: gfx950-small-kernel-cost-model` unless stated:

  | name | value | unit | kind |
  |---|---|---|---|
  | `issue_alu`, `issue_control`, `issue_memory`, `issue_lds`, `issue_wait`, `issue_barrier` | 4 | cycles | cycles |
  | `mfma` | 19 | cycles | cycles |
  | `lds_read` | [60, 67, 74] | cycles by waves in the workgroup (1, up to 4, more) | cycles |
  | `lds_write` | [37, 55, 104] | cycles by waves in the workgroup (1, up to 4, more) | cycles |
  | `simd_share` | [1.0, 1.47] | factor by waves on one SIMD | cycles |
  | `load_window` | 8 | loads in flight per wave | cycles |
  | `first_load_ns` | 1000 | ns | time (source: HEADROOM.md section 3) |
  | `load_latency_ns` | 240 | ns | time |
  | `load_gap_ns` | 63 | ns | time |
  | `hot_load_ns` | 121 | ns | time |
  | `unit_bytes_per_us` | 102400 | bytes per us | time |
  | `chip_bytes_per_us` | 6600000 | bytes per us | time |
  | `dirty_line_factor` | 5 | factor | cycles, `from_target = true` (source: HEADROOM.md section 7, kx2 ablation) |
  | `launch_ns` | 1570 | ns | time |

- [ ] **Step 1: Write the failing tests**

```python
def test_shipped_model_loads_and_converts():
    m = load_model(REPO / "knowledge/machines/gfx950.toml")
    assert m.arch == "gfx950" and m.params["mfma"].value == 19 and m.params["dirty_line_factor"].from_target
    assert m.cycles("first_load_ns", 2380.0) == pytest.approx(2380.0)        # 1000 ns at 2.38 GHz
    assert m.cycles("mfma", 2380.0) == 19
    assert m.bytes_per_cycle("unit_bytes_per_us", 2000.0) == pytest.approx(51.2)
    assert all(p.source and p.date and p.means for p in m.params.values())

def test_replace_returns_a_new_model():
    m = load_model(REPO / "knowledge/machines/gfx950.toml")
    assert m.replace(load_window=4).params["load_window"].value == 4 and m.params["load_window"].value == 8

@pytest.mark.parametrize("old, new", [('kind = "cycles"', 'kind = "weeks"'), ('unit = "cycles"', 'unit = ""')])
def test_a_bad_entry_is_named(tmp_path, old, new):
    p = tmp_path / "m.toml"; p.write_text(GOOD.replace(old, new, 1))      # GOOD's first entry is issue_alu
    with pytest.raises(ValueError, match="issue_alu"): load_model(p)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_roofline_model.py -v`. Expected: FAIL.

- [ ] **Step 3: Write the TOML file and implement `model.py`** with `tomllib`. `kind` must be `cycles` or `time`;
  every field except `from_target` is required and non-empty.

- [ ] **Step 4: Run** the tests. Expected: all pass.

- [ ] **Step 5: Checkpoint.** `uv run pytest -q` passes.

### Task 7: Predictor

**Files:**
- Create: `kforge/roofline/predict.py`
- Test: `tests/test_roofline_predict.py`

**Interfaces:**
- Consumes: `Timeline`, `Labelled` (Task 5), `Launch` (Task 1), `Model` (Task 6), `row_of`, `mem_kind`,
  `bytes_moved` (Task 2).
- Produces:
  ```python
  RESOURCES = ("memory", "lds", "mfma", "issue")
  @dataclass
  class Prediction: start: list[list[int]]; end: list[list[int]]; done: list[list[int]]; wait_split: list[dict[str, int]]
  def predict(tl: Timeline, launch: Launch, model: Model, share: float = 1.0, free: frozenset[str] = frozenset()) -> Prediction
  def bounds(tl: Timeline, launch: Launch, model: Model, batch: list[int], share: float = 1.0) -> dict[str, float]
  def unit_share(model: Model, cycles_per_us: float, active_units: int) -> float
  ```
  Lists are indexed like `tl.waves`, then by event index. `done` is when an instruction's data is available.
  `wait_split[w]` has keys `stalled_at_issue`, `waiting_for_data`, `barrier` in predicted cycles. `share` scales the
  unit's byte rate (1.0 = the unit alone). `free` is a set of stage names whose instructions cost nothing.

- [ ] **Step 1: Write the failing tests.** They use a test model at 1000 cycles per microsecond (1 ns = 1 cycle) with
  `issue_* = 4`, `mfma = 20`, `lds_read = 60`, `lds_write = 40`, `simd_share = [1.0, 1.5]`, `load_window = 2`,
  `first_load_ns = 1000`, `load_latency_ns = 200`, `load_gap_ns = 50`, `hot_load_ns = 100`,
  `unit_bytes_per_us = 1024000` (1024 bytes per cycle), `dirty_line_factor = 5`. `prog(...)` builds a one-launch
  timeline from instruction texts.

```python
def test_alu_instructions_issue_back_to_back():
    p = predict(*prog(["v_add_f32 v1, v2, v3", "v_add_f32 v4, v1, v3"]), MODEL)
    assert p.start[0] == [0, 4] and p.end[0] == [4, 8]

def test_two_waves_on_one_simd_share_issue():
    p = predict(*prog(["v_add_f32 v1, v2, v3"], waves=[(0, 0), (0, 1)]), MODEL)      # (simd, slot)
    assert p.end[0] == [6] and p.end[1] == [6]

def test_first_load_pays_the_start_up_latency_and_the_wait_ends_at_arrival():
    p = predict(*prog(["global_load_dwordx4 v[2:5], v[6:7], off", "s_waitcnt vmcnt(0)"], waits={1: [0]}), MODEL)
    assert p.end[0][0] == 4 and p.done[0][0] == 1004 and p.end[0][1] == 1004
    assert p.wait_split[0]["waiting_for_data"] == 996          # 1004 minus the wait's start (4) and its own issue (4)

def test_later_loads_arrive_in_issue_order_one_gap_apart():
    p = predict(*prog(["global_load_dwordx4 v[2:5], v[6:7], off"] * 2 + ["s_waitcnt vmcnt(0)"], waits={2: [0, 1]}), MODEL)
    assert p.done[0][:2] == [1004, 1054] and p.end[0][2] == 1054

def test_a_full_window_stalls_the_next_load_at_issue():
    p = predict(*prog(["global_load_dwordx4 v[2:5], v[6:7], off"] * 3), MODEL)       # window 2
    assert p.start[0][2] == 1004 and p.wait_split[0]["stalled_at_issue"] == 1004 - 8

def test_hot_loads_after_the_first_use_the_hot_latency():
    p = predict(*prog(["global_load_dwordx4 v[2:5], v[6:7], off"] * 2, stages=[None, "x"], mem={"x": "hot"}),
                MODEL.replace(first_load_ns=0))
    assert p.done[0] == [4, 108]

def test_the_first_vector_load_pays_the_start_up_latency_whatever_it_reads():
    # first load hot: done = end + first_load; a cold load after its wait uses load_latency

def test_a_load_held_by_a_full_window_does_not_take_the_stream_ahead_of_time():
    # window 1: wave B's load, issued between wave A's two loads, is served by the stream before A's second load

def test_waves_that_follow_each_other_in_a_slot_follow_each_other_in_the_replay():
    # Y starts at X's predicted end + the recorded gap; the SIMD share counts slots, not waves

def test_the_byte_rate_limits_a_long_stream():
    p = predict(*prog(["global_load_dwordx4 v[2:5], v[6:7], off"] * 64), MODEL.replace(load_window=64, load_gap_ns=0), share=0.01)
    assert p.done[0][-1] >= 64 * 1024 / (1024 * 0.01)       # 64 KiB at 10.24 bytes per cycle

def test_barrier_waits_for_the_slowest_wave_of_the_group():
    p = predict(*prog([["v_add_f32 v1, v2, v3", "s_barrier"], ["v_add_f32 v1, v2, v3"] * 10 + ["s_barrier"]], waves=[(0, 0), (1, 0)]), MODEL)
    assert p.end[0][-1] == p.end[1][-1] == 44 and p.wait_split[0]["barrier"] == 36

def test_barriers_of_a_bad_group_are_not_replayed():          # Review Focus 3
    tl, lau = prog([["s_barrier"], ["v_add_f32 v1, v2, v3"] * 10 + ["s_barrier"]], waves=[(0, 0), (1, 0)]); tl.bad_groups = [0]
    assert predict(tl, lau, MODEL).end[0][-1] == 4

def test_lds_operations_of_different_workgroups_do_not_wait_for_each_other():
    tl, lau = prog(["ds_read_b128 v[70:73], v41"], waves=[(0, 0), (1, 0)]); tl.groups = [[0], [1]]; tl.waves[1].group = 1
    p = predict(tl, lau, MODEL)
    assert p.end == [[4], [4]] and p.done == [[64], [64]]

def test_lds_operations_of_one_wave_complete_one_latency_apart():
    p = predict(*prog(["ds_read_b128 v[70:73], v41"] * 2 + ["s_waitcnt lgkmcnt(0)"], waits={2: [0, 1]}), MODEL)
    assert p.done[0][:2] == [64, 124] and p.end[0][2] == 124

def test_lds_latency_grows_with_the_waves_of_the_workgroup_that_use_lds():
    # with lds_read = [60, 67, 74]: a workgroup of 4 waves that all read LDS uses 67, a workgroup of 8 uses 74

def test_mfma_costs_its_chain_time():
    assert predict(*prog(["v_mfma_f32_16x16x32_bf16 v[20:23], v[10:13], v[14:17], 0"] * 2), MODEL).end[0] == [20, 40]

def test_a_free_stage_costs_nothing():
    a = prog(["global_load_dwordx4 v[2:5], v[6:7], off", "s_waitcnt vmcnt(0)"], waits={1: [0]}, stages=["weights", None])
    assert predict(*a, MODEL, free=frozenset({"weights"})).end[0] == [0, 4]      # the load is free, the wait only issues

def test_bounds_are_free_of_dependencies():
    tl, lau = prog(["global_load_dwordx4 v[2:5], v[6:7], off"] * 4 + ["ds_read_b128 v[70:73], v41"] * 2 + ["v_mfma_f32_16x16x32_bf16 v[20:23], v[10:13], v[14:17], 0"])
    b = bounds(tl, lau, MODEL, tl.batches[0])
    assert b == {"memory": 4.0, "lds": 120.0, "mfma": 20.0, "issue": 28.0}

def test_issue_and_mfma_bounds_are_per_wave():
    tl, lau = prog([["v_add_f32 v1, v2, v3"] * 3, ["v_add_f32 v1, v2, v3"]], waves=[(0, 0), (0, 1)])
    assert bounds(tl, lau, MODEL, tl.batches[0])["issue"] == 3 * 4 * 1.5      # the busiest wave, not the SIMD's sum

def test_no_single_resource_bound_exceeds_the_replay():
    # alu only; loads with waits; loads on 4 waves of 2 SIMDs; LDS reads with waits; MFMA on 2 waves of one SIMD;
    # stores at the end of a wave; a mix with a barrier; at share 1.0 and 0.01: for every batch
    # max(bounds(...).values()) <= max predicted end - min predicted start + 1

def test_unit_share():
    assert unit_share(MODEL.replace(chip_bytes_per_us=2048000), 1000.0, active_units=256) == pytest.approx(2048 / 256 / 1024)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_roofline_predict.py -v`. Expected: FAIL, import error.

- [ ] **Step 3: Implement `predict`** as one event loop over all waves, always advancing the wave whose next issue
  time is smallest (ties by wave index), so shared resources are taken in time order: an event is processed only at
  the time it can start. Inside a batch, the waves of each `(se, simd, slot)` follow each other in recorded-begin
  order: the first wave of a slot starts at its recorded begin minus the earliest begin of its batch; a later wave
  enters when its predecessor in the slot has finished its last event, at the predecessor's predicted end
  `+ max(0, its recorded begin - the predecessor's recorded end)` (the recorded dispatch gap); a wave with no events
  is finished as it starts. Barriers release a workgroup's waves as below. For the next instruction of a wave at time
  `t`, with `f = simd_share[min(n, len) - 1]` where `n` is the number of distinct slots of the batch on its SIMD:

  | Row | Start | End (wave may issue again) | Done (data available) |
  |---|---|---|---|
  | alu, control | `t` | `start + issue * f` | end |
  | memory, load | `t`; when `load_window` loads are in flight the event is not processed: the wave goes back on the heap at the done time of its oldest load in flight (that wait is `stalled_at_issue`), so the stream serves other waves' earlier requests first | `start + issue_memory * f` | First the unit's stream serves it (not a hot load): `stream_free = max(stream_free, start) + bytes / rate`. Done is the largest of: `end + latency`; the wave's previous load's done `+ load_gap`; `stream_free`. Latency is `first_load` for the wave's first vector load, hot or cold (HEADROOM.md section 3: the first data-carrying load takes about 1.0 us whatever it reads), then `hot_load` for a hot stage, else `load_latency` |
  | memory, store | `t` | `start + issue_memory * f` | `stream_free = max(stream_free, start) + bytes * dirty_line_factor / rate`; done = `max(end, stream_free)`. The wave's last event ends no earlier than the largest done of its stores (the wave drains its stores); a wait with a wait arc from a store ends at its done |
  | lds | `t` | `start + issue_lds * f` | `max(end, the wave's previous LDS done) + lds_read` or `lds_write`, at the index of the waves of its workgroup in the batch that use LDS (0: one, 1: 2 to 4, 2: more; 0 without a workgroup; a scalar value is the same at every index) |
  | mfma | `t` | `start + mfma * f` | end |
  | wait | `t` | the later of `t + issue_wait * f` and the largest done of the events it has a wait arc from | end |
  | barrier | `t` | the largest arrival `t` of the same-numbered barrier in its workgroup, `+ issue_barrier * f`; in a bad group, `t + issue_barrier * f` | end |

  `rate = bytes_per_cycle("unit_bytes_per_us") * share`. A scalar `s_load` is a memory load with latency `hot_load`
  that does not count as the wave's first vector load and does not use the window. An instruction of a stage in `free` has
  start = end = done = `t` (a free LDS instruction does not move the wave's previous LDS done). Time spent between `t` and start goes to `stalled_at_issue`; time a wait or a barrier
  ends after its own issue goes to `waiting_for_data` or `barrier`. Round times to whole cycles at the end.

- [ ] **Step 4: Implement `bounds`** over the waves of one batch: `memory` = cold bytes (stores times
  `dirty_line_factor`) divided by `rate`; `lds` = the largest, over the batch's waves, of the sum of that wave's
  `lds_read` / `lds_write` latencies at index 0 (one wave: there is no unit-wide LDS port); `mfma` and `issue` = the
  largest, over the batch's waves, of that wave's sum of `mfma * f` and of its issue costs times `f` (the replay
  already slows every wave of a shared SIMD by `f` and runs them side by side, so a sum over the SIMD would count the
  sharing twice). The issue cost of an instruction is `issue_<row>`, and `issue_alu` for an MFMA. No bound may exceed
  the replay that contains it: for every batch, `max(bounds) <= predicted span + 1`; `report` adds the role note "roof
  above predicted: the model is inconsistent for this role" when it does not hold, and never clamps. `unit_share` =
  `chip_bytes_per_us / active_units / unit_bytes_per_us`, capped at 1.0.

- [ ] **Step 5: Run** the tests. Expected: 21 passed.

- [ ] **Step 6: Checkpoint.** `uv run pytest -q` passes.

### Task 8: Diff and report

**Files:**
- Create: `kforge/roofline/diff.py`
- Test: `tests/test_roofline_diff.py`

**Interfaces:**
- Consumes: Tasks 1, 3, 5, 6, 7.
- Produces `def report(launch: Launch, tl: Timeline, model: Model, share: float, resources: dict | None = None) -> dict`
  returning plain JSON data:
  ```python
  {"kernel": str, "cycles_per_us": float | None, "share": float, "waves": int,
   "skipped": [[wave name, reason]], "bad_groups": int, "unknown_opcodes": [str], "missing_waits": int,
   "occupancy": {"waves_per_simd": int, "limit": str, "vgpr": int, "lds": int} | None,
   "roles": [{"name": str, "waves": int, "empirical": float, "predicted": float, "roof": float, "binding": str,
              "bounds": {resource: float}, "structure_loss": float, "unexplained": float,
              "topdown": {bucket: float}, "predicted_split": {"stalled_at_issue": float, "waiting_for_data": float, "barrier": float},
              "stages": [{"name": str, "mem": str | None, "empirical": float, "predicted": float, "bound": float,
                          "reorderable": float, "chained": float, "if_free_gain": float, "from_target": bool}],
              "chains": [{"wave": str, "wait_cycles": int, "steps": [{"text": str, "stage": str | None, "line": int, "start": int}]}]}],
   "params": [{"name", "value", "unit", "kind", "source", "date", "from_target"}]}
  ```
  All times are cycles; means are over the role's waves (stages, top-down) or batches (the three levels).

- [ ] **Step 1: Write the failing tests** on a two-role launch built with the Task 7 helpers:

```python
def test_gaps_are_exact_differences():
    r = report(LAU, TL, MODEL, 1.0)["roles"][0]
    assert r["structure_loss"] == pytest.approx(r["predicted"] - r["roof"])
    assert r["unexplained"] == pytest.approx(r["empirical"] - r["predicted"])
    assert r["roof"] == max(r["bounds"].values()) and r["binding"] == max(r["bounds"], key=r["bounds"].get)

def test_topdown_and_stage_times_add_up():
    r = report(LAU, TL, MODEL, 1.0)["roles"][0]
    assert sum(r["topdown"].values()) == pytest.approx(r["empirical_wave"])     # mean wave lifetime of the role
    assert sum(s["empirical"] for s in r["stages"]) == pytest.approx(r["empirical_wave"] - r["topdown"]["idle"])

def test_reorderable_and_chained_split():
    st = {s["name"]: s for s in report(CHAIN_LAU, CHAIN_TL, MODEL, 1.0)["roles"][0]["stages"]}
    assert st["weights"]["reorderable"] == 92 and st["weights"]["chained"] > 0 and st["routing"]["chained"] == 0

def test_if_free_gain_is_the_predicted_saving():
    st = {s["name"]: s for s in report(CHAIN_LAU, CHAIN_TL, MODEL, 1.0)["roles"][0]["stages"]}
    assert st["weights"]["if_free_gain"] > st["mfma"]["if_free_gain"] >= 0

def test_longest_wait_chain_is_reported():
    steps = report(CHAIN_LAU, CHAIN_TL, MODEL, 1.0)["roles"][0]["chains"][0]["steps"]
    assert [s["text"].split()[0] for s in steps] == ["global_load_dwordx4", "v_add_u32", "global_load_dword", "v_mov_b32", "s_load_dwordx2"]

def test_stage_using_a_target_parameter_is_marked():
    st = {s["name"]: s for s in report(STORE_LAU, STORE_TL, MODEL, 1.0)["roles"][0]["stages"]}
    assert st["result-store"]["from_target"] and not st["weights"]["from_target"]

def test_occupancy_comes_from_the_resources():
    r = report(LAU, TL, MODEL, 1.0, resources={"vgpr": 120, "lds": 4096, "waves_per_simd": 4, "limit": "vgpr"})
    assert r["occupancy"] == {"waves_per_simd": 4, "limit": "vgpr", "vgpr": 120, "lds": 4096}
```
  Add `"empirical_wave": float` to the role dictionary above, and `"notes": [str]` (the role's warnings, e.g. "roof
  above predicted: the model is inconsistent for this role"; the page prints them).

- [ ] **Step 2: Run** `uv run pytest tests/test_roofline_diff.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `report`.**
  - Per batch: empirical = last end minus first begin of its waves; predicted = the same on the prediction; roof =
    the largest bound. A role's three levels are the means over the batches that hold one of its waves.
  - Per stage: empirical from `stage_time`; predicted by the same charging rule on predicted times; bound = the
    stage's own bytes over rate or count times cost; `reorderable` = sum of `slack` of its loads; `chained` = wait
    cycles charged to the stage for loads with `is_chained`; `if_free_gain` = the role's predicted minus the role's
    predicted with `free = {stage}` (one extra `predict` call per stage); `from_target` when the stage has a store.
  - `chains`: for each role, the wave with the longest single wait; the chain of the latest-issued instruction that
    wait has an arc from.
  - `occupancy`: copied from `resources` when given (the entry of this kernel from `kforge/node/isa.py::resources`).

- [ ] **Step 4: Run** the tests. Expected: 7 passed.

- [ ] **Step 5: Checkpoint.** `uv run pytest -q` passes.

### Task 9: Page

**Files:**
- Create: `kforge/roofline/page.py`
- Test: `tests/test_roofline_page.py`

**Interfaces:**
- Consumes: the report dictionary (Task 8), `Timeline`, `Prediction`.
- Produces `def render(rep: dict, tl: Timeline, pred: Prediction, title: str) -> str` and
  `def render_untraced(kernels: list[str], title: str) -> str`.

- [ ] **Step 1: Write the failing tests**

```python
def test_page_is_self_contained_and_carries_the_report():
    html = render(REP, TL, PRED, "k1_i512_t1 · T1 · replay")
    assert "<title>k1_i512_t1 · T1 · replay</title>" in html
    assert "http://" not in html and "https://" not in html                 # no network: a local file
    assert "prefers-color-scheme: dark" in html and 'name="viewport"' in html
    data = json.loads(re.search(r'<script type="application/json" id="rep">(.*?)</script>', html, re.S).group(1).replace("<\\/", "</"))
    assert data == REP

def test_page_names_what_was_left_out():
    rep = dict(REP, skipped=[["SE0 SIMD1 slot2", "not fully stitched"]], unknown_opcodes=["x_frob"], bad_groups=1)
    html = render(rep, TL, PRED, "t")
    assert "not fully stitched" in html and "x_frob" in html and "barriers not replayed" in html

def test_text_from_the_trace_cannot_inject_markup():
    rep = json.loads(json.dumps(REP)); rep["kernel"] = "</script><b>x"
    assert "</script><b>x" not in render(rep, TL, PRED, "t")

def test_untraced_launches_get_a_line_not_a_page():           # Review Focus 5
    assert "not traced" in render_untraced(["kx0_s9"], "T64") and "kx0_s9" in render_untraced(["kx0_s9"], "T64")
```

- [ ] **Step 2: Run** `uv run pytest tests/test_roofline_page.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `render`.** One HTML string: an inline stylesheet with colour tokens for light and dark, the
  report and the two views' data as JSON in `<script type="application/json">` blocks (with `</` escaped), and one
  inline script that builds the DOM with `textContent` only. Sections, in order: title and facts (kernel, clock,
  share, waves, occupancy line); the top-down bar per role; the three levels and two gaps per role; the stage table
  (empirical, predicted, bound, reorderable, chained, if-free gain, source mark); the stage view (SVG: one row per
  stage, an empirical lane and a predicted lane, bars from `stage_spans`, arcs between stages for register, wait and
  LDS links, the LDS ones dashed and labelled "inferred"); the wave view (SVG per wave: one row per stage or native
  class, a tick per instruction, a bar per wait; pointing at an instruction highlights its producers and consumers;
  the chain behind the longest wait is highlighted on load); the longest-wait chain as text; the parameters; the
  notes (skipped waves, unknown opcodes, bad groups, missing waits, "the replay follows the recorded control flow").
  A second axis shows microseconds when the clock is known. Cap the wave view at the first 8 waves of each role and
  say how many are not drawn.

- [ ] **Step 4: Run** the tests. Expected: 4 passed.

- [ ] **Step 5: Look once.** Render the Task 8 fixture to `/tmp/roofline-sample.html`, open it in headless Chrome at
  1280 and at 400 pixels wide, in light and in dark, and fix what overlaps or is unreadable.

- [ ] **Step 6: Checkpoint.** `uv run pytest -q` passes.

### Task 10: Capture on the node, and the command

**Files:**
- Create: `kforge/node/inline.py`, `kforge/roofline/run.py`
- Modify: `ops/glm53moe/node_eval.py` (`build` at line 200, `PROFILERS` at line 578), `ops/glm53moe/node_profile_run.py`,
  `ops/glm53moe/op.toml` (`[node]`), `kforge/node/job.py:21` (`GPU_MODES`), `kforge/evaluate.py:16,135-142`,
  `kforge/dev.py:22,71-74`, `kforge/cli.py:309-320`, `kforge/profile.py:6`
- Test: `tests/test_roofline_capture.py`, and new cases in `tests/test_glm53moe.py`

**Interfaces:**
- Produces (node): `kforge/node/inline.py::chains(elf: Path, vaddrs: list[int], symbolizer: str) -> dict[int, list[tuple[str, int]]]`
  (frames outermost first; an address the tool cannot resolve is absent) and
  `parse(output: str, vaddrs: list[int]) -> dict[int, list[tuple[str, int]]]` for the tool's JSON output.
- Produces (op): `roofline(job, mods, floor) -> dict` registered as `PROFILERS["roofline"]`, returning
  `{"cand": {"case", "regime", "isa_same": bool, "debug_flag": str, "launches": [{"kernel", "dispatch", "dir", "waves"}],
  "untraced": [kernel], "error": str | None}, "artifacts": ["roofline_cand.tar"]}`. The node job copies
  `profile["artifacts"]` to the result's top-level `artifacts`.
- Produces (op): `node_profile_run.py <optests> <lib> <variant | floor[@gx]> <case> replay <replays>` and `... warm <calls>`.
- Produces (Mac): `kforge/evaluate.py::submit` fetches every name in `result["artifacts"]` from the job directory
  into `out_dir`; `kforge/roofline/run.py::build_pages(repo: Path, op: str, cand: Path, out_dir: Path, res: dict) -> list[Path]`.
- The tar holds `manifest.json` (the `cand` dictionary above plus `resources`), each launch directory, `inline.json`
  (`{"<vaddr>": [[file, line], ...]}`) and the `stats_*.csv` files.

- [ ] **Step 1: Write the failing tests**

```python
def test_inline_parse_orders_frames_outermost_first():
    out = json.dumps([{"Address": "0x5d40", "Symbol": [
        {"FunctionName": "ntload", "FileName": "/w/kernel.cu", "Line": 74, "Column": 1},
        {"FunctionName": "k2_body", "FileName": "/w/kernel.cu", "Line": 301, "Column": 9}]},
        {"Address": "0x5d44", "Symbol": [{"FunctionName": "??", "FileName": "??", "Line": 0, "Column": 0}]}])
    assert inline.parse(out, [0x5d40, 0x5d44]) == {0x5d40: [("/w/kernel.cu", 301), ("/w/kernel.cu", 74)]}

def test_submit_fetches_listed_artifacts(tmp_path):
    t = FakeTransport(result={"status": "ok", "evaluator_sha": SHA, "artifacts": ["roofline_cand.tar"]}, files={"roofline_cand.tar": b"TAR"})
    evaluate.submit(REPO, OP, HOST, "j1", "roofline", CAND, CAND, tmp_path, ["T1"], 1, poll_s=0, transport=t)
    assert (tmp_path / "roofline_cand.tar").read_bytes() == b"TAR"

def test_an_artifact_name_with_a_path_is_refused(tmp_path):
    t = FakeTransport(result={"status": "ok", "evaluator_sha": SHA, "artifacts": ["../x"]}, files={})
    assert evaluate.submit(REPO, OP, HOST, "j2", "roofline", CAND, CAND, tmp_path, ["T1"], 1, poll_s=0, transport=t)["status"] == "error"

def test_build_pages_writes_one_page_per_traced_launch(tmp_path):
    out = packed_job(tmp_path, launches=["k1_i512_t1", "k2_i512_n1"], untraced=["kx0_s9"])     # a tar made with write_launch
    pages = run.build_pages(REPO, "glm53moe", CAND, out, {"status": "ok", "profile": {"artifacts": ["roofline_cand.tar"]}})
    assert sorted(p.name for p in pages) == ["index.html", "k1_i512_t1.html", "k2_i512_n1.html"]
    assert "kx0_s9" in (out / "index.html").read_text() and (out / "report.json").exists()

def test_traced_build_with_another_instruction_stream_is_an_error():       # in tests/test_glm53moe.py, node_eval loaded by path
    assert NE.roofline_check("abc", "abd") == "the traced build's instruction stream differs from the timed build's (abc != abd)"
    assert NE.roofline_check("abc", "abc") is None

def test_runner_accepts_the_new_regimes():
    assert NE.regime_args("replay", {"roofline_replays": 6, "roofline_iteration": "[330-330]"}) == ("replay", 6, "[330-330]")
    assert NE.regime_args("first", {}) == ("once", 1, None) and NE.regime_args("warm", {"roofline_warm_calls": 40}) == ("warm", 40, "[40-40]")
    with pytest.raises(ValueError): NE.regime_args("fast", {})

def test_cli_has_the_mode_and_the_regime_flag():
    a = cli.parser().parse_args(["dev", "roofline", "c", "c", "--op", "glm53moe", "--host", "h", "--cases", "T1", "--regime", "first"])
    assert a.mode == "roofline" and a.regime == "first" and cli._profile_extra(a) == {"cases": ["T1"], "regime": "first"}
```

- [ ] **Step 2: Run** `uv run pytest tests/test_roofline_capture.py tests/test_glm53moe.py tests/test_cli.py -v`.
  Expected: the new tests FAIL.

- [ ] **Step 3: Implement `kforge/node/inline.py`.** `chains` runs
  `<symbolizer> --obj=<elf> --inlines --output-style=JSON` with the addresses on standard input and calls `parse`.
  The tool prints the innermost frame first: reverse it. Drop frames whose file is `??`.

- [ ] **Step 4: Change the op.**
  - `build(job, src_dir, source="kernel.cu", extra: tuple = ())`: `extra` is appended to the flags (so it is part of
    the build key), and a build with `extra` is not trimmed, because the symbolizer needs the device object.
  - `node_profile_run.py`: `replay <n>` builds the graph and replays it `n` times; `warm <n>` makes `n` eager calls on
    rotated weights; `floor@<gx>` passes `gx` to `Floor.read`.
  - `roofline(job, mods, floor)`: for the candidate only. Build the traced copy with the first flag of
    `cfg["roofline_debug_flags"]` (default `["-gline-tables-only"]`); stop with `roofline_check`'s message when the
    `isa_sha` differs. For each case of `_profile_cases(job)` and the regime in `job.extra`, run
    `rocprofv3 --att --att-library-path <cfg att_decoder> --att-activity 10 --kernel-include-regex <_kernels>
    [--kernel-iteration-range <range>] -d <dir> -- <runner>`. List every `ui_output_agent_*_dispatch_*` directory
    with its kernel (the `;` row of its `stats_*.csv`) and wave count; the candidate's kernels with no directory or
    no wave are `untraced`. Collect all code addresses, call `inline.chains` on the device object of the traced build
    (the first `*amdgcn*<arch>*` file with suffix `.out` or `.o` for which a known address resolves), write
    `inline.json`, `manifest.json`, and pack `roofline_cand.tar` into the job directory. A missing symbolizer or no
    resolvable address leaves `inline.json` empty and says so in `error`; it does not fail the job.
  - `op.toml [node]`: `roofline_debug_flags = ["-gline-tables-only"]`, `roofline_replays = 6`,
    `roofline_iteration = "[330-330]"`, `roofline_warm_calls = 40`.

- [ ] **Step 5: Wire the mode.** `GPU_MODES` gains `"roofline"`; `DEADLINE_S["roofline"] = 1800`; `submit` fetches
  artifacts after `result.json` (a name must match `[A-Za-z0-9_.-]+` and not start with a dot, else status `error`);
  `dev.MODES["roofline"] = "roofline"`; `dev._report` calls `run.build_pages` and logs each page path;
  `profile.MODES` gains `"roofline"` with a renderer that prints the manifest summary; the `dev` parser's `mode`
  choices gain `"roofline"` and `prof` gains `--regime` with choices `replay`, `warm`, `first` and default `replay`;
  `_profile_extra` copies it.

- [ ] **Step 6: Implement `run.build_pages`.** Unpack the tar into `out_dir` (refuse a member whose path leaves the
  directory), read `manifest.json` and `inline.json`, parse marks from `cand / "kernel.cu"`, and for each launch run
  `load_launch`, `label`, `unit_share`, `predict`, `report`, `render`. `active_units` for `unit_share` is the launch's
  grid capped at 256, read from `manifest["launches"][i].get("grid", 256)`. Write `<kernel>.html`, `report.json` (all
  reports) and `index.html` (links, untraced kernels, manifest facts). Copy the result under
  `dev/<op>/roofline/<build sha16>-<case>-<regime>/`.

- [ ] **Step 7: Run** `uv run pytest -q`. Expected: all pass, the 163 older tests included.

- [ ] **Step 8: Checkpoint.** List changed files; `uv run kforge dev roofline --help` shows the mode and `--regime`.

### Task 11: Marks in the MoE kernel

**Files:**
- Modify: `ops/glm53moe/checkpoints/04-expert-major/kernel.cu` (comments only)
- Test: `tests/test_glm53moe.py`

**Interfaces:**
- Consumes: `parse_marks` (Task 4).
- Produces: stage names used by the acceptance checks: in `k1_*` and `kx1` `args`, `routing`, `x-to-lds`, `weights`,
  `mfma`, `act`, `h-store`; in `k2_*` and `kx2` `args`, `routing`, `h-to-lds`, `weights`, `mfma`, `result-store`; in
  `kx0` `worklist`; in `kx3` `sum`; in `kread_*` `weights`. `weights` is `cold`; `routing` and the LDS stages are `hot`.
  One `// @loop tile` per kernel around its tile loop.

- [ ] **Step 1: Write the failing test**

```python
def test_checkpoint_marks_parse_and_cover_every_kernel():
    src = (REPO / "ops/glm53moe/checkpoints/04-expert-major/kernel.cu").read_text()
    names = {m.name for m in parse_marks("kernel.cu", src) if m.kind == "stage"}
    assert {"args", "routing", "x-to-lds", "h-to-lds", "weights", "mfma", "act", "h-store", "result-store", "worklist", "sum"} <= names
    assert sum(m.kind == "loop" for m in parse_marks("kernel.cu", src)) >= 4
```

- [ ] **Step 2: Run** `uv run pytest tests/test_glm53moe.py -k marks -v`. Expected: FAIL (no marks).

- [ ] **Step 3: Add the marks.** Read each kernel body and put `// @stage` ... `// @end` around the statements of each
  stage, at the call sites of `ntload`, `mfma16` and the LDS accesses, not inside those helpers. Change no code token.

- [ ] **Step 4: Prove nothing but comments changed:** `git diff -U0 ops/glm53moe/checkpoints/04-expert-major/kernel.cu | grep '^[+-]' | grep -v '^[+-][+-]' | grep -v -E '^\+\s*// @(stage|role|loop|end)'`
  prints nothing. (The op is untracked: compare with a copy taken before the edit instead of `git diff`.)

- [ ] **Step 5: Run** the test and `uv run pytest -q`. Expected: pass.

### Task 12: First GPU session: the two unverified points, and calibration

**Files:**
- Modify: `ops/glm53moe/op.toml` (`roofline_debug_flags`, `roofline_iteration`), `knowledge/machines/gfx950.toml`
- Create: `kforge/roofline/fit.py`, `tests/test_roofline_fit.py`, `dev/glm53moe/roofline/CALIBRATION.md` (the record)

**Interfaces:**
- Produces: `fit.py::fit_memory(samples: list[tuple[Launch, Timeline, float]], model: Model) -> Model` (grid search over
  `unit_bytes_per_us`, `load_window`, `first_load_ns`, `load_latency_ns`, `load_gap_ns`; minimises the mean relative
  error of predicted against empirical mean wave lifetime) and `fit.py::error(samples, model) -> float`.

- [ ] **Step 1: GATE.** Ask Dung, with options, for one MI355X GPU on a named node for about 20 minutes, and whether
  the container may be started. Do not continue without his go. Run `gpuwho` as its own step before each job.

- [ ] **Step 2: Write and run the fit test without a GPU.** Generate three synthetic launches with a known model through
  `predict` (their "empirical" times are the predicted ones), start `fit_memory` from a model with
  `unit_bytes_per_us` and `first_load_ns` doubled, and assert `error(samples, fitted) < 0.02`.

- [ ] **Step 3: Check the debug flag (node, no GPU).** `uv run kforge dev compile` builds; then on the node build the
  traced copy and compare: the timed and traced `insn_sha` (`kforge/node/inline.py`: the device instructions alone,
  without directives, labels and debug sections; `isa_sha` differs for every line-table build and is only recorded)
  must be equal, and `llvm-symbolizer --inlines` on a load's address in the linked `.out` must print two frames
  (`ntload`, then its caller); the capture also checks that the chains reproduce the decoder's own source lines
  (manifest `inline_match`, at least 0.9). If `-gline-tables-only` fails either test, try `-gmlt`, then `-g1`.
  If no flag gives inline chains with an unchanged instruction stream, keep a line-table flag whose instruction stream
  is unchanged and drop only the inline chains: the page then says "stages by innermost line", and marks inside the
  helpers give the stages (move the marks of Task 11 there). `roofline_debug_flags = []` is the last resort, only when
  every line-table flag changes the instruction stream: then no line, and so no stage, is known. Write the result to
  `CALIBRATION.md`.

- [ ] **Step 4: Check the replay regime (GPU, 2 runs).** Run `kforge dev roofline CAND CAND --cases T1 --regime replay`.
  Pass: the manifest lists `k1_*` and `k2_*` with waves and the page's clock is within 3 % of the `amd-smi` clock.
  If the iteration range selects nothing, read rocprofv3's own count of dispatches in its log and correct
  `roofline_iteration`. If a replayed graph cannot be traced at all, set the default regime to `warm` in `cli.py` and
  record it.

- [ ] **Step 5: Capture the pure read (GPU, 12 runs).** `floor@256`, `floor@512`, `floor@1024`, `floor@2048` at cases
  T1, T4 and T16, regime of Step 4. Keep the six with gx 256 and 1024 for fitting; hold out gx 512 and 2048. A case
  names the pure read with the alias form, e.g. `kforge dev roofline CAND CAND --cases T1::floor@512,T4::floor@512`
  (one job per case; the pages go to `dev/glm53moe/roofline/<build>-<case>-<regime>-floor@512/`).

- [ ] **Step 6: Fit and report.** Run `fit_memory` on the six, write the fitted values with source
  `pure read, <node>, <date>` into `gfx950.toml`, and write to `CALIBRATION.md` the error on the fitting set and on
  the hold-out. Target: hold-out error within 15 %. If it is not, write what the residuals show (which configurations,
  which direction) and stop: do not add parameters to make it fit.

- [ ] **Step 7: Checkpoint.** `uv run pytest -q` passes. Report to Dung: flag chosen, regime chosen, hold-out error,
  GPU minutes used.

### Task 13: Second GPU session: the MoE pages and the known answers

**Files:**
- Create: `dev/glm53moe/roofline/ACCEPTANCE.md`

- [ ] **Step 1: GATE.** Ask Dung for one MI355X GPU for about 15 minutes. Run `gpuwho` first.

- [ ] **Step 2: Capture (6 runs).** Checkpoint `04-expert-major`, cases T1, T16, T64, regimes `first` and the default.

- [ ] **Step 3: Check each acceptance item of the spec and write the result, with the page's number beside
  HEADROOM.md's, into `ACCEPTANCE.md`:**
  1. a page for every launch with waves; untraced launches listed; `isa_same` true;
  2. regime `first`, T1: first data-carrying load arrives about 1.0 us after issue in `k1` and `k2`; `k1` top-down
     about 36 % stalled at issue and 38 % waiting for data; T64: `kx1`'s `sync` stage time per tile;
  3. the pure-read hold-out error from Task 12;
  4. per role of each MoE kernel: prediction error, and unexplained time by stage;
  5. `uv run pytest -q` passes;
  6. T1, `k2`: the printed chain reads arguments, routing table, weights; the unknown-opcode list.
  A number that differs from HEADROOM.md is acceptable when the page shows why; write the reason.

- [ ] **Step 4: Show Dung.** Publish the T1 `k1` and `k2` pages and the T64 `kx1` page as private pages when he asks
  for them, and give him `ACCEPTANCE.md`'s findings in a short message: what reproduced, what did not, the largest
  unexplained stages, and what the model lacks.

---

## Self-review notes

- Spec coverage: capture (Task 10, 12), timeline and arcs (Tasks 1 to 5), model (6), predictor and roof (7), diff
  with the three LEO ideas (8), page (9), calibration (12), acceptance (13), marks (4, 11). The regime, unit and
  untraced-launch rules of the spec are in Tasks 10 and 12.
- Not in this plan, by the spec: prediction from compiled code, the agent tool, automatic re-fitting, gfx942.
