import pytest

from kforge.roofline.insn import ROWS, bytes_moved, defs_uses, mem_kind, row_of


@pytest.mark.parametrize("text, row", [
    ("s_waitcnt vmcnt(3)", "wait"), ("s_barrier", "barrier"),
    ("v_mfma_f32_16x16x32_bf16 v[66:69], v[70:73], v[66:69], 0", "mfma"),
    ("ds_read_b128 v[70:73], v41", "lds"), ("ds_write_b64 v3, v[106:107] offset:542", "lds"),
    ("global_load_dwordx4 v[2:5], v[6:7], off offset:16", "memory"), ("global_store_dword v1, v2, s[2:3]", "memory"),
    ("s_load_dwordx2 s[12:13], s[0:1], 0x40", "memory"), ("s_cbranch_vccnz 1456", "control"), ("s_endpgm", "control"),
    ("v_pk_fma_f32 v[66:67], v[42:43], v[24:25], 0 op_sel_hi:[0,1,0]", "alu"), ("s_add_i32 s6, s2, 1", "alu")])
def test_row(text, row):
    assert row_of(text) == row and row in ROWS


def test_bytes():
    assert bytes_moved("global_load_dwordx4 v[2:5], v[6:7], off") == 1024
    assert bytes_moved("global_load_dword v4, v[4:5], off") == 256
    assert bytes_moved("s_load_dwordx2 s[12:13], s[0:1], 0x40") == 8
    assert bytes_moved("ds_read_b128 v[70:73], v41") == 0 and bytes_moved("v_add_f32 v1, v2, v3") == 0
    assert bytes_moved("global_load_ubyte v1, v[2:3], off") == 64 and bytes_moved("buffer_store_short v1, v2") == 128


def test_mem_kind():
    assert mem_kind("global_load_dword v4, v[4:5], off") == "load"
    assert mem_kind("s_load_dword s0, s[0:1], 0x0") == "load"
    assert mem_kind("global_store_dword v1, v2, s[2:3]") == "store" and mem_kind("ds_write_b64 v3, v[6:7]") == "store"
    assert mem_kind("ds_read_b128 v[70:73], v41") == "load" and mem_kind("v_add_f32 v1, v2, v3") is None


def V(*n):
    return frozenset(f"v{i}" for i in n)


def S(*n):
    return frozenset(f"s{i}" for i in n)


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
    ("s_waitcnt lgkmcnt(0)", frozenset(), frozenset()), ("s_barrier", frozenset(), frozenset()),
    ("global_store_dword v1, v2, s[2:3]", frozenset(), V(1, 2) | S(2, 3)),
    ("v_cndmask_b32_e32 v1, v2, v3, vcc", V(1), V(2, 3) | {"vcc"}),
    ("s_cselect_b64 s[4:5], -1, 0", S(4, 5), frozenset({"scc"})),        # reads SCC, does not write it
    ("s_mul_i32 s4, s5, s6", S(4), S(5, 6)),
    ("v_mov_b32_dpp v1, v2 row_shr:1", V(1), V(1, 2)),
    ("v_add_f32_e64 v1, -v2, |v3|", V(1), V(2, 3)),
    ("s_cbranch_execz 77", frozenset(), frozenset({"exec"})),
    ("s_and_saveexec_b64 s[4:5], vcc", S(4, 5) | {"scc", "exec"}, frozenset({"vcc", "exec"})),
    ("v_add_co_u32_e32 v1, vcc, v2, v3", V(1) | {"vcc"}, V(2, 3)),
    ("v_mov_b32 v1, vcc_lo", V(1), frozenset({"vcc"})),
    ("global_atomic_add v2, v2, v3, s[48:49] offset:4 sc0", V(2), V(2, 3) | S(48, 49)),     # sc0: returns (gfx94x)
    ("global_atomic_add_x2 v3, v[2:3], s[48:49] offset:8", frozenset(), V(2, 3) | S(48, 49))])
def test_defs_uses(text, d, u):
    assert defs_uses(text) == (d, u, True)


def test_unknown_opcode_uses_the_default_rule():              # Review Focus 2
    assert defs_uses("x_frob v1, v2, 7") == (V(1), V(2), False)
