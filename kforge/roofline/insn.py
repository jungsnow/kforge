"""Per-instruction rules read from the instruction text (gfx9 assembly as the trace decoder prints it): the row an
instruction is drawn in, the bytes one memory instruction moves, and the registers it writes and reads.

The register rule is the one LEO's `binary/disasm/amd.py` uses for gfx942: the first operand is written and the others
are read, with the exceptions listed in `defs_uses`."""
from __future__ import annotations

import re

ROWS = ("wait", "barrier", "mfma", "lds", "memory", "alu", "control")
LANES = 64
KNOWN = ("v_", "s_", "ds_", "global_", "buffer_", "flat_", "scratch_")
MEMORY = ("global_", "buffer_", "flat_", "scratch_", "s_load", "s_buffer_load")
CONTROL = ("s_cbranch", "s_branch", "s_endpgm", "s_nop", "s_sleep")
NO_SCC = ("s_mov", "s_cmov", "s_load", "s_set", "s_get", "s_cselect", "s_mul_", "s_bfm", "s_pack", "s_sext",
          "s_brev", "s_sendmsg", "s_dcache", "s_icache")
REG = re.compile(r"^[-!|~]*(?:abs\(|neg\(|sext\()?(?:([vsa])(\d+)|([vsa])\[(\d+):(\d+)\]|(vcc|exec|scc|m0)(?:_lo|_hi)?)"
                 r"[|)]*$")


def _mnemonic(text: str) -> str:
    return text.split(None, 1)[0] if text.strip() else ""


def row_of(text: str) -> str:
    m = _mnemonic(text)
    if m.startswith("s_waitcnt"):
        return "wait"
    if m.startswith("s_barrier"):
        return "barrier"
    if m.startswith("v_mfma"):
        return "mfma"
    if m.startswith("ds_"):
        return "lds"
    if m.startswith(MEMORY):
        return "memory"
    if m.startswith(CONTROL):
        return "control"
    return "alu"


def mem_kind(text: str) -> str | None:
    """"load" or "store" for a memory or LDS instruction (atomics count as stores), else None."""
    m, row = _mnemonic(text), row_of(text)
    if row not in ("memory", "lds"):
        return None
    if "atomic" in m or "_store" in m or m.startswith(("ds_write", "ds_store")) or (row == "lds" and "_add_" in m):
        return "store"
    return "load"


def _width(m: str) -> int:
    if (x := re.search(r"dwordx(\d+)", m)):
        return 4 * int(x.group(1))
    if "dword" in m:
        return 4
    if "short" in m or "d16" in m:
        return 2
    if "byte" in m:
        return 1
    if (x := re.search(r"_b(\d+)$", m)):
        return int(x.group(1)) // 8
    return 4


def bytes_moved(text: str) -> int:
    """Bytes one memory instruction moves for 64 active lanes (a scalar load once); 0 for every other row."""
    if row_of(text) != "memory":
        return 0
    m = _mnemonic(text)
    return _width(m) if m.startswith(("s_load", "s_buffer_load")) else LANES * _width(m)


def _operands(text: str) -> list[str]:
    rest = text.strip().split(None, 1)
    if len(rest) < 2:
        return []
    out, depth, cur = [], 0, ""
    for ch in rest[1]:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [o.strip() for o in out]


def _regs(operand: str) -> set[str]:
    """Registers named by one operand; modifiers (`offset:16`, `row_shr:1`, `off`) and constants name none."""
    out = set()
    for tok in operand.split():
        m = REG.match(tok)
        if not m:
            continue
        if m.group(1):
            out.add(f"{m.group(1)}{m.group(2)}")
        elif m.group(3):
            out.update(f"{m.group(3)}{i}" for i in range(int(m.group(4)), int(m.group(5)) + 1))
        else:
            out.add(m.group(6))
    return out


def defs_uses(text: str) -> tuple[frozenset[str], frozenset[str], bool]:
    """(registers written, registers read, rule known). Register names: v<n>, s<n>, a<n>, scc, vcc, exec, m0."""
    m = _mnemonic(text)
    ops = [_regs(o) for o in _operands(text)]
    first = ops[0] if ops else set()
    rest = set().union(*ops[1:]) if len(ops) > 1 else set()
    known = m.startswith(KNOWN)
    row = row_of(text)
    if not known:
        return frozenset(first), frozenset(rest), False
    d, u = set(first), set(rest)
    returns = "_rtn" in m or (row == "memory" and "atomic" in m and re.search(r"\b(glc|sc0)\b", text))
    if mem_kind(text) == "store" and not returns:
        d, u = set(), first | rest
    elif m.startswith(("s_cmp", "s_bitcmp")):
        d, u = {"scc"}, first | rest
    elif m.startswith("v_cmp") and m.endswith("_e32"):
        d, u = {"vcc"} | ({"exec"} if m.startswith("v_cmpx") else set()), (first - {"vcc"}) | rest
    elif row in ("wait", "barrier"):
        d, u = set(), set()
    elif row == "memory" and ("_lds_" in m or re.search(r"\blds\b", text)):
        d, u = set(), first | rest | {"m0"}        # a load straight into LDS: the first operand is an address
    elif m.startswith("s_setpc"):
        d, u = set(), first | rest
    elif m.startswith(("s_cbranch", "s_branch", "s_endpgm", "s_nop", "s_sleep")):
        d, u = set(), first | rest
    if m.startswith("s_cbranch_scc"):
        u.add("scc")
    elif m.startswith("s_cbranch_vcc"):
        u.add("vcc")
    elif m.startswith("s_cbranch_exec"):
        u.add("exec")
    if m.startswith("v_writelane") or m.endswith("_dpp"):
        u |= first
    if m.startswith("s_") and row == "alu" and not m.startswith(NO_SCC + ("s_cmp", "s_bitcmp")):
        d.add("scc")
    if m.startswith(("s_cmov", "s_cselect", "s_addc", "s_subb")):
        u.add("scc")
    if m.startswith("v_cndmask"):
        u.add("vcc")
    if m.startswith("s_") and "saveexec" in m:
        d.add("exec")
        u.add("exec")
    if m.startswith("v_") and ("_co_" in m or m.startswith(("v_addc", "v_subb", "v_div_scale"))) and len(ops) > 1:
        d |= ops[1]                     # the carry-out operand (VOP3b) is written, not read
        u = (u - ops[1]) | set().union(*ops[2:]) if len(ops) > 2 else u - ops[1]
    return frozenset(d), frozenset(u), True
