"""Stage, role and loop marks: comments in the kernel source, so they cannot change the build.

    // @stage <name> [cold|hot]    opens a stage (cold: its bytes come from memory; hot: expected in L2)
    // @role <name>                names the waves that run the marked code
    // @loop <name>                numbers the passes of a loop
    // @end                        closes the innermost open mark

A mark's range is the lines from the mark to its `@end`, inclusive. An instruction's inline chain (outermost frame
first) picks the mark: the first frame that lies in a range of the kind, and in that frame the innermost range. So a
mark around a call site names the helper code inlined there, and a mark inside a helper is the default."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

LINE = re.compile(r"^\s*//\s*@(stage|role|loop|end)\b(.*)$")
NAME = re.compile(r"[a-z0-9][a-z0-9-]*")


class MarkError(ValueError):
    pass


@dataclass(frozen=True)
class Mark:
    kind: str           # "stage" | "role" | "loop"
    name: str
    file: str
    first: int
    last: int
    mem: str | None


def parse_marks(file: str, source: str) -> list[Mark]:
    out, open_ = [], []

    def bad(line: int, why: str):
        raise MarkError(f"{file}:{line}: {why}")

    for no, text in enumerate(source.splitlines(), 1):
        m = LINE.match(text)
        if not m:
            continue
        kind, args = m.group(1), m.group(2).split()
        if kind == "end":
            if not open_:
                bad(no, "@end with no open mark")
            k, name, first, mem = open_.pop()
            if args and args != [name]:
                bad(no, f"@end {' '.join(args)} closes @{k} {name} (opened at line {first})")
            out.append(Mark(k, name, file, first, no, mem))
            continue
        if not args or not NAME.fullmatch(args[0]):
            bad(no, f"@{kind} needs a name of lower-case letters, digits and '-': {m.group(2).strip()!r}")
        mem = None
        if len(args) > 1:
            if kind != "stage" or len(args) > 2 or args[1] not in ("cold", "hot"):
                bad(no, f"@{kind} {args[0]}: unexpected {' '.join(args[1:])!r} (only a stage takes 'cold' or 'hot')")
            mem = args[1]
        open_.append((kind, args[0], no, mem))
    if open_:
        k, name, first, _ = open_[-1]
        bad(first, f"@{k} {name} is never closed by @end")
    return sorted(out, key=lambda mk: (mk.first, -mk.last))


def find(frames: list[tuple[str, int]], marks: list[Mark], kind: str) -> Mark | None:
    """The mark of `kind` for an instruction whose inline chain is `frames` (outermost first), or None."""
    for file, line in frames:
        base = os.path.basename(file)
        hits = [mk for mk in marks
                if mk.kind == kind and os.path.basename(mk.file) == base and mk.first <= line <= mk.last]
        if hits:
            return min(hits, key=lambda mk: mk.last - mk.first)
    return None
