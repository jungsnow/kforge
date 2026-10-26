"""Steering input from a person: ideas (one attempt each), notes (shown in every prompt) and kernels to try."""
from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

KINDS = ("idea", "note", "try")


@dataclass(frozen=True)
class Item:
    id: str
    kind: str
    text: str
    file: str | None   # name of the copied kernel inside inbox/ (kind "try")
    ts: str
    waive: str | None = None   # the operator's reason to judge a "try" without the per-line complexity bar


def add(run_dir: Path, kind: str, text: str, file: Path | None = None, waive: str | None = None) -> Path:
    if kind not in KINDS:
        raise ValueError(f"inbox kind {kind!r} not in {KINDS}")
    box = Path(run_dir) / "inbox"
    box.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    item_id = f"{ts}-{kind}-{uuid.uuid4().hex[:4]}"
    copied = None
    if file is not None:
        copied = f"{item_id}{Path(file).suffix}"
        shutil.copyfile(file, box / copied)
    path = box / f"{item_id}.json"
    path.write_text(json.dumps({"kind": kind, "text": text, "file": copied, "ts": ts, "waive": waive}))
    return path


def items(run_dir: Path) -> list[Item]:
    box = Path(run_dir) / "inbox"
    out = []
    for p in sorted(box.glob("*.json")) if box.exists() else []:
        d = json.loads(p.read_text())
        out.append(Item(id=p.stem, kind=d["kind"], text=d["text"], file=d.get("file"), ts=d["ts"],
                        waive=d.get("waive")))
    return out
