"""The run's records: attempts.jsonl (everything), results.tsv (one line per attempt), graveyard.md, state.json."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

TSV_FIELDS = ("id", "beam", "parent", "verdict", "objective", "dlines", "cost_usd", "idea")

DEFAULT_STATE = {
    "next": 1,                 # next attempt number
    "incumbent": None,         # {"id", "dir", "sha"}
    "swrr": {},                # smooth weighted round-robin state per beam
    "noise": {},               # case -> relative noise from the A/A calibration
    "expanded": {},            # attempt id -> times used as a near-miss parent
    "inbox_done": [],          # inbox item ids already consumed
    "promotions": 0,
    "since_promotion": 0,      # attempts since the last promotion (stall detection)
}


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _tsv_cell(row: dict, key: str) -> str:
    v = row.get(key)
    if v is None:
        return ""
    if key == "objective":
        return f"{v:+.2%}"
    return " ".join(str(v).split())


class Ledger:
    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def state(self) -> dict:
        path = self.dir / "state.json"
        saved = json.loads(path.read_text()) if path.exists() else {}
        return {**json.loads(json.dumps(DEFAULT_STATE)), **saved}

    def save_state(self, state: dict) -> None:
        with self._lock:
            write_atomic(self.dir / "state.json", json.dumps(state, indent=1, sort_keys=True))

    def update_state(self, fn) -> dict:
        with self._lock:
            s = self.state()
            fn(s)
            self.save_state(s)
            return s

    def next_id(self) -> str:
        holder = {}

        def take(s):
            holder["n"] = s["next"]
            s["next"] += 1

        self.update_state(take)
        return f"{holder['n']:04d}"

    def append(self, row: dict) -> None:
        with self._lock:
            with open(self.dir / "attempts.jsonl", "a") as f:
                f.write(json.dumps(row, sort_keys=True, default=str) + "\n")
            tsv = self.dir / "results.tsv"
            new = not tsv.exists()
            with open(tsv, "a") as f:
                if new:
                    f.write("\t".join(TSV_FIELDS) + "\n")
                f.write("\t".join(_tsv_cell(row, k) for k in TSV_FIELDS) + "\n")

    def rows(self) -> list[dict]:
        path = self.dir / "attempts.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def bury(self, row: dict) -> None:
        why = "; ".join(row.get("reasons") or []) or "no reason recorded"
        self.bury_lines([f"- [{row['id']}] ({row.get('beam', '?')}) {' '.join(str(row.get('idea', '')).split())} "
                         f"— {row['verdict']}: {why}"])

    def bury_lines(self, lines: list) -> None:
        with self._lock:
            path = self.dir / "graveyard.md"
            if not path.exists():
                path.write_text("# Graveyard\n\nIdeas that failed, with the evidence. Retry one only if you can "
                                "say why the evidence no longer applies.\n\n")
            with open(path, "a") as f:
                f.writelines(ln.rstrip("\n") + "\n" for ln in lines)
