"""The machine model: one TOML file of parameters (`knowledge/machines/<arch>.toml`), each with its value, unit, kind,
meaning, source and date. A `cycles` parameter scales with the core clock; a `time` parameter (ns, bytes per us) does
not and is converted with the trace's own clock."""
from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass
from pathlib import Path

KINDS = ("cycles", "time", "count")
FIELDS = ("name", "value", "unit", "kind", "means", "source", "date")


@dataclass(frozen=True)
class Param:
    name: str
    value: float | tuple[float, ...]
    unit: str
    kind: str
    means: str
    source: str
    date: str
    from_target: bool = False


@dataclass
class Model:
    arch: str
    params: dict[str, Param]

    def value(self, name: str):
        return self.params[name].value

    def cycles(self, name: str, cycles_per_us: float) -> float:
        """The parameter in core cycles: a `time` value in ns becomes cycles at the trace's clock."""
        p = self.params[name]
        if p.kind == "cycles":
            return p.value
        if p.unit != "ns":
            raise ValueError(f"{name}: {p.unit!r} is not a time in ns")
        return p.value * cycles_per_us / 1000.0

    def bytes_per_cycle(self, name: str, cycles_per_us: float) -> float:
        p = self.params[name]
        if p.unit != "bytes per us":
            raise ValueError(f"{name}: {p.unit!r} is not a rate in bytes per us")
        return p.value / cycles_per_us

    def replace(self, **values) -> "Model":
        params = dict(self.params)
        for k, v in values.items():
            params[k] = dataclasses.replace(params[k], value=tuple(v) if isinstance(v, (list, tuple)) else v)
        return Model(self.arch, params)


def _param(i: int, t: dict) -> Param:
    name = t.get("name") or f"param #{i + 1}"
    for f in FIELDS:
        v = t.get(f)
        if v is None or v == "" or v == []:
            raise ValueError(f"{name}: field {f!r} is missing or empty")
    for f in FIELDS[2:]:
        if not isinstance(t[f], str):
            raise ValueError(f"{name}: field {f!r} must be a string")
    if t["kind"] not in KINDS:
        raise ValueError(f"{name}: kind {t['kind']!r} is not one of {', '.join(KINDS)}")
    v = t["value"]
    nums = v if isinstance(v, list) else [v]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in nums):
        raise ValueError(f"{name}: value {v!r} is not a number or a list of numbers")
    if not isinstance(t.get("from_target", False), bool):
        raise ValueError(f"{name}: from_target must be true or false")
    return Param(name, tuple(v) if isinstance(v, list) else v, t["unit"], t["kind"], t["means"], t["source"],
                 t["date"], t.get("from_target", False))


def load_model(path: Path) -> Model:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    params = [_param(i, t) for i, t in enumerate(data.get("param", []))]
    seen = set()
    for p in params:
        if p.name in seen:
            raise ValueError(f"{p.name}: defined twice in {path}")
        seen.add(p.name)
    if not data.get("arch"):
        raise ValueError(f"{path}: no arch")
    return Model(data["arch"], {p.name: p for p in params})
