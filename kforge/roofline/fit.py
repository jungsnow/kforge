"""Fit the memory-stream parameters of the machine model on traced launches of the pure read (milestone 1: by hand,
once; the MoE kernels are never fitted).

The quantity compared is the launch's time on the traced unit: per batch of overlapping waves, from the first
instruction of its first wave to the last instruction of its last wave, in the trace and in the replay (what the
page shows as empirical and predicted). It leaves out the time between a wave's dispatch and its first instruction,
which the model has no parameter for. The error of a set of launches is the mean, over launches, of
|predicted - empirical| / empirical. The fit is a coordinate search over multiplicative grids that narrow round by
round; it changes no other parameter and adds none.

The mean span of a launch's waves is reported beside it and never fitted. With one workgroup on the unit the two are
the same. With several they are not: the replay shares the unit's stream evenly among them, the hardware (MI325X,
2026-11-25) serves them largely one after another, so the waves' own spans say how the stream is divided, not how
fast it is.

A sample is (launch, timeline, share). A float share is used as it is. An int is the number of units that stream at
once, and ("grid", workgroups, bytes per workgroup) is a whole launch: the share then follows the model that is being
tried (predict.unit_share, predict.stream_shares), so a launch on every unit of the chip measures the chip rate and
says nothing about a unit alone. `identified` names the parameters the samples can tell apart.

    python -m kforge.roofline.fit --model knowledge/machines/mi325x.toml --fit JOB_DIR... [--holdout JOB_DIR...]
                                  [--write --node g28]

A job directory is what `kforge dev roofline` leaves for a pure-read case (dev/<op>/roofline/<tag>/).

The latencies are read, not fitted: the first vector load of the earliest wave on the traced unit has nothing queued
ahead of it, so the stalled wait that covers it gives the unloaded latency (MI355X median 480 ns, MI325X 420 ns over
13 and 12 captures). Fitted to launch times, the latencies traded against the rates and came out at 1.45 and 1.93 us
(2026-11-25), compensating a stream that served loads during their latency."""
from __future__ import annotations

import argparse
import datetime
import json
import re
import tempfile
from pathlib import Path

from .insn import mem_kind
from .model import Model, load_model
from .predict import clock, group_bytes, predict, stream_shares, unit_share
from .timeline import Timeline, label
from .trace import Launch, load_launch

PARAMS = ("unit_bytes_per_us", "chip_bytes_per_us", "load_window", "load_gap_ns")       # fitted
LATENCIES = ("first_load_ns", "load_latency_ns")                                        # read from the traces
FACTORS = (0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5, 2.0)
TARGET = 0.15            # mean hold-out error the design asks for
MOVES = 0.001            # a parameter is identified when a small move either way raises the mean error by this much


def share_of(sample: tuple, model: Model):
    launch, _, s = sample
    if isinstance(s, tuple) and s and s[0] == "grid":
        units = int(model.value("units")) if "units" in model.params else 256
        return stream_shares(model, s[1], units, s[2])
    if isinstance(s, int) and not isinstance(s, bool):
        return unit_share(model, clock(launch), s)
    return float(s)


def spans(launch: Launch, tl: Timeline, model: Model, share) -> tuple[float, float, float, float]:
    """(empirical, predicted) time of the launch on the traced unit, then (empirical, predicted) mean instruction span
    of its waves; in cycles. The first pair is per batch, first instruction to last, averaged over the batches."""
    p = predict(tl, launch, model, share)
    emp, pred, wemp, wpred = [], [], [], []
    for batch in tl.batches:
        ws = [i for i in batch if tl.waves[i].wave.events]
        if not ws:
            continue
        ev = [tl.waves[i].wave.events for i in ws]
        emp.append(max(e[-1].end for e in ev) - min(e[0].start for e in ev))
        pred.append(max(p.end[i][-1] for i in ws) - min(p.start[i][0] for i in ws))
        wemp += [e[-1].end - e[0].start for e in ev]
        wpred += [p.end[i][-1] - p.start[i][0] for i in ws]
    n, w = len(emp) or 1, len(wemp) or 1
    return sum(emp) / n, sum(pred) / n, sum(wemp) / w, sum(wpred) / w


def lifetimes(launch: Launch, tl: Timeline, model: Model, share) -> tuple[float, float]:
    """(empirical, predicted) time of the launch on the traced unit, in cycles."""
    return spans(launch, tl, model, share)[:2]


def errors(samples: list[tuple], model: Model) -> list[tuple[float, float, float, float]]:
    """(empirical time, predicted time, its signed relative error, the same error of the mean wave span) of every
    sample."""
    out = []
    for s in samples:
        emp, pred, wemp, wpred = spans(s[0], s[1], model, share_of(s, model))
        out.append((emp, pred, (pred - emp) / emp if emp else 0.0, (wpred - wemp) / wemp if wemp else 0.0))
    return out


def error(samples: list[tuple], model: Model) -> float:
    errs = [abs(r[2]) for r in errors(samples, model)]
    return sum(errs) / len(errs) if errs else 0.0


def _candidates(name: str, value, spread: float) -> list:
    if name == "load_window":
        v = int(value)
        return sorted({max(1, v + d) for d in (-4, -2, -1, 0, 1, 2, 4)})
    return sorted({value * (f ** spread) for f in FACTORS})


def first_latency_ns(samples: list[tuple], issue_cycles: float = 0.0) -> tuple[float, int] | None:
    """(median latency in ns, captures) of the first vector load of the earliest wave on each sample's traced unit,
    where the wait that covers it stalled: a load with nothing queued ahead of it. The latency counts from the end
    of the load's issue (`issue_cycles` after its start), as the replay does."""
    got = []
    for launch, tl, _ in samples:
        waves = [lab for lab in tl.waves if lab.wave.events]
        if not waves or not launch.cycles_per_us:
            continue
        lab = min(waves, key=lambda x: x.wave.events[0].start)
        ev = lab.wave.events
        first = next((e for e, r in enumerate(lab.rows) if r == "memory" and not
                      launch.code[ev[e].code].text.startswith(("s_load", "s_buffer_load"))
                      and mem_kind(launch.code[ev[e].code].text) == "load"), None)
        cover = [a.dst for a in lab.waits if a.src == first] if first is not None else []
        if cover and ev[min(cover)].dur > 8:
            got.append((ev[min(cover)].end - ev[first].start - issue_cycles) * 1000.0 / launch.cycles_per_us)
    if not got:
        return None
    got.sort()
    mid = len(got) // 2
    return (got[mid] if len(got) % 2 else (got[mid - 1] + got[mid]) / 2), len(got)


def fit_memory(samples: list[tuple], model: Model, rounds: int = 4) -> Model:
    """The model with PARAMS chosen to minimise `error` on the samples, everything else unchanged."""
    best, best_err = model, error(samples, model)
    for r in range(rounds):
        spread = 1.0 / (2 ** r)           # the grid narrows: x0.5..x2, then x0.71..x1.41, ...
        for name in PARAMS:
            for v in _candidates(name, best.params[name].value, spread):
                m = best.replace(**{name: v})
                e = error(samples, m)
                if e < best_err - 1e-12:
                    best, best_err = m, e
    return best


def identified(samples: list[tuple], model: Model) -> dict[str, bool]:
    """Per fitted parameter: do the samples pin its value? Yes when moving it a little either way (the load window by
    one, the others by 10 %) makes the fit error worse on both sides. A parameter on a plateau keeps the value it
    had, and the fit says nothing about it: MI355X pure reads cannot tell a window of 7 from 8 (their kernel keeps 8
    loads in flight), MI325X ones give the same error for any window from 3 to 8."""
    base = error(samples, model)
    out = {}
    for name in PARAMS:
        v = model.params[name].value
        tries = [max(1, int(v) - 1), int(v) + 1] if name == "load_window" else [v * 0.9, v * 1.1]
        worse = [error(samples, model.replace(**{name: x})) > base + MOVES for x in tries if x != v]
        out[name] = bool(worse) and all(worse)
    return out


# -- job directories -------------------------------------------------------------------------------------------------
def load_job(job_dir: Path, model: Model, fixed: bool = False) -> list[tuple[str, tuple]]:
    """[(label, sample)] of the traced launches of one fetched roofline job (its tar holds the manifest and the launch
    directories). The sample carries the launch's workgroup count and the bytes one traced workgroup streams; with
    `fixed`, the number of units streaming at once instead (one share for the whole launch: the rule before
    2026-11-25, kept to show what it misses)."""
    from .run import _unpack
    job_dir = Path(job_dir)
    tars = sorted(job_dir.glob("*.tar"))
    if not tars:
        raise FileNotFoundError(f"{job_dir}: no capture (*.tar)")
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in tars:
            _unpack(t, Path(tmp))
        man = json.loads((Path(tmp) / "manifest.json").read_text())
        for la in man.get("launches") or []:
            lau = load_launch(Path(tmp) / la["dir"], kernel=la["kernel"])
            if not lau.waves:
                continue
            tl = label(lau, [], {})
            grid = int(la.get("grid") or len(tl.groups) or 1)
            units = int(model.value("units")) if "units" in model.params else 256
            spec = min(grid, units) if fixed else ("grid", grid, group_bytes(tl, lau, model))
            out.append((f"{man.get('case', '?')} {man.get('target', '?')} {man.get('regime', '?')}", (lau, tl, spec)))
    return out


def _fmt(name: str, v) -> str:
    if name == "load_window":
        return str(int(v))
    return str(int(round(v))) if abs(v) >= 100 else f"{v:.3g}"


def write_values(path: Path, values: dict[str, str], source: str, date: str) -> None:
    """Put fitted values into a cost file: value, source and date of the named parameters; nothing else changes."""
    blocks = re.split(r"(?m)^(?=\[\[param\]\])", Path(path).read_text())
    seen = set()
    for i, b in enumerate(blocks):
        m = re.search(r'(?m)^name = "(\w+)"', b)
        if not m or m.group(1) not in values:
            continue
        seen.add(m.group(1))
        b = re.sub(r"(?m)^value = .*$", lambda _: f"value = {values[m.group(1)]}", b, count=1)
        b = re.sub(r"(?m)^source = .*$", lambda _: "source = " + json.dumps(source), b, count=1)
        blocks[i] = re.sub(r"(?m)^date = .*$", lambda _: f'date = "{date}"', b, count=1)
    missing = set(values) - seen
    if missing:
        raise KeyError(f"{path}: no parameter {', '.join(sorted(missing))}")
    Path(path).write_text("".join(blocks))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m kforge.roofline.fit", description="Fit a cost file's memory-stream "
                                 "parameters on pure-read captures and report the hold-out error.")
    ap.add_argument("--model", required=True, help="the cost file, e.g. knowledge/machines/mi325x.toml")
    ap.add_argument("--fit", nargs="+", required=True, help="job directories to fit on")
    ap.add_argument("--holdout", nargs="*", default=[], help="job directories to test the fitted file on")
    ap.add_argument("--write", action="store_true", help="put the fitted values of the identified parameters in the file")
    ap.add_argument("--node", default="", help="where the captures were taken (goes into the parameter's source)")
    ap.add_argument("--fixed-share", action="store_true", help="one share per launch (chip rate / units streaming), "
                    "the rule before 2026-11-25: for comparison only, never with --write")
    a = ap.parse_args(argv)
    model = load_model(Path(a.model))
    units = int(model.value("units")) if "units" in model.params else 256
    if a.fixed_share and a.write:
        raise SystemExit("--fixed-share is for comparison: it does not write a cost file")
    fit_set = [s for d in a.fit for s in load_job(Path(d), model, a.fixed_share)]
    hold_set = [s for d in a.holdout for s in load_job(Path(d), model, a.fixed_share)]
    if not fit_set:
        raise SystemExit("no traced launch in the fit set")
    fs, hs = [s for _, s in fit_set], [s for _, s in hold_set]
    lat = first_latency_ns(fs, model.value("issue_memory"))
    if lat:
        model = model.replace(**{n: round(lat[0]) for n in LATENCIES})
        print(f"latencies read from the traces: {round(lat[0])} ns (median of {lat[1]} captures: the first load with "
              f"nothing queued ahead)")
    fitted = fit_memory(fs, model)
    known = identified(fs, fitted)
    print(f"cost file {a.model} ({model.arch}, {units} units); {len(fs)} launches to fit, {len(hs)} held out")
    print(f"{'parameter':20} {'start':>12} {'fitted':>12}  note")
    for name in PARAMS:
        v0, v1 = model.params[name].value, fitted.params[name].value
        note = "" if known[name] else "not identified by these launches: kept"
        print(f"{name:20} {_fmt(name, v0):>12} {_fmt(name, v1):>12}  {note}")
    print(f"{'launch':28} {'set':8} {'units' if a.fixed_share else 'grid':>5} {'on unit':>7} {'MHz':>6} {'empirical':>10} "
          f"{'start':>10} {'fitted':>10} {'error':>7} {'waves':>7}")
    for kind, group in (("fit", fit_set), ("holdout", hold_set)):
        before, after = errors([s for _, s in group], model), errors([s for _, s in group], fitted)
        for (name, s), b, f in zip(group, before, after):
            grid = s[2][1] if isinstance(s[2], tuple) else s[2]
            print(f"{name:28} {kind:8} {grid:5d} {len(s[1].groups):7d} {clock(s[0]):6.0f} {f[0]:10.0f} {b[1]:10.0f} "
                  f"{f[1]:10.0f} {f[2] * 100:+6.1f}% {f[3] * 100:+6.1f}%")
    def wave_error(group):
        e = [abs(r[3]) for r in errors(group, fitted)]
        return sum(e) / len(e) if e else None
    res = {"fit_error": error(fs, fitted), "fit_error_start": error(fs, model),
           "holdout_error": error(hs, fitted) if hs else None, "holdout_error_start": error(hs, model) if hs else None,
           "holdout_wave_error": wave_error(hs), "values": {n: fitted.params[n].value for n in PARAMS},
           "identified": known}
    print(f"mean |error| on the fit set: {res['fit_error_start'] * 100:.1f} % before, {res['fit_error'] * 100:.1f} % after")
    if hs:
        verdict = "within" if res["holdout_error"] <= TARGET else "MISSES"
        print(f"mean |error| on the hold-out set: {res['holdout_error_start'] * 100:.1f} % before, "
              f"{res['holdout_error'] * 100:.1f} % after: {verdict} the {TARGET * 100:.0f} % target")
        print(f"mean |error| of the waves' own spans on the hold-out set: {res['holdout_wave_error'] * 100:.1f} % "
              f"(how the unit's stream is divided among its workgroups; reported, not fitted)")
    if a.write:
        today = datetime.date.today().isoformat()
        where = f"fitted on pure read{', ' + a.node if a.node else ''} ({len(fs)} launches, mean error " \
                f"{res['fit_error'] * 100:.1f} %)"
        changed = {n: _fmt(n, fitted.params[n].value) for n in PARAMS if known[n]}
        write_values(Path(a.model), changed, where, today)
        if lat:
            write_values(Path(a.model), {n: _fmt(n, fitted.params[n].value) for n in LATENCIES},
                         f"read from the traces{', ' + a.node if a.node else ''}: median latency of the first load with "
                         f"nothing queued ahead, {lat[1]} pure-read captures", today)
            changed.update({n: "" for n in LATENCIES})
        print(f"wrote {', '.join(changed)} to {a.model}")
    return res


if __name__ == "__main__":
    main()
