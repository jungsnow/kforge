"""Fit the memory-stream parameters of the machine model on traced launches of the pure read (milestone 1: by hand,
once; the MoE kernels are never fitted).

The quantity compared is a wave's instruction span: from the start of its first traced instruction to the end of its
last, in the trace and in the replay. It leaves out the time between a wave's dispatch and its first instruction,
which the model has no parameter for. The error of a set of launches is the mean, over launches, of
|predicted - empirical| / empirical of the mean span of their waves. The fit is a coordinate search over
multiplicative grids that narrow round by round; it changes no other parameter and adds none.

A sample is (launch, timeline, share). A float share is used as it is. An int is the number of units that stream at
once: the share then follows the model that is being tried (the chip's byte rate split over those units, capped at
the unit's own rate), so a launch on every unit of the chip measures the chip rate and says nothing about a unit
alone. `identified` names the parameters the samples can tell apart.

    python -m kforge.roofline.fit --model knowledge/machines/mi325x.toml --fit JOB_DIR... [--holdout JOB_DIR...]
                                  [--write --node g28]

A job directory is what `kforge dev roofline` leaves for a pure-read case (dev/<op>/roofline/<tag>/)."""
from __future__ import annotations

import argparse
import datetime
import json
import re
import tempfile
from pathlib import Path

from .model import Model, load_model
from .predict import clock, predict, unit_share
from .timeline import Timeline, label
from .trace import Launch, load_launch

PARAMS = ("unit_bytes_per_us", "chip_bytes_per_us", "load_window", "first_load_ns", "load_latency_ns", "load_gap_ns")
FACTORS = (0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5, 2.0)
TARGET = 0.15            # mean hold-out error the design asks for
MOVES = 0.001            # a parameter is identified when halving or doubling it moves the error by more than this


def share_of(sample: tuple, model: Model) -> float:
    launch, _, s = sample
    if isinstance(s, int) and not isinstance(s, bool):
        return unit_share(model, clock(launch), s)
    return float(s)


def lifetimes(launch: Launch, tl: Timeline, model: Model, share: float) -> tuple[float, float]:
    """(empirical, predicted) mean instruction span of the launch's waves, in cycles."""
    p = predict(tl, launch, model, share)
    emp, pred = [], []
    for i, lab in enumerate(tl.waves):
        ev = lab.wave.events
        if not ev:
            continue
        emp.append(ev[-1].end - ev[0].start)
        pred.append(p.end[i][-1] - p.start[i][0])
    n = len(emp) or 1
    return sum(emp) / n, sum(pred) / n


def errors(samples: list[tuple], model: Model) -> list[tuple[float, float, float]]:
    """(empirical span, predicted span, signed relative error) of every sample."""
    out = []
    for s in samples:
        emp, pred = lifetimes(s[0], s[1], model, share_of(s, model))
        out.append((emp, pred, (pred - emp) / emp if emp else 0.0))
    return out


def error(samples: list[tuple], model: Model) -> float:
    errs = [abs(e) for _, _, e in errors(samples, model)]
    return sum(errs) / len(errs) if errs else 0.0


def _candidates(name: str, value, spread: float) -> list:
    if name == "load_window":
        v = int(value)
        return sorted({max(1, v + d) for d in (-4, -2, -1, 0, 1, 2, 4)})
    return sorted({value * (f ** spread) for f in FACTORS})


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
    """Per fitted parameter: does halving or doubling it (the load window: 2 less or 2 more) move any sample's
    predicted span? A parameter that moves nothing keeps its starting value, and the fit says nothing about it."""
    base = [p for _, p, _ in errors(samples, model)]
    out = {}
    for name in PARAMS:
        v = model.params[name].value
        tries = [max(1, int(v) - 2), int(v) + 2] if name == "load_window" else [v * 0.5, v * 2.0]
        moved = 0.0
        for t in tries:
            got = [p for _, p, _ in errors(samples, model.replace(**{name: t}))]
            moved = max([moved] + [abs(a - b) / b for a, b in zip(got, base) if b])
        out[name] = moved > MOVES
    return out


# -- job directories -------------------------------------------------------------------------------------------------
def load_job(job_dir: Path, units: int) -> list[tuple[str, tuple]]:
    """[(label, sample)] of the traced launches of one fetched roofline job (its tar holds the manifest and the launch
    directories). The sample carries the number of units streaming at once: the launch's workgroups, at most `units`."""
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
            active = min(int(la.get("grid") or units), units)
            out.append((f"{man.get('case', '?')} {man.get('target', '?')} {man.get('regime', '?')}",
                        (lau, label(lau, [], {}), active)))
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
    a = ap.parse_args(argv)
    model = load_model(Path(a.model))
    units = int(model.value("units")) if "units" in model.params else 256
    fit_set = [s for d in a.fit for s in load_job(Path(d), units)]
    hold_set = [s for d in a.holdout for s in load_job(Path(d), units)]
    if not fit_set:
        raise SystemExit("no traced launch in the fit set")
    fs, hs = [s for _, s in fit_set], [s for _, s in hold_set]
    fitted = fit_memory(fs, model)
    known = identified(fs, fitted)
    print(f"cost file {a.model} ({model.arch}, {units} units); {len(fs)} launches to fit, {len(hs)} held out")
    print(f"{'parameter':20} {'start':>12} {'fitted':>12}  note")
    for name in PARAMS:
        v0, v1 = model.params[name].value, fitted.params[name].value
        note = "" if known[name] else "not identified by these launches: kept"
        print(f"{name:20} {_fmt(name, v0):>12} {_fmt(name, v1):>12}  {note}")
    print(f"{'launch':28} {'set':8} {'units':>5} {'MHz':>6} {'empirical':>10} {'start':>10} {'fitted':>10} {'error':>7}")
    for kind, group in (("fit", fit_set), ("holdout", hold_set)):
        before, after = errors([s for _, s in group], model), errors([s for _, s in group], fitted)
        for (name, s), b, f in zip(group, before, after):
            print(f"{name:28} {kind:8} {s[2]:5d} {clock(s[0]):6.0f} {f[0]:10.0f} {b[1]:10.0f} {f[1]:10.0f} "
                  f"{f[2] * 100:+6.1f}%")
    res = {"fit_error": error(fs, fitted), "fit_error_start": error(fs, model),
           "holdout_error": error(hs, fitted) if hs else None, "holdout_error_start": error(hs, model) if hs else None,
           "values": {n: fitted.params[n].value for n in PARAMS}, "identified": known}
    print(f"mean |error| on the fit set: {res['fit_error_start'] * 100:.1f} % before, {res['fit_error'] * 100:.1f} % after")
    if hs:
        verdict = "within" if res["holdout_error"] <= TARGET else "MISSES"
        print(f"mean |error| on the hold-out set: {res['holdout_error_start'] * 100:.1f} % before, "
              f"{res['holdout_error'] * 100:.1f} % after: {verdict} the {TARGET * 100:.0f} % target")
    if a.write:
        today = datetime.date.today().isoformat()
        where = f"fitted on pure read{', ' + a.node if a.node else ''} ({len(fs)} launches, mean error " \
                f"{res['fit_error'] * 100:.1f} %)"
        changed = {n: _fmt(n, fitted.params[n].value) for n in PARAMS if known[n]}
        write_values(Path(a.model), changed, where, today)
        print(f"wrote {', '.join(changed)} to {a.model}")
    return res


if __name__ == "__main__":
    main()
