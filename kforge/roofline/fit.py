"""Fit the memory-stream parameters of the machine model on traced launches of the pure read (milestone 1: by hand,
once; the MoE kernels are never fitted).

The quantity compared is a wave's instruction span: from the start of its first traced instruction to the end of its
last, in the trace and in the replay. It leaves out the time between a wave's dispatch and its first instruction,
which the model has no parameter for. The error of a set of launches is the mean, over launches, of
|predicted - empirical| / empirical of the mean span of their waves. The fit is a coordinate search over
multiplicative grids that narrow round by round; it changes no other parameter and adds none."""
from __future__ import annotations

from .model import Model
from .predict import predict
from .timeline import Timeline
from .trace import Launch

PARAMS = ("unit_bytes_per_us", "load_window", "first_load_ns", "load_latency_ns", "load_gap_ns")
FACTORS = (0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5, 2.0)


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


def error(samples: list[tuple[Launch, Timeline, float]], model: Model) -> float:
    errs = []
    for launch, tl, share in samples:
        emp, pred = lifetimes(launch, tl, model, share)
        errs.append(abs(pred - emp) / emp if emp else 0.0)
    return sum(errs) / len(errs) if errs else 0.0


def _candidates(name: str, value, spread: float) -> list:
    if name == "load_window":
        v = int(value)
        return sorted({max(1, v + d) for d in (-4, -2, -1, 0, 1, 2, 4)})
    return sorted({value * (f ** spread) for f in FACTORS})


def fit_memory(samples: list[tuple[Launch, Timeline, float]], model: Model, rounds: int = 4) -> Model:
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
