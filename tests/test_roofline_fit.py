import dataclasses

import pytest

from kforge.roofline.fit import PARAMS, error, fit_memory, lifetimes
from kforge.roofline.predict import predict
from roofline_util import model, prog

LOAD = "global_load_dwordx4 v[2:5], v[6:7], off"
TRUE = model(unit_bytes_per_us=512000, first_load_ns=700, load_latency_ns=300, load_gap_ns=40, load_window=4)


def stream(n_loads: int, waves: int, share: float):
    """A pure-read-like launch whose recorded times are what TRUE predicts: loads kept 3 in flight, then a drain."""
    text, waits, loads = [], {}, []
    for k in range(n_loads):
        loads.append(len(text))
        text.append(LOAD)
        if k >= 3:
            waits[len(text)] = [loads[k - 3]]
            text.append("s_waitcnt vmcnt(3)")
    waits[len(text)] = loads[-3:]
    text.append("s_waitcnt vmcnt(0)")
    tl, lau = prog(text, waves=[(s % 4, s // 4) for s in range(waves)], waits=waits)
    p = predict(tl, lau, TRUE, share)
    for i, lab in enumerate(tl.waves):        # the "trace" is TRUE's replay
        lab.wave.events = [dataclasses.replace(e, start=p.start[i][k], dur=p.end[i][k] - p.start[i][k])
                           for k, e in enumerate(lab.wave.events)]
        lab.wave.begin, lab.wave.end = p.start[i][0], p.end[i][-1]
    return lau, tl, share


def test_lifetimes_are_instruction_spans():
    lau, tl, share = stream(6, 2, 1.0)
    emp, pred = lifetimes(lau, tl, TRUE, share)
    assert emp == pytest.approx(pred) and emp > 0


def test_the_fit_recovers_a_known_model():
    samples = [stream(8, 4, 1.0), stream(16, 8, 0.5), stream(24, 4, 0.25)]
    start = TRUE.replace(unit_bytes_per_us=1024000, first_load_ns=1400)
    assert error(samples, TRUE) < 1e-6 and error(samples, start) > 0.05
    fitted = fit_memory(samples, start)
    assert error(samples, fitted) < 0.02
    assert set(PARAMS) == {"unit_bytes_per_us", "load_window", "first_load_ns", "load_latency_ns", "load_gap_ns"}
    assert isinstance(fitted.params["load_window"].value, int) and fitted.params["load_window"].value >= 1
