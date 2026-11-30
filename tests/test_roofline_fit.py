import dataclasses

import pytest

from kforge.roofline import fit
from kforge.roofline.fit import LATENCIES, PARAMS, error, first_latency_ns, fit_memory, identified, lifetimes, write_values
from kforge.roofline.predict import clock, predict, unit_share
from conftest import REPO
from roofline_util import model, prog

LOAD = "global_load_dwordx4 v[2:5], v[6:7], off"
TRUE = model(unit_bytes_per_us=512000, first_load_ns=700, load_latency_ns=300, load_gap_ns=40, load_window=4)


def stream(n_loads: int, waves: int, share: float = 1.0, units: int | None = None):
    """A pure-read-like launch whose recorded times are what TRUE predicts: loads kept 3 in flight, then a drain.
    With `units`, that many units stream at once and the sample carries the count instead of a fixed share."""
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
    if units is not None:
        share = unit_share(TRUE, clock(lau), units)
    p = predict(tl, lau, TRUE, share)
    for i, lab in enumerate(tl.waves):        # the "trace" is TRUE's replay
        lab.wave.events = [dataclasses.replace(e, start=p.start[i][k], dur=p.end[i][k] - p.start[i][k])
                           for k, e in enumerate(lab.wave.events)]
        lab.wave.begin, lab.wave.end = p.start[i][0], p.end[i][-1]
    return lau, tl, (units if units is not None else share)


def test_lifetimes_are_instruction_spans():
    lau, tl, share = stream(6, 2, 1.0)
    emp, pred = lifetimes(lau, tl, TRUE, share)
    assert emp == pytest.approx(pred) and emp > 0


def test_the_fit_recovers_a_known_model():
    samples = [stream(16, 4, 0.25), stream(32, 8, 0.125), stream(24, 4, 0.0625)]
    start = TRUE.replace(unit_bytes_per_us=1024000, load_gap_ns=80)
    assert error(samples, TRUE) < 1e-6 and error(samples, start) > 0.05
    fitted = fit_memory(samples, start)
    assert error(samples, fitted) < 0.02
    assert set(PARAMS) == {"unit_bytes_per_us", "chip_bytes_per_us", "load_window", "load_gap_ns"}
    assert set(LATENCIES) == {"first_load_ns", "load_latency_ns"}
    assert isinstance(fitted.params["load_window"].value, int) and fitted.params["load_window"].value >= 1


def test_the_latency_is_read_from_the_first_load_with_nothing_queued_ahead():
    """TRUE's first load comes 700 ns after its issue; the measure reads it back from the trace (TRUE's replay)."""
    samples = [stream(8, 4, 1.0), stream(16, 8, 0.5), stream(24, 4, 0.25)]
    lat, n = first_latency_ns(samples, TRUE.value("issue_memory"))
    assert n == 3 and lat == pytest.approx(700, abs=1)


def test_launches_on_many_units_measure_the_chip_rate_not_the_unit(tmp_path):
    """64 units at once: each gets the chip rate / 64, far below a unit's own rate, so only the chip rate shows."""
    samples = [stream(16, 4, units=64), stream(24, 8, units=64), stream(32, 4, units=128)]
    assert error(samples, TRUE) < 1e-6
    start = TRUE.replace(chip_bytes_per_us=3300000)
    assert error(samples, start) > 0.05
    fitted = fit_memory(samples, start)
    assert error(samples, fitted) < 0.02
    assert fitted.params["chip_bytes_per_us"].value == pytest.approx(6600000, rel=0.1)
    known = identified(samples, fitted)
    assert known["chip_bytes_per_us"] and not known["unit_bytes_per_us"]


def test_a_given_share_does_not_follow_the_model():
    fixed, counted = stream(32, 4, share=0.1), stream(32, 4, units=128)     # long enough for the rate to show
    half = TRUE.replace(chip_bytes_per_us=3300000)
    assert error([fixed], half) < 1e-6 and error([counted], half) > 0.05


def test_fitted_values_go_into_the_file_with_their_source(tmp_path):
    from kforge.roofline.model import load_model
    p = tmp_path / "m.toml"
    p.write_text((REPO / "knowledge/machines/mi325x.toml").read_text())
    write_values(p, {"chip_bytes_per_us": "5100000", "load_window": "6"}, "fitted on pure read, g28", "2026-11-25")
    m, before = load_model(p), load_model(REPO / "knowledge/machines/mi325x.toml")
    assert m.params["chip_bytes_per_us"].value == 5100000 and m.params["load_window"].value == 6
    assert m.params["chip_bytes_per_us"].source == "fitted on pure read, g28" and m.params["load_window"].date == "2026-11-25"
    untouched = [n for n in m.params if n not in ("chip_bytes_per_us", "load_window")]
    assert all(m.params[n] == before.params[n] for n in untouched)
    with pytest.raises(KeyError, match="warp"):
        write_values(p, {"warp": "9"}, "s", "d")


def test_the_command_fits_job_directories(tmp_path, capsys):
    from test_roofline_capture import packed_job
    out, _ = packed_job(tmp_path, launches=["kf_floor_read"], untraced=[])
    cost = tmp_path / "m.toml"
    cost.write_text((REPO / "knowledge/machines/gfx950.toml").read_text())
    res = fit.main(["--model", str(cost), "--fit", str(out), "--holdout", str(out), "--write", "--node", "testnode"])
    text = capsys.readouterr().out
    assert "1 launches to fit, 1 held out" in text and "hold-out set" in text and "T1" in text
    assert res["holdout_error"] == pytest.approx(res["fit_error"]) and res["fit_error"] <= res["fit_error_start"]
    assert set(res["identified"]) == set(PARAMS)
    assert "read from the traces, testnode" in [b for b in cost.read_text().split("[[param]]") if 'name = "first_load_ns"' in b][0]
    wrote = [n for n, ok in res["identified"].items() if ok]
    assert all(f"fitted on pure read, testnode" in block for block in cost.read_text().split("[[param]]")
               if any(f'name = "{n}"' in block for n in wrote))


def test_a_whole_launch_sample_follows_the_model_through_its_phases():
    """("grid", workgroups, bytes per workgroup): the shares come from the model that is being tried."""
    from kforge.roofline.fit import share_of
    from kforge.roofline.predict import stream_shares
    lau, tl, _ = stream(32, 8, share=1.0)
    sample = (lau, tl, ("grid", 400, 4096.0))             # the test model names no unit count: 256 units
    assert share_of(sample, TRUE) == stream_shares(TRUE, 400, 256, 4096.0) and len(share_of(sample, TRUE)) == 2
    slow = TRUE.replace(chip_bytes_per_us=TRUE.params["chip_bytes_per_us"].value / 4)
    assert share_of(sample, slow)[0][1] == pytest.approx(share_of(sample, TRUE)[0][1] / 4)


def test_the_launch_time_is_the_batch_span_and_the_wave_spans_are_reported_beside_it():
    """Two workgroups on the unit that end at different times: the time of the launch is to the last end."""
    from kforge.roofline.fit import errors, spans
    lau, tl, share = stream(8, 8, share=1.0)
    for lab in tl.waves[4:]:                               # the second workgroup's waves end 50 % later in the trace
        ev = lab.wave.events
        ev[-1] = dataclasses.replace(ev[-1], dur=ev[-1].dur + (ev[-1].end - ev[0].start) // 2)
    emp, pred, wemp, wpred = spans(lau, tl, TRUE, share)
    first = tl.waves[0].wave.events
    assert emp == max(w.wave.events[-1].end for w in tl.waves) - min(w.wave.events[0].start for w in tl.waves)
    assert emp > first[-1].end - first[0].start and wemp < emp and pred == pytest.approx(wpred, rel=0.2)
    row = errors([(lau, tl, share)], TRUE)[0]
    assert row[2] < 0 and row[3] < 0 and abs(row[2]) > abs(row[3])      # the replay ends before the late workgroup
