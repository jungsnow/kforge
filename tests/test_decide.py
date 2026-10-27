import pytest

from kforge.config import Gates
from kforge.decide import bar, decide, geomean, median, median_spread

G = Gates(max_head_cos_diff=1e-5)


def res(cases, status="ok", checks=None, identity=True):
    """cases: {name: (target, [(cand_us, inc_us), ...], floor_us)}."""
    return {
        "status": status,
        "build": {"cand": {"ok": status != "build_fail"}},
        "identity": {"ok": identity, "detail": "" if identity else "launched aten::fill_"},
        "checks": checks if checks is not None else [{"case": c, "set": "visible", "passed": True,
                                                       "head_cos_diff_max": 2e-6} for c in cases],
        "timings": {c: {"target": t, "floor_us": f, "runs": [{"cand_us": a, "inc_us": b} for a, b in runs]}
                    for c, (t, runs, f) in cases.items()},
    }


def gain(pct, n=3, base=100.0):
    return [(base / (1 + pct), base)] * n


WIN = {"A": (True, gain(0.03), 10.0), "B": (True, gain(0.03), 10.0), "C": (False, gain(0.0), 10.0)}


def test_helpers():
    assert median([3, 1, 2]) == 2
    assert median([1, 2, 3, 4]) == 2.5
    assert geomean([1.0, 4.0]) == pytest.approx(2.0)


@pytest.mark.parametrize("status,verdict", [
    ("build_fail", "build_fail"), ("gpu_busy", "inconclusive"), ("contaminated", "inconclusive"),
    ("error", "inconclusive"), ("invalid", "invalid"),
])
def test_non_ok_status(status, verdict):
    assert decide(res(WIN, status=status), G).verdict == verdict


def test_identity_and_checks_gate_before_timing():
    assert decide(res(WIN, identity=False), G).verdict == "invalid"
    bad = [{"case": "A", "set": "hidden", "passed": False, "head_cos_diff_max": None, "note": "err_ratio 0.2"}]
    v = decide(res(WIN, checks=bad), G)
    assert v.verdict == "check_fail" and "A" in v.reasons[0]
    loose = [{"case": "A", "set": "visible", "passed": True, "head_cos_diff_max": 3e-5}]
    assert decide(res(WIN, checks=loose), G).verdict == "check_fail"
    sharp = [{"case": "A", "set": "edge", "passed": True, "head_cos_diff_max": 2e-5, "inc_head_cos_diff_max": 2e-5}]
    assert decide(res(WIN, checks=sharp), G).verdict == "win"
    worse = [{"case": "A", "set": "edge", "passed": True, "head_cos_diff_max": 2.1e-5, "inc_head_cos_diff_max": 2e-5}]
    assert decide(res(WIN, checks=worse), G).verdict == "check_fail"         # no ratchet past the incumbent


def test_missing_target_timing_is_inconclusive():
    cases = dict(WIN, B=(True, [], 10.0))
    assert decide(res(cases), G).verdict == "inconclusive"


def test_physics_floor_and_huge_gain_are_suspicious():
    assert decide(res(dict(WIN, A=(True, gain(0.03), 99.0))), G).verdict == "suspicious"
    assert decide(res({"A": (True, gain(1.5), 1.0)}), G).verdict == "suspicious"


def test_win_and_objective():
    v = decide(res(WIN), G)
    assert v.verdict == "win" and v.promote
    assert v.objective == pytest.approx(0.03)
    assert v.per_case["C"] == pytest.approx(1.0)


def test_complexity_bar_turns_win_into_near_miss():
    v = decide(res(WIN), G, dlines=80)
    assert v.verdict == "near_miss" and not v.promote
    assert any("complex" in r for r in v.reasons)


def test_simpler_is_promoted():
    flat = {"A": (True, gain(0.0), 10.0), "B": (True, gain(0.001), 10.0)}
    v = decide(res(flat), G, dlines=-30)
    assert v.verdict == "simpler" and v.promote


def test_regress_and_mixed():
    mixed = dict(WIN, C=(False, gain(-0.04), 10.0))
    assert decide(res(mixed), G).verdict == "near_miss"
    flat_bad = {"A": (True, gain(0.0), 10.0), "C": (False, gain(-0.04), 10.0)}
    assert decide(res(flat_bad), G).verdict == "regress"


def test_runs_must_agree_on_direction():
    runs = [(100 / 1.05, 100.0), (100 / 1.04, 100.0), (100 / 0.99, 100.0)]
    v = decide(res({"A": (True, runs, 10.0)}), G)
    assert v.verdict == "near_miss"
    assert any("disagree" in r for r in v.reasons)


def test_small_gains_are_near_misses_and_noise_raises_the_bar():
    assert decide(res({"A": (True, gain(0.004), 10.0)}), G).verdict == "near_miss"
    assert decide(res({"A": (True, gain(0.03), 10.0)}), G, noise={"A": 0.03}).verdict == "near_miss"
    assert decide(res({"A": (True, gain(-0.004), 10.0)}), G).verdict == "neutral"


def test_the_bar_is_the_noise_of_the_median_of_the_runs():
    # Calibrated noise is per run. The median of 3 runs spreads 0.67x as much, so the bar is 2 * 2 % * 0.669 = 2.7 %.
    assert decide(res({"A": (True, gain(0.03), 10.0)}), G, noise={"A": 0.02}).verdict == "win"
    assert decide(res({"A": (True, gain(0.03, n=1), 10.0)}), G, noise={"A": 0.02}).verdict == "near_miss"
    assert bar(G, 0.02, 3) == pytest.approx(2 * 0.02 * 0.669)
    assert bar(G, 0.001, 5) == G.min_gain
    assert median_spread(1) == 1.0 and median_spread(16) == pytest.approx(1.2533 / 4)


def test_one_run_in_five_may_disagree():
    # With 5+ runs, one run at or below the incumbent does not veto a median that clears the bar (the median is the
    # guard); with 3 runs every run must still agree.
    five = [(100 / 1.05, 100.0)] * 4 + [(100 / 0.995, 100.0)]
    assert decide(res({"A": (True, five, 10.0)}), G).verdict == "win"
    two_against = [(100 / 1.05, 100.0)] * 3 + [(100 / 0.995, 100.0)] * 2
    assert decide(res({"A": (True, two_against, 10.0)}), G).verdict == "near_miss"
    small = [(100 / 1.004, 100.0)] * 4 + [(100 / 0.999, 100.0)]
    assert decide(res({"A": (True, small, 10.0)}), G).verdict == "near_miss"


def test_a_quiet_case_tolerates_regressions_up_to_the_target_noise():
    # A/A offsets of the target-noise size land on one case per job, whatever that case's own calibrated noise.
    cases = {"A": (True, gain(0.05), 10.0), "B": (True, gain(0.05), 10.0), "H": (False, gain(-0.015), 10.0)}
    noise = {"A": 0.02, "B": 0.02, "H": 0.005}
    assert decide(res(cases), G, noise=noise).verdict == "win"
    cases["H"] = (False, gain(-0.03), 10.0)
    assert decide(res(cases), G, noise=noise).verdict == "near_miss"
