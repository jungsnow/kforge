"""Keep / discard decisions. Pure functions of the node's result; the agent's own claims never enter here.

Verdicts, in the order they are tested:
  invalid       evaluator drift, or the timed call ran kernels the candidate does not define
  build_fail    the candidate did not build
  inconclusive  no usable timing (GPU busy or shared during the job, error, missing case): proves nothing
  check_fail    any correctness check failed, including the numerics gate
  suspicious    faster than physics allows, or an implausible jump: a person must look
  regress       some case slowed beyond tolerance and no target gained
  near_miss     a real gain that cannot be promoted (below the bar, too complex, runs disagree, or mixed)
  neutral       correct, no regression, no gain above the bar
  win / simpler promoted after the confirm stage
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import Gates

HUGE_GAIN = 1.0       # a >2x jump over the incumbent in one attempt needs a person
INCONCLUSIVE = ("gpu_busy", "contaminated", "error", "timeout")
# Spread of the median of n runs over one run's, for normal noise (Monte Carlo); 1.2533 / sqrt(n) beyond 9.
MEDIAN_SPREAD = {1: 1.0, 2: 0.709, 3: 0.669, 4: 0.546, 5: 0.536, 6: 0.464, 7: 0.459, 8: 0.410, 9: 0.408}


@dataclass
class Verdict:
    verdict: str
    objective: float | None = None          # geomean speedup over the target cases, minus 1
    per_case: dict = field(default_factory=dict)   # case -> median speedup vs the incumbent
    reasons: list = field(default_factory=list)

    @property
    def promote(self) -> bool:
        return self.verdict in ("win", "simpler")


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def median_spread(n: int) -> float:
    return MEDIAN_SPREAD.get(n, 1.2533 / math.sqrt(n)) if n > 0 else 1.0


def bar(gates: Gates, target_noise: float, n_runs: int) -> float:
    """The smallest objective that promotes: min_gain, or twice the noise of the objective. Calibrated noise is per
    run (twice the A/A median deviation) and the objective is a median of n runs, which spreads less."""
    return max(gates.min_gain, 2 * target_noise * median_spread(n_runs))


def speedups(timings: dict) -> dict:
    """case -> [incumbent / candidate time, one per run]."""
    return {c: [r["inc_us"] / r["cand_us"] for r in t.get("runs", []) if r.get("cand_us") and r.get("inc_us")]
            for c, t in timings.items()}


def _failed_checks(checks: list, gates: Gates) -> list:
    """Failed checks, plus the numerics gate: worst head cos diff within the op bound, or within the incumbent's own
    where the incumbent already exceeds it. Never a multiple of the incumbent's: that would ratchet up with every
    promotion."""
    out = []
    for k in checks:
        hd, inc_hd = k.get("head_cos_diff_max"), k.get("inc_head_cos_diff_max")
        bound = gates.max_head_cos_diff
        if bound is not None and inc_hd is not None:
            bound = max(bound, inc_hd)
        if not k.get("passed"):
            out.append(f"{k['case']} ({k.get('set', '?')}): {k.get('note') or 'check failed'}")
        elif bound is not None and hd is not None and hd > bound:
            out.append(f"{k['case']} ({k.get('set', '?')}): head cos diff {hd:.2e} > {bound:.1e}")
    return out


def decide(result: dict, gates: Gates, noise: dict | None = None, dlines: int = 0) -> Verdict:
    noise = noise or {}
    status = result.get("status")
    if status == "invalid":
        return Verdict("invalid", reasons=[result.get("reason", "invalid result")])
    if status == "build_fail" or not result.get("build", {}).get("cand", {}).get("ok", True):
        return Verdict("build_fail", reasons=[result.get("reason", "build failed")])
    if status in INCONCLUSIVE or status != "ok":
        return Verdict("inconclusive", reasons=[f"{status}: {result.get('reason', '')}".strip(": ")])
    if not result.get("identity", {}).get("ok", False):
        return Verdict("invalid", reasons=[f"identity: {result.get('identity', {}).get('detail', '')}"])
    failed = _failed_checks(result.get("checks", []), gates)
    if failed:
        return Verdict("check_fail", reasons=failed)

    timings = result.get("timings", {})
    sp = speedups(timings)
    targets = [c for c, t in timings.items() if t.get("target")]
    n_runs = {len(sp[c]) for c in targets}
    if not targets or 0 in n_runs or len(n_runs) != 1:
        return Verdict("inconclusive", reasons=["missing or uneven timing runs on target cases"])
    per_case = {c: median(v) for c, v in sp.items() if v}

    for c, t in timings.items():
        floor = t.get("floor_us")
        cand = median([r["cand_us"] for r in t.get("runs", [])]) if t.get("runs") else None
        if floor and cand and cand < floor:
            return Verdict("suspicious", per_case=per_case,
                           reasons=[f"{c}: {cand:.1f} us is below the physical floor {floor:.1f} us"])

    n = n_runs.pop()
    runs = [geomean([sp[c][r] for c in targets]) for r in range(n)]
    objective = median(runs) - 1
    v = Verdict("neutral", objective=objective, per_case=per_case)
    if objective > HUGE_GAIN:
        v.verdict, v.reasons = "suspicious", [f"objective +{objective:.0%} in one attempt"]
        return v

    target_noise = median([noise.get(c, 0.0) for c in targets])
    need = bar(gates, target_noise, n)
    # Runs that saw no gain: all of 3 or 4 runs must gain, all but one of 5 to 9. The median already carries the bar;
    # demanding every run would make more runs stricter on a real gain, not more certain.
    agree = sum(r <= 1 for r in runs) <= n // 5
    # A case's own calibrated noise can be lucky: A/A offsets the size of the target noise last a whole job and land
    # on one case at a time, so no case is held to less than that.
    regressed = [c for c, s in per_case.items() if s < 1 - max(gates.max_regress, noise.get(c, 0.0), target_noise)]
    gained = [c for c in targets if per_case.get(c, 0) - 1 >= gates.min_gain]
    if regressed:
        v.reasons = [f"regressed: {', '.join(f'{c} {per_case[c] - 1:+.1%}' for c in regressed)}"]
        v.verdict = "near_miss" if gained else "regress"
        if gained:
            v.reasons.append(f"mixed: gained on {', '.join(gained)}")
        return v

    complexity = gates.line_cost * max(dlines, 0)
    if objective >= need:
        if not agree:
            v.verdict, v.reasons = "near_miss", [f"runs disagree on direction: {[f'{x - 1:+.1%}' for x in runs]}"]
        elif objective < need + complexity:
            v.verdict, v.reasons = "near_miss", [f"too complex: +{dlines} lines need +{need + complexity:.1%}"]
        else:
            v.verdict = "win"
        return v
    if dlines < 0 and objective >= -equal_tol(gates, target_noise):
        v.verdict, v.reasons = "simpler", [f"{dlines} lines at {objective:+.2%}"]
        return v
    v.reasons = [f"{objective:+.2%} is below the bar {need:.1%}"]
    if objective > 0 and agree:
        v.verdict = "near_miss"                 # a real but small gain: a parent to stack on, not a dead idea
    return v


def equal_tol(gates: Gates, target_noise: float) -> float:
    """How much slower still counts as 'the same speed' (simpler and tidy promotions)."""
    return max(target_noise, gates.min_gain / 4)
