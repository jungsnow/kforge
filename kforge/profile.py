"""Readable output of the profiling job modes (counters, power, trace, roofline): the candidate next to its base."""
from __future__ import annotations

from .node import att

MODES = ("counters", "power", "trace", "roofline")


def _pct(a, b) -> str:
    return f"{(a / b - 1) * 100:+.1f} %" if a is not None and b else "n/a"


def counters(prof: dict) -> str:
    lines = ["L2 (TCC) counters for one call per case; requests are 128-B lines. Fewer requests and misses mean "
             "less data movement, which is what pays at the power cap. A layout change must not raise TCC_REQ."]
    cand, base = prof.get("cand", {}), prof.get("base", {})
    for case in sorted(set(cand) | set(base)):
        c, b = cand.get(case, {}), base.get(case, {})
        lines.append(f"{case}:")
        for who, v in (("yours", c), ("base", b)):
            if not v:
                continue
            if "error" in v:
                lines.append(f"  {who:5s} error: {v['error'][-300:]}")
                continue
            m = {k: v.get(k, 0) / 1e6 for k in ("TCC_REQ_sum", "TCC_HIT_sum", "TCC_MISS_sum", "TCC_EA0_RDREQ_sum")}
            hr = v.get("l2_hit_rate")
            lines.append(f"  {who:5s} requests {m['TCC_REQ_sum']:8.1f} M  hits {m['TCC_HIT_sum']:8.1f} M  misses "
                         f"{m['TCC_MISS_sum']:8.1f} M  memory reads {m['TCC_EA0_RDREQ_sum']:8.1f} M  L2 hit rate "
                         + (f"{hr:.1%}" if hr is not None else "n/a"))
        if c and b and "error" not in c and "error" not in b:
            lines.append(f"  change: requests {_pct(c.get('TCC_REQ_sum'), b.get('TCC_REQ_sum'))}, misses "
                         f"{_pct(c.get('TCC_MISS_sum'), b.get('TCC_MISS_sum'))}")
    return "\n".join(lines)


def power(prof: dict) -> str:
    lines = ["Socket power and mean GFX clock while each kernel runs back to back (two alternating rounds). At the "
             "750 W cap a higher clock at the same watts means less energy per cycle; time per call is what counts."]
    for who in ("cand", "base"):
        v = prof.get(who)
        if not v:
            continue
        name = "yours" if who == "cand" else "base"
        if v.get("error"):
            lines.append(f"  {name:5s} error: {v['error'][-300:]}")
        lines.append(f"  {name:5s} {v.get('case')}: {v.get('watts')} W, {v.get('mhz')} MHz, "
                     f"{v.get('us_per_call')} us per call")
    c, b = prof.get("cand", {}), prof.get("base", {})
    if c.get("us_per_call") and b.get("us_per_call"):
        lines.append(f"  speedup {b['us_per_call'] / c['us_per_call']:.3f}x (base / yours), "
                     f"clock {_pct(c.get('mhz'), b.get('mhz'))}")
    return "\n".join(lines)


def trace(prof: dict) -> str:
    if "error" in prof and len(prof) == 1:
        return f"trace error: {prof['error']}"
    out = []
    for who in ("cand", "base"):
        v = prof.get(who)
        if not v:
            continue
        out.append(f"== {'yours' if who == 'cand' else 'base'} ({v.get('case', '')})")
        out.append(f"error: {v['error'][-500:]}" if "error" in v else att.text(v))
    out.append("At the 750 W cap a removed stall cycle buys only ~30 % of a cycle of time; use the trace to find work "
               "on the exposed path and instructions to delete, not idle time to fill.")
    return "\n".join(out)


def roofline(prof: dict) -> str:
    c = prof.get("cand") or {}
    if c.get("error") and not c.get("launches"):
        return f"roofline error: {c['error'][-800:]}"
    same = {True: "same as the timed build", False: "DIFFERENT from the timed build"}.get(c.get("isa_same"), "unknown")
    flag = c.get("debug_flag") or "the timed flags"
    lines = [f"roofline capture of {c.get('case')} ({c.get('regime')} regime), traced build with {flag}: instruction "
             f"stream {same}"]
    for la in c.get("launches", []):
        lines.append(f"  {la.get('kernel')} (dispatch {la.get('dispatch')}): {la.get('waves')} waves")
    for k in c.get("untraced", []):
        lines.append(f"  {k}: not traced (no wave on the traced compute unit)")
    if c.get("error"):
        lines.append(f"  error: {c['error'][-800:]}")
    return "\n".join(lines)


def render(mode: str, res: dict) -> str:
    if res.get("status") != "ok":
        return f"{mode} job {res.get('status')}: {str(res.get('reason'))[:2000]}"
    prof = res.get("profile")
    if prof is None:
        return f"{mode}: this op has no profiling support"
    return {"counters": counters, "power": power, "trace": trace, "roofline": roofline}[mode](prof)
