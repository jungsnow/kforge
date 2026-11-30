"""The report of one launch: per wave role the three levels (empirical, predicted, roof) and the two gaps
(structure loss = predicted - roof, unexplained = empirical - predicted), the top-down split, and per stage the same
numbers with the reorderable / chained split of the waits, the gain if the stage were free and the chain behind the
longest wait. Plain JSON data; every time is in cycles.

Sources: empirical numbers come from the trace, predicted ones and bounds from the model; a stage marked
`from_target` uses a parameter measured on the kernel being explained."""
from __future__ import annotations

from .arcs import arrival, chain, is_chained, is_load, slack
from .insn import mem_kind
from .model import Model
from .predict import RESOURCES, Costs, Prediction, _first_at, argument_reads, demand, first_share, predict
from .timeline import TOPDOWN, Labelled, Timeline, charge, key, stage_time, topdown
from .trace import Launch


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _occupancy(resources: dict | None, arch: str) -> dict | None:
    if not resources:
        return None
    limit = resources.get("limit")
    if not limit:
        from ..node.isa import ARCH
        a, w = ARCH.get(arch), resources.get("waves_per_simd")
        limit = "unknown"
        if a and w is not None:
            g = a["granule"]
            by_regs = a["regs"] // max(g, -(-int(resources.get("vgpr", 0)) // g) * g)
            lds = int(resources.get("lds", 0))
            by_lds = (a["lds"] // lds) * -(-int(resources.get("threads") or 64) // 64) // 4 if lds else None
            limit = "vgpr" if w == by_regs else "lds" if w == by_lds else "wave slots" if w == a["waves"] else "unknown"
    return {"waves_per_simd": resources.get("waves_per_simd"), "limit": limit, "vgpr": resources.get("vgpr"),
            "lds": resources.get("lds")}


def _pred_durations(lab: Labelled, pred: Prediction, i: int, offset: int) -> list[int]:
    """Predicted time of each event as the wave sees it: from the end of the previous one to its own end."""
    out, prev = [], offset
    for x in pred.end[i]:
        out.append(x - prev)
        prev = x
    return out


def _batch_levels(tl: Timeline, pred: Prediction, batch: list[int]) -> tuple[int, int]:
    emp = max(tl.waves[i].wave.end for i in batch) - min(tl.waves[i].wave.begin for i in batch)
    t0 = min(tl.waves[i].wave.begin for i in batch)
    ends = [pred.end[i][-1] if pred.end[i] else tl.waves[i].wave.begin - t0 for i in batch]
    return emp, max(ends)


def _predicted_role(tl: Timeline, pred: Prediction, batches: list[list[int]]) -> float:
    return _mean(_batch_levels(tl, pred, b)[1] for b in batches)


def _chain_of_longest_wait(tl: Timeline, launch: Launch, members: list[int]) -> list[dict]:
    best = None
    for i in members:
        lab = tl.waves[i]
        srcs: dict[int, list[int]] = {}
        for a in lab.waits:
            srcs.setdefault(a.dst, []).append(a.src)
        for e, row in enumerate(lab.rows):
            if row == "wait" and srcs.get(e) and (best is None or lab.wave.events[e].dur > best[2]):
                best = (i, e, lab.wave.events[e].dur, max(srcs[e], key=lambda s: (lab.wave.events[s].start, s)))
    if best is None:
        return []
    i, e, dur, src = best
    lab = tl.waves[i]
    steps = []
    for j in chain(lab.wave, launch.code, lab.regs, src):
        ev, co = lab.wave.events[j], launch.code[lab.wave.events[j].code]
        steps.append({"text": co.text, "stage": lab.stages[j], "line": co.line, "start": ev.start - lab.wave.begin})
    return [{"wave": str(lab.wave.id), "wait_cycles": dur, "steps": steps}]


def _startup(tl: Timeline, cs: Costs, members: list[int]) -> dict:
    """Launch context the replay takes from the trace, in cycles: mean time from a wave's dispatch to its first
    instruction, and mean wait for its kernel arguments (the waves where a wait stalled on them)."""
    gaps = [_first_at(tl.waves[i].wave) - tl.waves[i].wave.begin for i in members]
    args = [max(a.values()) for a in (argument_reads(tl.waves[i], cs) for i in members) if a]
    return {"first_instruction": _mean(gaps), "arguments": _mean(args) if args else None, "waves": len(members)}


def _first_load(tl: Timeline, launch: Launch, members: list[int]) -> dict | None:
    """The first data-carrying vector load of each wave: when it was issued and when a wait saw its data."""
    rows = []
    for i in members:
        lab = tl.waves[i]
        for e, row in enumerate(lab.rows):
            if row == "memory" and is_load(launch.code[lab.wave.events[e].code].text):
                arr = arrival(lab.wave, lab.waits, e)
                if arr is not None:
                    ev = lab.wave.events[e]
                    rows.append((ev.start - lab.wave.begin, arr - lab.wave.begin))
                break
    if not rows:
        return None
    return {"issue": round(_mean(r[0] for r in rows)), "arrival": round(_mean(r[1] for r in rows)),
            "latency": round(_mean(r[1] - r[0] for r in rows)), "waves": len(rows)}


def report(launch: Launch, tl: Timeline, model: Model, share, resources: dict | None = None) -> dict:
    """`share`: one share of the unit's byte rate, or the phases stream_shares gives."""
    pred = predict(tl, launch, model, share)
    cs = Costs(launch, model, share)
    stores_from_target = model.params["dirty_line_factor"].from_target if "dirty_line_factor" in model.params else False
    t0 = {}
    for b in tl.batches:
        for i in b:
            t0[i] = min(tl.waves[j].wave.begin for j in b)
    roles: dict[str, list[int]] = {}
    for i, lab in enumerate(tl.waves):
        roles.setdefault(lab.role, []).append(i)
    free_cache: dict[str, Prediction] = {}
    out_roles = []
    for name, members in roles.items():
        mset = set(members)
        bts = [b for b in tl.batches if mset & set(b)]
        levels = [_batch_levels(tl, pred, b) for b in bts]
        bnds = [demand(tl, cs, b) for b in bts]
        mean_b = {r: _mean(b[r] for b in bnds) for r in RESOURCES}
        empirical, predicted = _mean(x[0] for x in levels), _mean(x[1] for x in levels)
        roof = max(mean_b.values()) if mean_b else 0.0
        td = [topdown(tl.waves[i]) for i in members]
        charges = {i: charge(tl.waves[i]) for i in members}
        order: list[str] = []
        emp_st: dict[str, float] = {}
        pre_st: dict[str, float] = {}
        reo: dict[str, float] = {}
        chn: dict[str, float] = {}
        has_store: set[str] = set()
        for i in members:
            lab = tl.waves[i]
            ev = lab.wave.events
            pdur = _pred_durations(lab, pred, i, _first_at(lab.wave) - t0[i])
            for k, v in stage_time(lab).items():
                emp_st[k] = emp_st.get(k, 0) + v
            srcs: dict[int, list[int]] = {}
            for a in lab.waits:
                srcs.setdefault(a.dst, []).append(a.src)
            for e, k in enumerate(charges[i]):
                if k not in order:
                    order.append(k)
                pre_st[k] = pre_st.get(k, 0) + pdur[e]
                text = launch.code[ev[e].code].text
                if lab.rows[e] == "memory" and mem_kind(text) == "store":
                    has_store.add(key(lab, e))
                if lab.rows[e] == "memory" and is_load(text):         # vector loads: what a prefetch can move
                    reo[key(lab, e)] = reo.get(key(lab, e), 0) + slack(lab.wave, lab.regs, e, lab.waits)
                if lab.rows[e] == "wait" and srcs.get(e):
                    src = max(srcs[e], key=lambda s: (ev[s].start, s))
                    if is_load(launch.code[ev[src].code].text) and is_chained(lab.wave, launch.code, lab.regs, src):
                        chn[k] = chn.get(k, 0) + ev[e].dur
        n = len(members)
        stages = []
        for k in order:
            if k not in free_cache:
                free_cache[k] = predict(tl, launch, model, share, free=frozenset({k}))
            gain = predicted - _predicted_role(tl, free_cache[k], bts)
            pick_rows = {i: charges[i] for i in members}
            sb = [demand(tl, cs, b, lambda i, e: i in pick_rows and pick_rows[i][e] == k) for b in bts]
            stages.append({"name": k, "mem": tl.mem.get(k), "empirical": emp_st.get(k, 0) / n,
                           "predicted": pre_st.get(k, 0) / n,
                           "bound": _mean(max(b.values()) for b in sb) if sb else 0.0,
                           "reorderable": reo.get(k, 0) / n, "chained": chn.get(k, 0) / n, "if_free_gain": gain,
                           "from_target": bool(stores_from_target and k in has_store)})
        out_roles.append({
            "name": name, "waves": n, "empirical": empirical, "predicted": predicted, "roof": roof,
            "binding": max(mean_b, key=mean_b.get) if mean_b else "", "bounds": mean_b,
            "structure_loss": predicted - roof, "unexplained": empirical - predicted,
            "empirical_wave": _mean(tl.waves[i].wave.end - tl.waves[i].wave.begin for i in members),
            "topdown": {b: _mean(t[b] for t in td) for b in TOPDOWN},
            "predicted_split": {b: _mean(pred.wait_split[i][b] for i in members)
                                for b in ("stalled_at_issue", "waiting_for_data", "barrier")},
            "first_load": _first_load(tl, launch, members), "startup": _startup(tl, cs, members),
            "notes": (["roof above predicted: the model is inconsistent for this role"] if roof > predicted else [])
            + ([f"the launch beat the model's {max(mean_b, key=mean_b.get)} bound (roof above empirical): the model "
                f"counts work the hardware did not do here, or gives this unit too small a share"]
               if mean_b and roof > empirical * 1.02 else []),
            "stages": stages, "chains": _chain_of_longest_wait(tl, launch, members)})
    phases = [[None if b == float("inf") else b, s] for b, s in cs.schedule]     # null: no limit (JSON has no inf)
    return {"kernel": launch.kernel, "cycles_per_us": launch.cycles_per_us, "share": first_share(share),
            "shares": phases, "cold_scale": float(getattr(launch, "cold_scale", 1.0) or 1.0), "waves": len(tl.waves),
            "startup": _startup(tl, cs, list(range(len(tl.waves)))),
            "skipped": [[str(w), why] for w, why in launch.skipped], "bad_groups": len(tl.bad_groups),
            "unknown_opcodes": list(tl.unknown), "missing_waits": tl.missing_waits,
            "occupancy": _occupancy(resources, model.arch), "roles": out_roles,
            "params": [{"name": p.name, "value": list(p.value) if isinstance(p.value, tuple) else p.value,
                        "unit": p.unit, "kind": p.kind, "source": p.source, "date": p.date,
                        "from_target": p.from_target} for p in model.params.values()]}
