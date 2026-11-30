"""One self-contained HTML page per traced launch: no network, no runtime dependency, light and dark, phone width.

The report (Task 8's dictionary) and the data of the two views travel as JSON in `<script type="application/json">`
blocks, with `<`, `>` and `&` escaped, so text from the trace cannot become markup; one inline script builds the DOM
with `textContent` only."""
from __future__ import annotations

import html
import json
import re

from .arcs import chain
from .predict import Prediction
from .timeline import Labelled, Timeline, charge, key, stage_spans

WAVES_DRAWN = 8


def _json(obj) -> str:
    return (json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def _t0(tl: Timeline) -> dict[int, int]:
    out = {}
    for b in tl.batches:
        s = min(tl.waves[i].wave.begin for i in b)
        out.update(dict.fromkeys(b, s))
    return out


def _wave_row(lab: Labelled, e: int) -> str:
    r = lab.rows[e]
    return "wait" if r == "wait" else "sync" if r == "barrier" else key(lab, e)


def _pred_spans(lab: Labelled, pred: Prediction, i: int) -> list[tuple[str, int, int, int]]:
    spans: dict[tuple[str, int], list[int]] = {}
    for e, (k, p) in enumerate(zip(charge(lab), lab.passes)):
        s = spans.setdefault((k, p), [pred.start[i][e], pred.end[i][e]])
        s[0], s[1] = min(s[0], pred.start[i][e]), max(s[1], pred.end[i][e])
    return sorted(((k, p, a, b) for (k, p), (a, b) in spans.items()), key=lambda t: (t[2], t[3], t[0]))


def _longest_wait_chain(lab: Labelled) -> list[int]:
    ev = lab.wave.events
    srcs: dict[int, list[int]] = {}
    for a in lab.waits:
        srcs.setdefault(a.dst, []).append(a.src)
    best = None
    for e, r in enumerate(lab.rows):
        if r == "wait" and srcs.get(e) and (best is None or ev[e].dur > ev[best].dur):
            best = e
    if best is None:
        return []
    return chain(lab.wave, [], lab.regs, max(srcs[best], key=lambda s: (ev[s].start, s)))


def _arcs(lab: Labelled, tl: Timeline, rows: list[str], t0: int) -> list[list]:
    """Stage-to-stage arcs of one wave: the first register, wait and (inferred) LDS link of each stage pair."""
    ev, seen, out = lab.wave.events, set(), []
    idx = {r: n for n, r in enumerate(rows)}
    for kind, arcs in (("reg", lab.regs), ("wait", lab.waits)):
        for a in arcs:
            x, y = key(lab, a.src), key(lab, a.dst)
            if x == y or x not in idx or y not in idx or (x, y, kind) in seen:
                continue
            seen.add((x, y, kind))
            out.append([idx[x], idx[y], kind, ev[a.src].end - t0, ev[a.dst].start - t0])
    spans = stage_spans(lab)
    for x, y in tl.lds_links:
        if x not in idx or y not in idx:
            continue
        fx = next((s for s in spans if s[0] == x), None)
        fy = next((s for s in spans if s[0] == y and fx and s[2] >= fx[3]), None)
        if fx and fy:
            out.append([idx[x], idx[y], "lds", fx[3] - t0, fy[2] - t0])
    return out


def views(rep: dict, tl: Timeline, pred: Prediction, launch=None) -> dict:
    """The data both views draw: per role, stage spans of its first wave (trace and model lanes), stage arcs, and
    the instructions of up to WAVES_DRAWN waves."""
    t0 = _t0(tl)
    texts: dict[str, int] = {}
    roles = []
    for r in rep["roles"]:
        members = [i for i, lab in enumerate(tl.waves) if lab.role == r["name"]]
        if not members:
            continue
        first = members[0]
        lab = tl.waves[first]
        emp = [(k, p, a - t0[first], b - t0[first]) for k, p, a, b in stage_spans(lab)]
        pre = _pred_spans(lab, pred, first)
        rows = list(dict.fromkeys([s[0] for s in emp] + [s[0] for s in pre]))
        ri = {k: n for n, k in enumerate(rows)}
        waves = []
        for i in members[:WAVES_DRAWN]:
            w = tl.waves[i]
            wrows = list(dict.fromkeys(_wave_row(w, e) for e in range(len(w.rows))))
            wi = {k: n for n, k in enumerate(wrows)}
            ev = []
            for e, x in enumerate(w.wave.events):
                text = launch.code[x.code].text if launch is not None else w.rows[e]
                tid = texts.setdefault(text, len(texts))
                ev.append([x.start - t0[i], x.dur, x.stall, wi[_wave_row(w, e)], tid, pred.start[i][e],
                           pred.end[i][e]])
            prod = sorted({(a.dst, a.src) for a in w.regs} | {(a.dst, a.src) for a in w.waits})
            waves.append({"name": str(w.wave.id), "rows": wrows, "ev": ev, "prod": [list(p) for p in prod],
                          "chain": _longest_wait_chain(w)})
        roles.append({"name": r["name"], "wave": str(lab.wave.id), "stage_rows": rows,
                      "emp": [[ri[k], p, a, b] for k, p, a, b in emp], "pre": [[ri[k], p, a, b] for k, p, a, b in pre],
                      "arcs": _arcs(lab, tl, rows, t0[first]), "waves": waves,
                      "hidden": max(0, len(members) - WAVES_DRAWN)})
    return {"roles": roles, "texts": list(texts), "lds_links": [list(x) for x in tl.lds_links]}


def render(rep: dict, tl: Timeline, pred: Prediction, title: str, launch=None) -> str:
    """The page of one launch. `launch` (optional) gives the instruction texts for the wave view."""
    parts = {"title": html.escape(title), "rep": _json(rep),
             "views": _json(dict(views(rep, tl, pred, launch), title=title))}
    return re.sub(r"\{\{(title|rep|views)\}\}", lambda m: parts[m.group(1)], PAGE)


def render_untraced(kernels: list[str], title: str) -> str:
    """A line per launch that had no wave on the traced compute unit: no page for it."""
    items = "".join(f"<li><code>{html.escape(k)}</code>: not traced (no wave on the traced compute unit)</li>"
                    for k in kernels)
    return (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
            f"content=\"width=device-width, initial-scale=1\"><title>{html.escape(title)}</title><style>{CSS}</style>"
            f"</head><body><main><h1>{html.escape(title)}</h1><p>Launches not traced:</p><ul>{items}</ul></main>"
            f"</body></html>")


CSS = """
:root{--bg:#fbfaf8;--fg:#1d1d1b;--muted:#6b6a66;--line:#dedbd4;--card:#ffffff;--warn:#a4400d;
--c0:#2f6db5;--c1:#c2571a;--c2:#3a8a4f;--c3:#8e44ad;--c4:#b8860b;--c5:#0f8b8d;--c6:#c0392b;--c7:#5d6d7e;
--c8:#d35490;--c9:#6c7a1f;--native:#9a978f;--sync:#55524c;--reg:#2f6db5;--wait:#c2571a;--lds:#3a8a4f;
--hi:#e0a100;--td0:#2f6db5;--td1:#c2571a;--td2:#d9a521;--td3:#8e44ad;--td4:#7f8c8d;--td5:#d6d2c9;color-scheme:light}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#17171a;--fg:#e9e7e2;--muted:#a3a19b;
--line:#3a3a3f;--card:#202024;--warn:#f0a56b;--c0:#6ea8ef;--c1:#f08a4b;--c2:#6cc884;--c3:#c08ae0;--c4:#e2b84a;
--c5:#4cc6c8;--c6:#ef7a6c;--c7:#a7b4c2;--c8:#f08cbc;--c9:#b7c75a;--native:#7d7a74;--sync:#c9c5bc;--reg:#6ea8ef;
--wait:#f08a4b;--lds:#6cc884;--hi:#ffd24a;--td0:#6ea8ef;--td1:#f08a4b;--td2:#e2c35a;--td3:#c08ae0;--td4:#8d99a6;
--td5:#4a4945;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#17171a;--fg:#e9e7e2;--muted:#a3a19b;--line:#3a3a3f;--card:#202024;--warn:#f0a56b;
--c0:#6ea8ef;--c1:#f08a4b;--c2:#6cc884;--c3:#c08ae0;--c4:#e2b84a;--c5:#4cc6c8;--c6:#ef7a6c;--c7:#a7b4c2;--c8:#f08cbc;
--c9:#b7c75a;--native:#7d7a74;--sync:#c9c5bc;--reg:#6ea8ef;--wait:#f08a4b;--lds:#6cc884;--hi:#ffd24a;--td0:#6ea8ef;
--td1:#f08a4b;--td2:#e2c35a;--td3:#c08ae0;--td4:#8d99a6;--td5:#4a4945;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}
h1{font-size:20px;margin:0 0 4px;overflow-wrap:anywhere}h2{font-size:16px;margin:28px 0 8px}
h3{font-size:14px;margin:16px 0 6px}
.facts,.note,.muted{color:var(--muted)}.facts span{margin-right:14px;display:inline-block}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:8px 0}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}
th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th.l,td.l{text-align:left;white-space:normal;min-width:6em}th{font-weight:600;color:var(--muted);font-size:12px}
.src{font-size:11px;color:var(--muted);font-weight:400}
.bar{display:flex;height:18px;border-radius:4px;overflow:hidden;margin:4px 0}
.bar div{height:100%}.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--muted)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
svg{display:block;min-width:900px;width:100%;height:auto}svg text{fill:var(--fg);font-size:11px}
svg .ax{stroke:var(--line)}svg .axt{fill:var(--muted);font-size:10px}
.tick{opacity:.85}.tick.dim{opacity:.18}.tick.hi,.tick.chain{fill:var(--hi)!important;opacity:1}
.info{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;min-height:1.5em;overflow-wrap:anywhere;color:var(--muted)}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
ol.chain li{margin:2px 0;overflow-wrap:anywhere}.warn{color:var(--warn)}
ul{padding-left:20px}
"""

JS = r"""
(function () {
  const NS = ['http:', '', 'www.w3.org', '2000', 'svg'].join('/');
  const rep = JSON.parse(document.getElementById('rep').textContent);
  const V = JSON.parse(document.getElementById('views').textContent);
  const clock = rep.cycles_per_us;
  const root = document.getElementById('app');
  function el(tag, cls, text, parent) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    if (parent) parent.appendChild(e);
    return e;
  }
  function sv(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  const cyc = c => (c === null || c === undefined) ? 'n/a' : Math.round(c).toLocaleString('en-US');
  const us = c => clock ? (c / clock).toFixed(2) + ' us' : '';
  const both = c => clock ? cyc(c) + ' (' + us(c) + ')' : cyc(c);
  const pct = (a, b) => b ? (100 * a / b).toFixed(0) + ' %' : '';
  const short = (s, n) => s.length > n ? s.slice(0, n - 1) + '…' : s;
  const stageColors = {};
  let nc = 0;
  function color(name) {
    if (name === 'sync') return 'var(--sync)';
    if (name === 'wait') return 'var(--c1)';
    if (name.indexOf('native ') === 0) return 'var(--native)';
    if (!(name in stageColors)) stageColors[name] = 'var(--c' + (nc++ % 10) + ')';
    return stageColors[name];
  }
  function section(title, note) {
    el('h2', '', title, root);
    if (note) el('p', 'note', note, root);
  }
  function table(parent, head, rows, left) {
    left = left || [0];
    const t = el('table', '', null, el('div', 'scroll', null, parent));
    const tr = el('tr', '', null, el('thead', '', null, t));
    head.forEach((h, n) => {
      const th = el('th', left.includes(n) ? 'l' : '', Array.isArray(h) ? h[0] : h, tr);
      if (Array.isArray(h) && h[1]) el('span', 'src', ' ' + h[1], th);
    });
    const tb = el('tbody', '', null, t);
    rows.forEach(r => {
      const row = el('tr', '', null, tb);
      r.forEach((c, n) => el('td', left.includes(n) ? 'l' : '', c, row));
    });
  }
  function legend(parent, items) {
    const lg = el('div', 'legend', null, parent);
    items.forEach(([fill, label]) => {
      const s = el('span', '', null, lg);
      el('span', 'sw', null, s).style.background = fill;
      s.append(label);
    });
  }

  // 1. Title and facts
  el('h1', '', V.title, root);
  const facts = el('p', 'facts', null, root);
  const fact = (k, v) => {
    const s = el('span', '', null, facts);
    el('b', '', k + ': ', s);
    s.append(String(v));
  };
  fact('kernel', rep.kernel || 'n/a');
  fact('clock', clock ? (clock / 1000).toFixed(3) + ' GHz (trace)'
                      : 'unknown: cycles only (the model assumes 2.4 GHz, estimate)');
  const phases = rep.shares || [[null, rep.share]];
  fact('unit share of the memory stream', phases.map((p, i) => p[1].toFixed(3) + (p[0] === null ? '' :
       ' for the first ' + Math.round(p[0] / 1024) + ' KiB of the unit')).join(', then ') + ' (model)');
  fact('waves traced', rep.waves + (rep.skipped.length ? ' (+' + rep.skipped.length + ' left out)' : ''));
  const su = rep.startup;
  if (su) fact('start-up (trace, launch context)', 'first instruction ' + us(su.first_instruction) +
       ' after the wave began' + (su.arguments === null || su.arguments === undefined ? '' :
       '; kernel arguments back after ' + us(su.arguments)) + '; the replay starts each wave there');
  if (rep.cold_scale && rep.cold_scale < 0.999) fact('cold loads', (rep.cold_scale * 100).toFixed(0) +
       ' % of their bytes reached memory (L2 counters of this kernel); the model streams that share');
  const occ = rep.occupancy;
  fact('occupancy', occ ? occ.waves_per_simd + ' waves per SIMD, limited by ' + occ.limit + ' (VGPR ' + occ.vgpr +
                          ', LDS ' + occ.lds + ' B; compiler)' : 'n/a');
  el('p', 'note', 'Times are shader cycles of the traced compute unit' +
     (clock ? ', microseconds from the trace’s own clock' : '') +
     '. Sources: trace = measured, model = machine model replay, estimate = assumed.', root);

  // 2. Top-down
  const TD = [['issue', 'issue'], ['stalled_at_issue', 'stalled at issue'], ['waiting_for_data', 'waiting for data'],
              ['barrier', 'barrier'], ['other_stall', 'other stall'], ['idle', 'idle']];
  section('Where each wave’s time goes', 'Mean wave lifetime per role, from the trace. Stalled at issue = a ' +
          'memory instruction could not issue; waiting for data = s_waitcnt.');
  rep.roles.forEach(r => {
    const c = el('div', 'card', null, root);
    el('h3', '', 'Role ' + r.name + ': ' + r.waves + ' wave(s), ' + both(r.empirical_wave) + ' per wave (trace)', c);
    const bar = el('div', 'bar', null, c);
    const tot = TD.reduce((a, [k]) => a + Math.max(0, r.topdown[k]), 0) || 1;
    TD.forEach(([k], n) => {
      const d = el('div', '', null, bar);
      d.style.width = (100 * Math.max(0, r.topdown[k]) / tot) + '%';
      d.style.background = 'var(--td' + n + ')';
      d.title = k;
    });
    legend(c, TD.map(([k, label], n) => ['var(--td' + n + ')', label + ' ' + cyc(r.topdown[k]) + ' (' +
                                          pct(r.topdown[k], r.empirical_wave) + ')']));
  });

  // 3. Three levels and two gaps
  section('Empirical, predicted and roof', 'Per role, mean over the batches (overlapping waves of one compute ' +
          'unit) that hold its waves. Structure loss = predicted − roof: what a better order, prefetch depth ' +
          'or pipeline could win. Unexplained = empirical − predicted: what the model lacks, or its error.');
  table(root, ['role', ['empirical', 'trace'], ['predicted', 'model'], ['roof', 'model'], ['binding', 'model'],
               ['structure loss', 'model'], ['unexplained', 'trace − model'], 'share',
               ['first data load', 'trace']],
        rep.roles.map(r => [r.name, both(r.empirical), both(r.predicted), both(r.roof), r.binding,
                            both(r.structure_loss), both(r.unexplained), pct(r.unexplained, r.empirical),
                            r.first_load ? both(r.first_load.latency) : 'n/a']));
  rep.roles.forEach(r => (r.notes || []).forEach(n => el('p', 'warn', 'Role ' + r.name + ': ' + n + '.', root)));
  rep.roles.forEach(r => {
    const b = r.bounds, ps = r.predicted_split;
    el('p', 'muted', 'Role ' + r.name + ' bounds (model): ' + Object.keys(b).map(k => k + ' ' + cyc(b[k])).join(', ') +
       '. Predicted split: stalled at issue ' + cyc(ps.stalled_at_issue) + ', waiting for data ' +
       cyc(ps.waiting_for_data) + ', barrier ' + cyc(ps.barrier) + '.', root);
  });

  // 4. Stage table and ranked gaps
  section('Stages', 'Per wave, mean over the role. A wait is charged to the stage of the latest load it waited ' +
          'for; a barrier to sync. Unmarked code shows as native <class>. † uses a parameter measured on ' +
          'this kernel (from_target).');
  rep.roles.forEach(r => {
    el('h3', '', 'Role ' + r.name, root);
    const rows = r.stages.slice().sort((a, b) => b.empirical - a.empirical).map(s => [
      s.name + (s.mem ? ' (' + s.mem + ')' : '') + (s.from_target ? ' †' : ''), cyc(s.empirical),
      cyc(s.predicted), cyc(s.bound), cyc(s.predicted - s.bound), cyc(s.empirical - s.predicted),
      cyc(s.reorderable), cyc(s.chained), cyc(s.if_free_gain)]);
    table(root, ['stage', ['empirical', 'trace'], ['predicted', 'model'], ['bound', 'model'], ['structure', 'model'],
                 ['unexplained', 'trace − model'], ['reorderable', 'trace'], ['chained', 'trace'],
                 ['if free', 'model']], rows);
    const top = (f, n) => r.stages.slice().sort((a, b) => f(b) - f(a)).filter(s => f(s) > 0).slice(0, n)
                                  .map(s => s.name + ' ' + cyc(f(s))).join(', ') || 'none';
    el('p', 'muted', 'Largest unexplained: ' + top(s => s.empirical - s.predicted, 4) +
       '. Largest structure loss: ' + top(s => s.predicted - s.bound, 4) +
       '. Largest gain if free: ' + top(s => s.if_free_gain, 4) + '.', root);
  });

  function axis(svg, x0, x1, tmax, y, below) {
    const n = 5;
    for (let k = 0; k <= n; k++) {
      const t = tmax * k / n, x = x0 + (x1 - x0) * k / n;
      sv('line', {x1: x, x2: x, y1: y - 3, y2: y + 3, class: 'ax'}, svg);
      const anchor = k === 0 ? 'start' : k === n ? 'end' : 'middle';
      sv('text', {x: x, y: below ? y + 14 : y - 6, 'text-anchor': anchor, class: 'axt'}, svg).textContent =
        below ? us(t) : cyc(t);
    }
  }

  // 5. Stage view
  section('Stage view', 'One row per stage of the role’s first wave: the upper lane is the trace, the lower ' +
          'lane the model’s replay. Arcs join stages: register, wait, and LDS across a barrier (dashed, ' +
          'inferred).');
  V.roles.forEach(r => {
    const c = el('div', 'card', null, root);
    el('h3', '', 'Role ' + r.name + ' (' + r.wave + ')', c);
    const L = 150, W = 1000, R = 12, rowH = 26, top = 24;
    const H = top + r.stage_rows.length * rowH + (clock ? 24 : 8);
    const tmax = Math.max(1, ...r.emp.map(s => s[3]), ...r.pre.map(s => s[3]));
    const sx = t => L + (W - L - R) * t / tmax;
    const svg = sv('svg', {viewBox: '0 0 ' + W + ' ' + H, role: 'img'}, el('div', 'scroll', null, c));
    axis(svg, L, W - R, tmax, top - 4, false);
    if (clock) axis(svg, L, W - R, tmax, top + r.stage_rows.length * rowH + 2, true);
    r.stage_rows.forEach((name, n) => {
      const y = top + n * rowH;
      sv('line', {x1: L, x2: W - R, y1: y + rowH - 2, y2: y + rowH - 2, class: 'ax'}, svg);
      sv('text', {x: L - 6, y: y + 15, 'text-anchor': 'end'}, svg).textContent = short(name, 22);
    });
    const bars = (spans, lane) => spans.forEach(([row, pass, a, b]) => {
      const y = top + row * rowH + 2 + lane * 11;
      const rc = sv('rect', {x: sx(a), y: y, width: Math.max(1, sx(b) - sx(a)), height: 9, rx: 1.5}, svg);
      rc.style.fill = color(r.stage_rows[row]);
      if (lane) rc.style.opacity = '0.5';
      sv('title', {}, rc).textContent = r.stage_rows[row] + ' pass ' + pass + (lane ? ' (model) ' : ' (trace) ') +
        cyc(a) + ' to ' + cyc(b);
    });
    bars(r.emp, 0);
    bars(r.pre, 1);
    r.arcs.forEach(([f, t, kind, ta, tb]) => {
      const y1 = top + f * rowH + 6, y2 = top + t * rowH + 6, x1 = sx(ta), x2 = sx(tb);
      const d = 'M' + x1 + ',' + y1 + ' C' + (x1 + 30) + ',' + y1 + ' ' + (x2 - 30) + ',' + y2 + ' ' + x2 + ',' + y2;
      const p = sv('path', {d: d, fill: 'none'}, svg);
      p.style.stroke = 'var(--' + kind + ')';
      p.style.strokeWidth = '1.3';
      if (kind === 'lds') p.setAttribute('stroke-dasharray', '4 3');
      sv('title', {}, p).textContent = kind + ' arc: ' + r.stage_rows[f] + ' → ' + r.stage_rows[t] +
        (kind === 'lds' ? ' (inferred)' : '');
    });
    legend(c, [['var(--reg)', 'register arc'], ['var(--wait)', 'wait arc'], ['var(--lds)', 'LDS link (inferred)']]);
  });

  // 6. Wave view
  section('Wave view', 'One block per wave, rows by stage or instruction class; a tick per instruction, a bar per ' +
          'wait. Point at an instruction to see its producers and consumers. Highlighted on load: the chain ' +
          'behind the wave’s longest wait.');
  V.roles.forEach(r => {
    el('h3', '', 'Role ' + r.name, root);
    r.waves.forEach(w => {
      const c = el('div', 'card', null, root);
      el('div', 'muted', w.name + ': ' + w.ev.length + ' instructions', c);
      const L = 150, W = 1000, R = 12, rowH = 13, top = 20;
      const H = top + w.rows.length * rowH + 6;
      const tmax = Math.max(1, ...w.ev.map(e => e[0] + e[1]));
      const sx = t => L + (W - L - R) * t / tmax;
      const svg = sv('svg', {viewBox: '0 0 ' + W + ' ' + H}, el('div', 'scroll', null, c));
      axis(svg, L, W - R, tmax, top - 4, false);
      w.rows.forEach((name, n) => {
        sv('text', {x: L - 6, y: top + n * rowH + 10, 'text-anchor': 'end'}, svg).textContent = short(name, 24);
      });
      const ticks = w.ev.map((e, i) => {
        const bar = w.rows[e[3]] === 'wait' || w.rows[e[3]] === 'sync';
        const x = sx(e[0]), wd = bar ? Math.max(1.5, sx(e[0] + e[1]) - x) : 1.5;
        const rc = sv('rect', {x: x, y: top + e[3] * rowH + 1, width: wd, height: rowH - 3, class: 'tick',
                               'data-i': i}, svg);
        rc.style.fill = color(w.rows[e[3]]);
        return rc;
      });
      const prod = {}, cons = {};
      w.prod.forEach(([d, s]) => { (prod[d] = prod[d] || []).push(s); (cons[s] = cons[s] || []).push(d); });
      const info = el('div', 'info', null, c);
      const chainSet = new Set(w.chain);
      const chainText = w.chain.length ? 'chain behind the longest wait: ' +
        w.chain.map(i => '#' + i + ' ' + V.texts[w.ev[i][4]]).join(' ← ') : '';
      const reset = () => {
        ticks.forEach((t, i) => { t.classList.remove('hi', 'dim'); t.classList.toggle('chain', chainSet.has(i)); });
        info.textContent = chainText;
      };
      reset();
      svg.addEventListener('mouseover', ev => {
        const i = ev.target.getAttribute && ev.target.getAttribute('data-i');
        if (i === null || i === undefined) return;
        const n = +i, e = w.ev[n], rel = new Set([n].concat(prod[n] || [], cons[n] || []));
        ticks.forEach((t, k) => {
          t.classList.remove('chain');
          t.classList.toggle('hi', rel.has(k));
          t.classList.toggle('dim', !rel.has(k));
        });
        info.textContent = '#' + n + ' ' + V.texts[e[4]] + ' | trace: start ' + cyc(e[0]) + ', ' + cyc(e[1]) +
          ' cycles, stall ' + cyc(e[2]) + ' | model: ' + cyc(e[5]) + ' to ' + cyc(e[6]) + ' | producers ' +
          (prod[n] || []).map(x => '#' + x).join(' ') + ' | consumers ' + (cons[n] || []).map(x => '#' + x).join(' ');
      });
      svg.addEventListener('mouseleave', reset);
    });
    if (r.hidden) el('p', 'note', r.hidden + ' more wave(s) of role ' + r.name + ' are not drawn.', root);
  });

  // 7. Chains
  section('Chain behind the longest wait', 'Per role: the wave with the longest single s_waitcnt, and the ' +
          'register producers behind the load it waited for, back to a kernel argument (trace).');
  rep.roles.forEach(r => {
    if (!r.chains.length) {
      el('p', 'muted', 'Role ' + r.name + ': no wait with a known source.', root);
      return;
    }
    const ch = r.chains[0];
    el('p', '', 'Role ' + r.name + ', ' + ch.wave + ': wait of ' + both(ch.wait_cycles) + ' for', root);
    const ol = el('ol', 'chain', null, root);
    ch.steps.forEach(s => {
      const li = el('li', '', null, ol);
      el('code', '', s.text, li);
      li.append(' | ' + (s.stage || 'unmarked') + ', line ' + (s.line || '?') + ', at ' + cyc(s.start));
    });
  });

  // 8. Parameters
  section('Model parameters', 'The machine model used for this page. † measured on a kernel the model ' +
          'explains (from_target).');
  table(root, ['name', 'value', 'unit', 'kind', 'source', 'date'], rep.params.map(p =>
    [p.name + (p.from_target ? ' †' : ''), Array.isArray(p.value) ? p.value.join(', ') : p.value, p.unit,
     p.kind, p.source, p.date]), [0, 2, 3, 4, 5]);

  // 9. Notes
  section('Notes');
  const ul = el('ul', '', null, root);
  const note = (text, cls) => el('li', cls || '', text, ul);
  note('The replay follows the recorded control flow: a loop that polled N times in the trace polls N times in ' +
       'the prediction.');
  note('Workgroups are inferred (waves dispatched together on different SIMDs), not given by the trace.');
  const unmeasured = rep.params.filter(p => /not measured|^estimate/.test(p.source)).length;
  if (unmeasured) note(unmeasured + ' of ' + rep.params.length + ' model parameters are not measured on this machine ' +
                       '(copied or estimated): read the prediction as a first guess.', 'warn');
  if (rep.stages_by === 'inline chain') {
    note('Stages by inline chain: the first marked frame from the kernel body inward names an ' +
         'instruction\u2019s stage.');
  } else if (rep.stages_by === 'innermost line') {
    note('Stages by innermost line: no inline chains, so an instruction inlined from a helper takes the stage of the ' +
         'helper\u2019s own line (marks inside helpers).', 'warn');
  }
  note('A // @loop mark numbers the passes of a loop that branches back or recurses through inline frames; a ' +
       'fully unrolled loop shows as one pass.');
  if (rep.bad_groups) note(rep.bad_groups + ' workgroup(s) failed the barrier check: barriers not replayed for ' +
                           'them.', 'warn');
  rep.skipped.forEach(([w, why]) => note('Left out: ' + w + ': ' + why + '.', 'warn'));
  if (rep.unknown_opcodes.length) {
    note('Opcodes the register rules do not know (first operand taken as written): ' +
         rep.unknown_opcodes.join(', ') + '.', 'warn');
  } else {
    note('Every opcode is known to the register rules.');
  }
  if (rep.missing_waits) note(rep.missing_waits + ' wait source(s) named code that had not run before the wait.',
                              'warn');
  if (V.lds_links.length) {
    note('LDS links (inferred from barriers): ' + V.lds_links.map(([a, b]) => a + ' → ' + b).join(', ') + '.');
  }
})();
"""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{title}}</title>
<style>""" + CSS + """</style>
</head>
<body>
<main id="app"></main>
<script type="application/json" id="rep">{{rep}}</script>
<script type="application/json" id="views">{{views}}</script>
<script>""" + JS + """</script>
</body>
</html>
"""
