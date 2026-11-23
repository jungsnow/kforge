import json
import re

from kforge.roofline.diff import report
from kforge.roofline.page import render, render_untraced
from kforge.roofline.predict import predict
from test_roofline_diff import CHAIN_LAU, CHAIN_TL, LAU, MODEL, TL

REP = report(LAU, TL, MODEL, 1.0)
PRED = predict(TL, LAU, MODEL, 1.0)


def embedded(html: str, ident: str):
    m = re.search(rf'<script type="application/json" id="{ident}">(.*?)</script>', html, re.S)
    return json.loads(m.group(1).replace("<\\/", "</"))


def test_page_is_self_contained_and_carries_the_report():
    html = render(REP, TL, PRED, "k1_i512_t1 · T1 · replay")
    assert "<title>k1_i512_t1 · T1 · replay</title>" in html
    assert "http://" not in html and "https://" not in html                 # no network: a local file
    assert "prefers-color-scheme: dark" in html and 'name="viewport"' in html
    assert embedded(html, "rep") == REP


def test_page_names_what_was_left_out():
    rep = dict(REP, skipped=[["SE0 SIMD1 slot2", "not fully stitched"]], unknown_opcodes=["x_frob"], bad_groups=1)
    html = render(rep, TL, PRED, "t")
    assert "not fully stitched" in html and "x_frob" in html and "barriers not replayed" in html


def test_text_from_the_trace_cannot_inject_markup():
    rep = json.loads(json.dumps(REP))
    rep["kernel"] = "</script><b>x"
    html = render(rep, TL, PRED, "<i>t</i>")
    assert "</script><b>x" not in html and "<i>t</i>" not in html and embedded(html, "rep")["kernel"] == "</script><b>x"


def test_views_carry_both_lanes_and_the_chain():
    rep = report(CHAIN_LAU, CHAIN_TL, MODEL, 1.0)
    views = embedded(render(rep, CHAIN_TL, predict(CHAIN_TL, CHAIN_LAU, MODEL, 1.0), "t"), "views")
    role = views["roles"][0]
    assert role["stage_rows"][:3] == ["args", "routing", "weights"] and role["emp"] and role["pre"]
    wave = role["waves"][0]
    assert len(wave["ev"]) == 8 and wave["chain"] == [5, 4, 2, 1, 0] and role["hidden"] == 0


def test_wave_view_is_capped_at_eight_waves_per_role():
    from roofline_util import prog
    tl, lau = prog(["v_add_f32 v1, v2, v3"], waves=[(s % 4, s // 4) for s in range(10)])
    rep = report(lau, tl, MODEL, 1.0)
    views = embedded(render(rep, tl, predict(tl, lau, MODEL, 1.0), "t"), "views")
    assert len(views["roles"][0]["waves"]) == 8 and views["roles"][0]["hidden"] == 2


def test_untraced_launches_get_a_line_not_a_page():           # Review Focus 5
    assert "not traced" in render_untraced(["kx0_s9"], "T64") and "kx0_s9" in render_untraced(["kx0_s9"], "T64")
    assert "<b>" not in render_untraced(["<b>"], "T64")


def test_page_says_what_loop_passes_mean():
    assert "fully unrolled loop shows as one pass" in render(REP, TL, PRED, "t")


def test_page_prints_the_role_notes():
    rep = json.loads(json.dumps(REP))
    rep["roles"][0]["notes"] = ["roof above predicted: the model is inconsistent for this role"]
    html = render(rep, TL, PRED, "t")
    assert "(r.notes || []).forEach" in html and embedded(html, "rep")["roles"][0]["notes"] == rep["roles"][0]["notes"]


def test_page_says_when_the_cost_file_is_not_measured():
    rep = json.loads(json.dumps(REP))
    rep["params"][0]["source"] = "copied from gfx950.toml; not measured on MI325X"
    html = render(rep, TL, PRED, "t")
    assert "parameters are not measured on this machine" in html
