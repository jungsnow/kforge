import pytest

from kforge.roofline.model import Param, load_model
from conftest import REPO

SHIPPED = REPO / "knowledge/machines/gfx950.toml"
GOOD = SHIPPED.read_text()


def test_shipped_model_loads_and_converts():
    m = load_model(SHIPPED)
    assert m.arch == "gfx950" and m.params["mfma"].value == 19 and m.params["dirty_line_factor"].from_target
    assert m.cycles("first_load_ns", 2380.0) == pytest.approx(m.params["first_load_ns"].value * 2.38)   # ns at 2.38 GHz
    assert m.cycles("mfma", 2380.0) == 19
    assert m.bytes_per_cycle("unit_bytes_per_us", 2000.0) == pytest.approx(m.params["unit_bytes_per_us"].value / 2000)
    assert all(p.source and p.date and p.means for p in m.params.values())


def test_shipped_model_has_every_parameter_the_predictor_reads():
    m = load_model(SHIPPED)
    names = {f"issue_{r}" for r in ("alu", "control", "memory", "lds", "wait", "barrier")} | {
        "mfma", "lds_read", "lds_write", "simd_share", "load_window", "first_load_ns", "load_latency_ns",
        "load_gap_ns", "hot_load_ns", "unit_bytes_per_us", "chip_bytes_per_us", "dirty_line_factor", "launch_ns"}
    assert names <= set(m.params) and m.params["simd_share"].value == (1.0, 1.47)
    assert m.params["lds_read"].value == (60, 67, 74) and m.params["lds_write"].value == (37, 55, 104)
    assert [p.name for p in m.params.values() if p.from_target] == ["dirty_line_factor"]
    assert {p.kind for p in m.params.values()} == {"cycles", "time", "count"}     # count: the machine's units


def test_replace_returns_a_new_model():
    m = load_model(SHIPPED)
    w = m.params["load_window"].value
    assert m.replace(load_window=w + 3).params["load_window"].value == w + 3 and m.params["load_window"].value == w


def test_replace_of_an_unknown_parameter_fails():
    with pytest.raises(KeyError):
        load_model(SHIPPED).replace(warp_speed=9)


def test_cycles_of_a_rate_is_refused():
    with pytest.raises(ValueError, match="unit_bytes_per_us"):
        load_model(SHIPPED).cycles("unit_bytes_per_us", 2000.0)


@pytest.mark.parametrize("old, new", [('kind = "cycles"', 'kind = "weeks"'), ('unit = "cycles"', 'unit = ""'),
                                      ('date = "2026-11-11"', 'date = ""'), ("value = 4", 'value = "four"')])
def test_a_bad_entry_is_named(tmp_path, old, new):
    p = tmp_path / "m.toml"
    p.write_text(GOOD.replace(old, new, 1))      # GOOD's first entry is issue_alu
    with pytest.raises(ValueError, match="issue_alu"):
        load_model(p)


def test_param_defaults_to_not_from_target():
    assert Param("x", 1.0, "ns", "time", "m", "s", "d").from_target is False


def test_units_are_a_count_of_the_machine():
    m = load_model(SHIPPED)
    assert m.params["units"].value == 256 and m.params["units"].kind == "count"


def test_the_mi325x_file_is_gfx942_and_says_what_is_measured():
    """g28's pure reads (2026-11-25, refitted 2026-11-30): stream rate and gap fitted, latencies read from the traces,
    the window not identified (gfx950's value); everything else is still gfx950's, and says so."""
    m = load_model(REPO / "knowledge/machines/mi325x.toml")
    g = load_model(SHIPPED)
    assert m.arch == "gfx942" and set(m.params) == set(g.params) and m.params["units"].value == 304
    fitted, read = {"chip_bytes_per_us"}, {"first_load_ns", "load_latency_ns"}
    assert all(m.params[n].source.startswith("fitted on pure read, g28") for n in fitted)
    assert all(m.params[n].source.startswith("read from the traces, g28") for n in read)
    assert m.params["load_window"].source.startswith("gfx950.toml's value; not identified")
    assert "not identified" in m.params["load_gap_ns"].source
    assert 5_000_000 < m.params["chip_bytes_per_us"].value < 6_000_000          # below the 6 TB/s data sheet
    assert 300 < m.params["first_load_ns"].value < 600                           # the traces show 321 to 539 ns
    copied = [p for n, p in m.params.items() if n not in fitted | read | {"units", "load_window", "load_gap_ns"}]
    assert all("copied from gfx950.toml; not measured on MI325X" in p.source and p.date == "2026-11-23" for p in copied)
