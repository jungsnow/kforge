import time

import pytest

from kforge import inbox
from kforge.beams import pick_beam, pick_parent
from kforge.config import Beam

A, B, C = Beam("exploit", "exploit", 2), Beam("nm", "near_miss", 1), Beam("w8", "structural", 1)
INC = {"id": "ckpt-00", "dir": "/ckpt"}


def test_smooth_weighted_round_robin():
    swrr, seq = {}, []
    for _ in range(8):
        seq.append(pick_beam([A, B, C], swrr, {"exploit", "nm", "w8"}).name)
    assert (seq.count("exploit"), seq.count("nm"), seq.count("w8")) == (4, 2, 2)
    assert not any(seq[i] == seq[i + 1] == seq[i + 2] for i in range(len(seq) - 2))


def test_unavailable_beam_is_skipped():
    swrr = {}
    names = {pick_beam([A, B, C], swrr, {"exploit", "w8"}).name for _ in range(6)}
    assert names == {"exploit", "w8"}
    with pytest.raises(LookupError):
        pick_beam([A], {}, set())


ROWS = [
    {"id": "0001", "beam": "w8", "verdict": "regress", "score_us": 120.0, "dir": "attempts/0001"},
    {"id": "0002", "beam": "w8", "verdict": "check_fail", "score_us": None, "dir": "attempts/0002"},
    {"id": "0003", "beam": "exploit", "verdict": "near_miss", "score_us": 99.0, "dir": "attempts/0003"},
    {"id": "0004", "beam": "exploit", "verdict": "near_miss", "score_us": 98.0, "dir": "attempts/0004"},
    {"id": "0005", "beam": "w8", "verdict": "neutral", "score_us": 110.0, "dir": "attempts/0005"},
]


def test_parents():
    assert pick_parent(A, ROWS, INC, {}) == INC
    assert pick_parent(B, ROWS, INC, {})["id"] == "0004"
    assert pick_parent(B, ROWS, INC, {"0004": 2})["id"] == "0003"
    assert pick_parent(C, ROWS, INC, {})["id"] == "0005"
    assert pick_parent(Beam("fresh", "structural"), ROWS, INC, {}) == INC


def test_inbox(tmp_path):
    k = tmp_path / "k.cu"
    k.write_text("// mine\n")
    inbox.add(tmp_path, "idea", "try 32x32x8 MFMA")
    time.sleep(0.01)
    inbox.add(tmp_path, "try", "hand-tuned ring", file=k)
    items = inbox.items(tmp_path)
    assert [i.kind for i in items] == ["idea", "try"]
    assert len({i.id for i in items}) == 2
    assert (tmp_path / "inbox" / items[1].file).read_text() == "// mine\n"
    with pytest.raises(ValueError):
        inbox.add(tmp_path, "shout", "x")


def _nm(i, obj, parent="0000", worst=1.0):
    return {"id": i, "verdict": "near_miss", "objective": obj, "parent": parent, "per_case": {"a": worst, "b": 1.01}}


def test_stack_candidates_combine_the_best_near_misses_up_to_the_bar():
    from kforge.beams import stack_candidates
    rows = [_nm("0001", 0.004), _nm("0002", 0.003), _nm("0003", 0.006), _nm("0004", -0.001)]
    picked = [r["id"] for r in stack_candidates(rows, {}, set(), set(), 0.0075)]
    assert picked == ["0003", "0001"]                     # best first, stop once 1.3 x the bar is reached


def test_stack_candidates_skip_chains_regressions_and_used_ones():
    from kforge.beams import MAX_EXPAND, stack_candidates
    rows = [_nm("0001", 0.004), _nm("0002", 0.005, parent="0001"),       # a port of 0001: keep only the better
            _nm("0003", 0.006, worst=0.98),                                 # a case below -1 %
            _nm("0004", 0.006), _nm("0005", 0.006), _nm("0006", 0.006)]
    picked = [r["id"] for r in stack_candidates(rows, {"0005": MAX_EXPAND}, {"0006"}, set(), 0.0075)]
    assert picked == ["0004", "0002"]
    assert stack_candidates(rows[:2], {}, set(), set(), 0.0075) == []      # one idea alone is no stack


def test_stack_chains_walk_through_rows_outside_the_pool():
    from kforge.beams import MAX_EXPAND, stack_candidates
    rows = [{"id": "0001", "verdict": "near_miss", "objective": 0.009, "parent": "0000", "per_case": {"a": 1.01}},
            _nm("0002", 0.006, parent="0001"), _nm("0003", 0.005, parent="0001"), _nm("0004", 0.004)]
    # 0001 was expanded twice (out of the pool): 0002 and 0003 both carry its change, so only one of them stacks
    picked = [r["id"] for r in stack_candidates(rows, {"0001": MAX_EXPAND}, set(), {"0000"}, 0.0075)]
    assert picked == ["0002", "0004"]


def test_a_large_near_miss_does_not_block_the_stack():
    from kforge.beams import stack_candidates
    rows = [_nm("0001", 0.012), _nm("0002", 0.003)]                 # 0001 alone is over 1.3 x the bar
    assert [r["id"] for r in stack_candidates(rows, {}, set(), set(), 0.0075)] == ["0001", "0002"]


def test_beam_config_rejects_unknown_keys_and_string_steps(tmp_path):
    import pytest
    from kforge.config import _beam
    with pytest.raises(ValueError, match="unknown keys"):
        _beam({"name": "b", "kind": "structural", "budget": 12}, tmp_path)
    with pytest.raises(ValueError, match="steps must be a list"):
        _beam({"name": "b", "kind": "structural", "steps": "one step"}, tmp_path)
