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
