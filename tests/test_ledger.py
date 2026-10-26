import json
import threading

from kforge.ledger import Ledger


def test_ids_increase_across_instances(tmp_path):
    assert Ledger(tmp_path).next_id() == "0001"
    assert Ledger(tmp_path).next_id() == "0002"


def test_append_writes_jsonl_and_tsv(tmp_path):
    led = Ledger(tmp_path)
    led.append({"id": "0001", "beam": "exploit", "parent": "ckpt", "verdict": "win", "objective": 0.031,
                "dlines": 4, "cost_usd": 1.25, "idea": "hoist\tthe LDS\nbase"})
    led.append({"id": "0002", "beam": "exploit", "parent": "0001", "verdict": "build_fail", "idea": "x"})
    assert [r["id"] for r in led.rows()] == ["0001", "0002"]
    tsv = (tmp_path / "results.tsv").read_text().splitlines()
    assert tsv[0].split("\t") == ["id", "beam", "parent", "verdict", "objective", "dlines", "cost_usd", "idea"]
    assert tsv[1].split("\t") == ["0001", "exploit", "ckpt", "win", "+3.10%", "4", "1.25", "hoist the LDS base"]
    assert tsv[2].split("\t")[4] == ""


def test_bury(tmp_path):
    led = Ledger(tmp_path)
    led.bury({"id": "0007", "beam": "waves8", "verdict": "regress", "idea": "triple-buffer K",
              "reasons": ["regressed: P100k_s20 -4.1%"]})
    assert (tmp_path / "graveyard.md").read_text().splitlines()[-1] == \
        "- [0007] (waves8) triple-buffer K — regress: regressed: P100k_s20 -4.1%"


def test_state_is_atomic_and_thread_safe(tmp_path):
    led = Ledger(tmp_path)
    led.save_state(dict(led.state(), incumbent={"id": "ckpt"}))
    assert json.loads((tmp_path / "state.json").read_text())["incumbent"] == {"id": "ckpt"}
    assert not list(tmp_path.glob("*.tmp"))

    def bump(s):
        s["promotions"] += 1

    threads = [threading.Thread(target=led.update_state, args=(bump,)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert led.state()["promotions"] == 8
