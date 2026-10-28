import re
import threading
import time

import pytest

from kforge import inbox
from kforge.agent import AgentResult
from kforge.config import Beam, RunCfg
from kforge.loop import Loop, init_run


def cost(d, tag="cost"):
    text = (d / "kernel.cu").read_text()
    m = re.search(rf"// {tag}: (\d+)", text)
    return float(m.group(1)) if m else None


def fake_submit(job_id, mode, cand, inc, out_dir, cases, repeats):
    text = (cand / "kernel.cu").read_text()
    if "nobuild" in text:
        return {"status": "build_fail", "build": {"cand": {"ok": False}}, "reason": "error: expected ';'"}
    c, i = cost(cand), cost(inc)
    timings = {"P8K_s20": {"target": True, "floor_us": 10.0,
                           "runs": [{"cand_us": c, "inc_us": i, "prod_us": 400.0}] * repeats}}
    if mode == "confirm":
        h = cost(cand, "hidden") or c
        timings["H1"] = {"hidden": True, "runs": [{"cand_us": h, "inc_us": cost(inc, "hidden") or i}] * repeats}
    return {"status": "ok", "build": {"cand": {"ok": True, "resources": {}}}, "identity": {"ok": True},
            "checks": [{"case": "P8K_s20", "set": "visible", "passed": "broken" not in text}], "timings": timings}


class FakeAgent:
    """Each call writes the next scripted kernel; None means the agent call fails."""

    def __init__(self, *kernels):
        self.kernels, self.calls = list(kernels), 0

    def __call__(self, adir, cfg, ro_dirs):
        self.calls += 1
        k = self.kernels.pop(0)
        if k is None:
            return AgentResult(False, error="budget exceeded")
        (adir / "kernel.cu").write_text(k)
        return AgentResult(True, answer={"idea": f"idea {self.calls}", "expected_gain_pct": 5, "arithmetic": "x"},
                           cost_usd=0.5)


def make(repo, agent, submit=fake_submit, tidy=False):
    run = repo / "runs" / "r1"
    init_run(repo, run, RunCfg(name="r1", op="demo", host="local", tidy=tidy,
                               beams=[Beam("exploit", "exploit", 2), Beam("nm", "near_miss", 1)]))
    loop = Loop(repo, run, submit=submit, agent_fn=agent, reachable=lambda: True)
    loop.busy_wait_s = 0
    loop.calibrate()
    return loop


def test_win_is_confirmed_and_promoted(kb):
    loop = make(kb, FakeAgent("// cost: 90\n__global__ void k() {}\n"))
    assert loop.ledger.state()["incumbent"]["board"][0]["us"] == 100.0
    loop.run(1, poll_s=0.01)
    row = loop.ledger.rows()[0]
    assert (row["verdict"], row["promoted"], row["explore"]) == ("win", True, "win")
    st = loop.ledger.state()
    assert st["incumbent"]["id"] == "0001" and st["promotions"] == 1
    ck = loop.dir / st["incumbent"]["dir"]
    assert ck.name == "01-idea-1" and "cost: 90" in (ck / "kernel.cu").read_text()
    assert "| P8K_s20 | 100.0 | 90.0 | 1.111x |" in (ck / "NOTES.md").read_text()
    assert "TASK.md" in {p.name for p in (loop.dir / "attempts" / "0001").iterdir()}


def test_failures_and_the_graveyard(kb):
    loop = make(kb, FakeAgent("// cost: 90 broken\n", "// nobuild\n", None, "// cost: 100\n__global__ void k2() {}\n"))
    loop.run(4, poll_s=0.01)
    verdicts = [r["verdict"] for r in loop.ledger.rows()]
    assert verdicts == ["check_fail", "build_fail", "inconclusive", "neutral"]
    grave = (loop.dir / "graveyard.md").read_text()
    assert "[0001]" in grave and "[0004]" in grave
    assert "[0002]" not in grave and "[0003]" not in grave


def test_idea_is_consumed_once_and_try_skips_the_agent(kb, tmp_path):
    agent = FakeAgent("// cost: 99\n", "// cost: 101\n")
    loop = make(kb, agent)
    inbox.add(loop.dir, "idea", "use 32x32x8 MFMA")
    mine = tmp_path / "mine.cu"
    mine.write_text("// cost: 80\n")
    inbox.add(loop.dir, "try", "hand-written ring", file=mine)
    inbox.add(loop.dir, "note", "focus on 100K")
    loop.run(3, poll_s=0.01)
    rows = loop.ledger.rows()
    assert [r["kind"] for r in rows] == ["human", "human", "exploit"]
    assert rows[1]["source"] == "human" and rows[1]["verdict"] == "win"
    assert agent.calls == 2
    assert "focus on 100K" in (loop.dir / "attempts" / "0003" / "TASK.md").read_text()


def test_hidden_regression_blocks_promotion_without_naming_the_case(kb):
    loop = make(kb, FakeAgent("// cost: 90\n// hidden: 130\n"))
    loop.run(1, poll_s=0.01)
    row = loop.ledger.rows()[0]
    assert (row["explore"], row["verdict"]) == ("win", "near_miss")
    assert "hidden-1" in row["reasons"][0] and "H1" not in str(row)
    assert loop.ledger.state()["incumbent"]["id"] == "ckpt-00-base"


def test_promotion_race_demotes_the_late_winner(kb):
    def racing_submit(job_id, mode, cand, inc, out_dir, cases, repeats):
        if mode == "confirm":
            loop.ledger.update_state(lambda s: s["incumbent"].update(id="0999", perf_id="0999"))
        return fake_submit(job_id, mode, cand, inc, out_dir, cases, repeats)

    loop = make(kb, FakeAgent("// cost: 90\n"), submit=racing_submit)
    loop.run(1, poll_s=0.01)
    row = loop.ledger.rows()[0]
    assert row["verdict"] == "near_miss" and "incumbent changed" in row["reasons"][0]


def test_stop_and_pause(kb):
    loop = make(kb, FakeAgent("// cost: 90\n"))
    (loop.dir / "STOP").touch()
    loop.run(3, poll_s=0.01)
    assert loop.ledger.rows() == []
    (loop.dir / "STOP").unlink()
    (loop.dir / "PAUSE").touch()
    t = threading.Thread(target=loop.run, args=(1, 0.01))
    t.start()
    time.sleep(0.2)
    assert loop.ledger.rows() == []
    (loop.dir / "PAUSE").unlink()
    t.join(5)
    assert len(loop.ledger.rows()) == 1


def test_tidy_follows_a_promotion(kb):
    loop = make(kb, FakeAgent("// cost: 90\nint  x ;\n", "// cost: 90\n// why: keep it short\nint x;\n"), tidy=True)
    loop.run(2, poll_s=0.01)
    rows = loop.ledger.rows()
    assert [r["kind"] for r in rows] == ["exploit", "tidy"]
    assert rows[1]["verdict"] == "neutral" and rows[1]["promoted"]
    st = loop.ledger.state()
    ck = loop.dir / st["incumbent"]["dir"]
    assert st["promotions"] == 1 and ck.name == "01-idea-1"
    assert "why: keep it short" in (ck / "kernel.cu").read_text()
    assert (ck / "kernel.raw.cu").read_text() == "// cost: 90\nint  x ;\n"
    notes = (ck / "NOTES.md").read_text()                # the win's notes stay; the tidy's follow them
    assert notes.index(f"# {rows[0]['id']}:") < notes.index(f"# {rows[1]['id']}:")
    assert (ck / "result.raw.json").exists()             # the win's timed result, kept beside the tidy's


def test_one_loop_per_run(kb):
    loop = make(kb, FakeAgent())
    (loop.dir / "loop.pid").write_text("1")
    with pytest.raises(RuntimeError, match="already runs"):
        loop.run(1)


def test_structural_steps_are_not_buried_and_errors_are_logged(kb):
    from kforge.config import write_run, load_run
    loop = make(kb, FakeAgent("// cost: 120\n__global__ void k() {}\n"))
    cfg = load_run(loop.dir)
    cfg.beams = [Beam("w8", "structural", 1, "redesign")]
    write_run(loop.dir, cfg)
    loop.run(1, poll_s=0.01)
    row = loop.ledger.rows()[0]
    assert row["verdict"] == "regress" and not (loop.dir / "graveyard.md").exists()

    def broken(adir, cfg, ro):
        raise RuntimeError("disk full")

    loop.agent_fn = broken
    loop.run(1, poll_s=0.01)
    row = loop.ledger.rows()[1]
    assert row["verdict"] == "inconclusive" and "disk full" in row["reasons"][0]


def test_loc_counts_code_not_comments():
    from kforge.loop import loc
    cu = ("// header\n/* block\n   * still comment\n */\n#pragma unroll\n  *reinterpret_cast<int*>(p) = 1;\n"
          "int x; // trailing\n/* one-line */ int y;\n\n")
    assert loc(cu) == 4
    assert loc("# c\nimport math\n\nx = 1  # t\n", python=True) == 2


def test_slug_cuts_at_a_word():
    from kforge.loop import slug
    assert slug("Compute exp once per element (list comprehension reused)") == "compute-exp-once-per-element"
    assert slug("") == "change"


def test_busy_gpu_retries_the_same_candidate_and_failures_back_off(kb):
    calls = []

    def busy_then_ok(job_id, mode, cand, inc, out_dir, cases, repeats):
        calls.append(mode)
        if mode == "explore" and calls.count("explore") == 1:
            return {"status": "gpu_busy", "reason": "someone's job"}
        return fake_submit(job_id, mode, cand, inc, out_dir, cases, repeats)

    agent = FakeAgent("// cost: 90\n", None, None)
    loop = make(kb, agent, submit=busy_then_ok)
    loop.run(1, poll_s=0.001)
    assert agent.calls == 1 and loop.ledger.rows()[0]["verdict"] == "win"
    assert calls.count("explore") == 2
    loop.run(2, poll_s=0.001)
    assert loop.failures == 2 and [r["verdict"] for r in loop.ledger.rows()[1:]] == ["inconclusive"] * 2


def test_a_paused_run_submits_no_retry_to_a_busy_gpu(kb):
    import threading
    seen = {}

    def busy_then_ok(job_id, mode, cand, inc, out_dir, cases, repeats):
        n = seen.setdefault(mode, 0) + 1
        seen[mode] = n
        if mode == "explore" and n == 1:                   # busy: and the person pauses the run meanwhile
            (loop.dir / "PAUSE").write_text("")

            def resume():
                seen["resumed"] = True
                (loop.dir / "PAUSE").unlink()
            threading.Timer(0.3, resume).start()
            return {"status": "gpu_busy", "reason": "someone's job"}
        if mode == "explore":
            seen["retry_while_paused"] = not seen.get("resumed")
        return fake_submit(job_id, mode, cand, inc, out_dir, cases, repeats)

    loop = make(kb, FakeAgent("// cost: 90\n"), submit=busy_then_ok)
    loop.run(1, poll_s=0.01)
    assert seen["explore"] == 2 and seen["retry_while_paused"] is False
    assert loop.ledger.rows()[0]["verdict"] == "win"            # the attempt survives the pause


def test_stop_during_the_busy_wait_ends_the_retries(kb):
    seen = {"explore": 0}

    def busy(job_id, mode, cand, inc, out_dir, cases, repeats):
        if mode == "explore":
            seen["explore"] += 1
            (loop.dir / "STOP").write_text("")
            return {"status": "gpu_busy", "reason": "someone's job"}
        return fake_submit(job_id, mode, cand, inc, out_dir, cases, repeats)

    loop = make(kb, FakeAgent("// cost: 90\n"), submit=busy)
    loop.busy_wait_s = 0.05
    loop.run(1, poll_s=0.01)
    assert seen["explore"] == 1 and loop.ledger.rows()[0]["verdict"] == "inconclusive"


def pause_for(loop, seconds):
    (loop.dir / "PAUSE").touch()
    threading.Timer(seconds, (loop.dir / "PAUSE").unlink).start()


def test_a_pause_set_while_waiting_for_the_host_holds_the_next_attempt(kb):
    """mv5244-a, 2026-10-28: the worker waited for the host from 20:06, PAUSE came at 23:11, and when the host came
    back at 23:26 an agent call started on the paused run."""
    paused_at_call = []

    class Records(FakeAgent):
        def __call__(self, adir, cfg, ro_dirs):
            paused_at_call.append((loop.dir / "PAUSE").exists())
            return super().__call__(adir, cfg, ro_dirs)

    def host_back_while_paused():
        if not (loop.dir / "pause-done").exists():
            (loop.dir / "pause-done").touch()
            pause_for(loop, 0.1)
        return True

    loop = make(kb, Records("// cost: 90\n"))
    loop.reachable = host_back_while_paused
    loop.run(1, poll_s=0.001)
    assert paused_at_call == [False]


def test_a_paused_run_sends_no_job_even_for_the_attempt_in_flight(kb):
    paused_at_send = []

    def submit(*a):
        paused_at_send.append((kb / "runs" / "r1" / "PAUSE").exists())
        return fake_submit(*a)

    class PausedMeanwhile(FakeAgent):
        def __call__(self, adir, cfg, ro_dirs):
            pause_for(loop, 0.1)                         # the person pauses while the agent works
            return super().__call__(adir, cfg, ro_dirs)

    loop = make(kb, PausedMeanwhile("// cost: 90\n"), submit=submit)
    paused_at_send.clear()                               # the calibration's job
    loop.run(1, poll_s=0.001)
    assert paused_at_send == [False, False] and loop.ledger.rows()[0]["verdict"] == "win"


def test_a_run_stopped_while_paused_sends_nothing_more(kb):
    sent = []

    def submit(*a):
        sent.append(a[1])
        return fake_submit(*a)

    class PausedThenStopped(FakeAgent):
        def __call__(self, adir, cfg, ro_dirs):
            (loop.dir / "PAUSE").touch()
            (loop.dir / "STOP").touch()
            return super().__call__(adir, cfg, ro_dirs)

    loop = make(kb, PausedThenStopped("// cost: 90\n"), submit=submit)
    sent.clear()
    loop.run(1, poll_s=0.001)
    row = loop.ledger.rows()[0]
    assert sent == [] and row["verdict"] == "inconclusive" and row["infra"]


def test_unreachable_host_spends_no_agent_call(kb):
    agent = FakeAgent("// cost: 90\n")
    loop = make(kb, agent)
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] >= 3:
            (loop.dir / "STOP").touch()
        return False

    loop.reachable = flaky
    loop.run(1, poll_s=0.001)
    assert agent.calls == 0 and loop.ledger.rows() == []


def test_init_run_seeds_the_graveyard(kb):
    (kb / "ops" / "demo" / "seed_graveyard.md").write_text("- [d7-x] (redesign) 32 heads per wave — regress: 6 % slower\n")
    run = kb / "runs" / "seeded"
    init_run(kb, run, RunCfg(name="seeded", op="demo", host="local", beams=[Beam("exploit", "exploit")]))
    assert "- [d7-x] (redesign) 32 heads per wave — regress: 6 % slower" in (run / "graveyard.md").read_text()


def test_incumbent_drift_is_treated_as_contention(kb):
    calls = []

    def slow_then_ok(job_id, mode, cand, inc, out_dir, cases, repeats):
        calls.append(mode)
        res = fake_submit(job_id, mode, cand, inc, out_dir, cases, repeats)
        if mode == "explore" and calls.count("explore") == 1:
            for t in res["timings"].values():
                t["runs"] = [dict(r, cand_us=r["cand_us"] * 1.2, inc_us=r["inc_us"] * 1.2) for r in t["runs"]]
        return res

    loop = make(kb, FakeAgent("// cost: 90\n"), submit=slow_then_ok)
    loop.run(1, poll_s=0.001)
    assert calls.count("explore") == 2 and loop.ledger.rows()[0]["verdict"] == "win"


def test_hidden_names_are_scrubbed_but_visible_ones_kept_and_board_shows_the_new_incumbent(kb):
    def confirm_with_hidden_checks(job_id, mode, cand, inc, out_dir, cases, repeats):
        res = fake_submit(job_id, mode, cand, inc, out_dir, cases, repeats)
        if mode == "confirm":     # hidden check variants rerun the visible trace case with another seed
            res["checks"].append({"case": "P8K_s20", "set": "hidden", "passed": True})
        return res

    loop = make(kb, FakeAgent("// cost: 90\n// hidden: 200\n"), submit=confirm_with_hidden_checks)
    loop.run(1, poll_s=0.001)
    row = loop.ledger.rows()[0]
    assert "P8K_s20" in row["per_case"] and "hidden-1" in row["per_case"] and "H1" not in str(row)


def test_promotion_board_uses_the_new_incumbents_times(kb):
    loop = make(kb, FakeAgent("// cost: 80\n"))
    loop.run(1, poll_s=0.001)
    board_ = loop.ledger.state()["incumbent"]["board"]
    assert board_[0]["us"] == 80.0


def test_bad_config_edit_keeps_the_last_good_one(kb):
    loop = make(kb, FakeAgent("// cost: 99\n", "// cost: 98\n"))
    good = (loop.dir / "run.toml").read_text()
    (loop.dir / "run.toml").write_text("not_a_key = 1\n" + good)
    loop.run(2, poll_s=0.001)
    assert len(loop.ledger.rows()) == 2
    assert "unreadable" in (loop.dir / "loop.log").read_text()


def test_agent_out_of_budget_still_gets_its_kernel_measured(kb):
    class Spent(FakeAgent):
        def __call__(self, adir, cfg, ro_dirs):
            (adir / "kernel.cu").write_text("// cost: 90\n")
            return AgentResult(False, cost_usd=8.0, error="no structured answer (error_max_budget_usd)")

    loop = make(kb, Spent())
    loop.run(1, poll_s=0.001)
    row = loop.ledger.rows()[0]
    assert row["verdict"] == "win" and "without an answer" in row["idea"] and not row.get("infra")


def test_recalibration_after_an_evaluator_change_repins_it(kb):
    """`kforge noise` exists to re-pin a changed evaluator, so its own job must not be judged against the old pin."""
    shas = iter(["old", "new", "new"])

    def submit(*a):
        return dict(fake_submit(*a), evaluator_sha=next(shas), harness_sha="h")

    loop = make(kb, FakeAgent(), submit=submit)
    assert loop.ledger.state()["evaluator_sha"] == "old"
    loop.calibrate()
    assert loop.ledger.state()["evaluator_sha"] == "new"
    inc = loop.path(loop.ledger.state()["incumbent"]["dir"])
    assert loop.evaluate("explore", inc, inc, "x", 1)["status"] == "ok"     # later jobs match the new pin


def move(loop, host="other"):
    p = loop.dir / "run.toml"
    p.write_text(re.sub(r"(?m)^host = .*$", f'host = "{host}"', p.read_text()))


def test_the_scoreboard_records_the_host_it_was_measured_on(kb):
    loop = make(kb, FakeAgent())
    assert {b["host"] for b in loop.ledger.state()["incumbent"]["board"]} == {"local"}


def test_a_job_on_another_host_than_the_scoreboard_is_refused(kb):
    """Noise and times are per GPU: after a run.toml edit to another host, the old calibration must not judge jobs."""
    loop = make(kb, FakeAgent())
    move(loop)
    inc = loop.path(loop.ledger.state()["incumbent"]["dir"])
    res = loop.evaluate("explore", inc, inc, "x", 1)
    assert res["status"] == "error" and "other" in res["reason"] and "local" in res["reason"]


def test_the_loop_recalibrates_on_a_new_host_before_its_next_attempt(kb):
    loop = make(kb, FakeAgent("// cost: 90\n"))
    move(loop)
    loop.run(1, poll_s=0.001)
    assert (loop.dir / "loop.log").read_text().count("calibrated:") == 2
    assert loop.ledger.rows()[0]["verdict"] == "win"
    assert {b["host"] for b in loop.ledger.state()["incumbent"]["board"]} == {"other"}


def test_a_host_change_during_an_attempt_makes_it_inconclusive_not_a_failure(kb):
    class MovesHost(FakeAgent):
        def __call__(self, adir, cfg, ro_dirs):
            move(loop)
            return super().__call__(adir, cfg, ro_dirs)

    loop = make(kb, MovesHost("// cost: 90\n"))
    loop.run(1, poll_s=0.001)
    row = loop.ledger.rows()[0]
    assert row["verdict"] == "inconclusive" and row["infra"] and "other" in " ".join(row["reasons"])


def test_a_scoreboard_from_before_hosts_were_recorded_is_kept(kb):
    loop = make(kb, FakeAgent("// cost: 90\n"))
    loop.ledger.update_state(lambda s: [b.pop("host") for b in s["incumbent"]["board"]])
    move(loop)
    loop.run(1, poll_s=0.001)
    assert (loop.dir / "loop.log").read_text().count("calibrated:") == 1
    assert loop.ledger.rows()[0]["verdict"] == "win"


def test_attempt_whose_incumbent_was_replaced_is_judged_against_its_own(kb):
    """A promotion while an agent works must not turn the attempt into a 'regress' of the promotion it lacks."""
    seen = []

    def submit(job_id, mode, cand, inc, out_dir, cases, repeats):
        seen.append((mode, inc.name))
        return fake_submit(job_id, mode, cand, inc, out_dir, cases, repeats)

    def agent(adir, cfg, ro_dirs):
        new = loop.dir / "checkpoints" / "01-faster"
        new.mkdir(parents=True)
        (new / "kernel.cu").write_text("// cost: 80\n__global__ void k() {}\n")
        loop.ledger.update_state(lambda s: s["incumbent"].update(id="0999", perf_id="0999",
                                                                 dir="checkpoints/01-faster"))
        (adir / "kernel.cu").write_text("// cost: 90\n__global__ void k() {}\n")
        return AgentResult(True, answer={"idea": "x", "expected_gain_pct": 5, "arithmetic": "x"}, cost_usd=0.5)

    loop = make(kb, agent, submit=submit)
    start_dir = loop.path(loop.ledger.state()["incumbent"]["dir"]).name
    loop.run(1, poll_s=0.01)
    row = loop.ledger.rows()[0]
    assert seen[-1] == ("explore", start_dir)             # timed against the incumbent it was built on
    assert row["explore"] == "win" and row["verdict"] == "near_miss" and "port" in row["reasons"][0]
    assert loop.ledger.state()["incumbent"]["id"] == "0999"


def test_operator_waiver_drops_only_the_complexity_bar(kb):
    """A hand-written kernel with many added lines and a modest gain is a near miss, unless the operator waives the
    per-line bar for it; the waiver is recorded, and the gain must still be confirmed."""
    body = "// cost: 97\n__global__ void k() {}\n" + "".join(f"int pad{i} = {i};\n" for i in range(60))
    for waive, verdict in ((None, "near_miss"), ("sort pays at the ticket's 100K case", "win")):
        loop = make(kb, FakeAgent())
        f = kb / "mine.cu"
        f.write_text(body)
        inbox.add(loop.dir, "try", "mine", f, waive)
        loop.run(1, poll_s=0.01)
        row = loop.ledger.rows()[-1]
        assert row["verdict"] == verdict and row.get("waived") == waive
        assert (verdict == "win") == (loop.ledger.state()["incumbent"]["id"] == row["id"])
        import shutil
        shutil.rmtree(loop.dir)


def test_a_near_miss_made_before_a_promotion_is_ported_to_the_new_incumbent(kb):
    """Its kernel lacks the promotion, so the next near-miss attempt starts from the incumbent with the parent's
    diff to re-apply, instead of editing the stale kernel."""
    loop = make(kb, FakeAgent("// cost: 99\n__global__ void k() {}\n", "// cost: 85\n__global__ void k() {}\n"),
                tidy=False)
    loop.run(2, poll_s=0.01)                        # 0001: near miss (+1 %), 0002: win, promoted
    rows = loop.ledger.rows()
    assert rows[0]["verdict"] == "near_miss" and rows[1]["promoted"]
    inc = loop.ledger.state()["incumbent"]
    task = __import__("kforge.loop", fromlist=["Task"]).Task(Beam("nm", "near_miss"), {"id": "0001", "dir": rows[0]["dir"]},
                                                           inc=dict(inc))
    seen = {}

    def agent(adir, cfg, ro_dirs):
        seen["kernel"] = (adir / "kernel.cu").read_text()
        seen["patch"] = (adir / "parent.diff.patch").exists()
        seen["task"] = (adir / "TASK.md").read_text()
        return AgentResult(False, error="stop")

    loop.agent_fn = agent
    row = loop.run_task(task)
    assert seen["kernel"] == (loop.path(inc["dir"]) / "kernel.cu").read_text()
    assert seen["patch"] and "parent.diff.patch" in seen["task"] and row["rebased_on"] == inc["id"]


# -- review regressions (2026-10-27): rebase ancestry, outage accounting, the drift reference, waiver vs simpler

def test_a_structural_parent_already_in_the_incumbent_is_not_reapplied(kb):
    from kforge.config import load_run, write_run
    seen = {}

    class Agent(FakeAgent):
        def __call__(self, adir, cfg, ro_dirs):
            if self.calls == 2:                     # the structural attempt after its own win and the tidy of it
                seen["task"] = (adir / "TASK.md").read_text()
                seen["patch"] = (adir / "parent.diff.patch").exists()
                seen["kernel"] = (adir / "kernel.cu").read_text()
            return super().__call__(adir, cfg, ro_dirs)

    loop = make(kb, Agent("// cost: 80\nint a;\n__global__ void k() {}\n",
                          "// cost: 80\n// why\nint a;\n__global__ void k() {}\n",
                          "// cost: 79\nint a;\n__global__ void k() {}\n"), tidy=True)
    cfg = load_run(loop.dir)
    cfg.beams = [Beam("w8", "structural", 1, "redesign")]
    write_run(loop.dir, cfg)
    loop.run(3, poll_s=0.001)
    assert not seen["patch"] and "already in" in seen["task"] and "First re-apply" not in seen["task"]
    assert seen["kernel"] == (loop.path(loop.ledger.state()["incumbent"]["dir"]) / "kernel.cu").read_text()


def test_an_agent_outage_on_a_rebased_attempt_is_an_infrastructure_failure(kb):
    loop = make(kb, FakeAgent("// cost: 99\n__global__ void k() {}\n", "// cost: 85\n__global__ void k() {}\n"))
    loop.run(2, poll_s=0.001)
    rows = loop.ledger.rows()
    inc = loop.ledger.state()["incumbent"]
    from kforge.loop import Task
    loop.agent_fn = lambda adir, cfg, ro: AgentResult(False, error="API unreachable")     # no spend
    row = loop.run_task(Task(Beam("nm", "near_miss"), {"id": "0001", "dir": rows[0]["dir"]}, inc=dict(inc)))
    assert row.get("rebased_on") == inc["id"] and row["verdict"] == "inconclusive" and row.get("infra")


def test_a_promotion_during_the_gpu_wait_does_not_read_as_contention(kb):
    calls = []

    def submit(job_id, mode, cand, inc, out_dir, cases, repeats):
        calls.append(mode)
        if mode == "explore" and calls.count("explore") == 1:   # another worker promotes a 20 % faster kernel
            new = loop.dir / "checkpoints" / "01-fast"
            new.mkdir(parents=True)
            (new / "kernel.cu").write_text("// cost: 80\n__global__ void k() {}\n")
            loop.ledger.update_state(lambda s: s["incumbent"].update(
                id="0999", perf_id="0999", dir="checkpoints/01-fast",
                board=[dict(b, us=80.0) for b in s["incumbent"]["board"]]))
        return fake_submit(job_id, mode, cand, inc, out_dir, cases, repeats)

    loop = make(kb, FakeAgent("// cost: 95\n__global__ void k() {}\n"), submit=submit)
    loop.busy_tries = 4
    loop.run(1, poll_s=0.001)
    row = loop.ledger.rows()[0]
    assert calls.count("explore") == 1                           # no "contaminated" retries
    assert row["verdict"] == "near_miss" and "incumbent changed" in row["reasons"][0] and not row.get("infra")


def test_a_waived_kernel_that_removes_code_at_equal_speed_is_still_simpler(kb):
    loop = make(kb, FakeAgent())
    f = kb / "mine.cu"
    f.write_text("// cost: 100\n")
    inbox.add(loop.dir, "try", "mine", f, "operator says so")
    loop.run(1, poll_s=0.001)
    row = loop.ledger.rows()[-1]
    assert row["dlines"] < 0 and row["verdict"] == "simpler" and row.get("promoted")


def test_missing_target_cases_are_caught_in_every_mode(kb):
    loop = make(kb, FakeAgent())
    board = loop.ledger.state()["incumbent"]["board"] + [dict(loop.ledger.state()["incumbent"]["board"][0],
                                                               case="P8K_s21")]
    res = {"status": "ok", "timings": {"P8K_s20": {"target": True, "runs": [{"cand_us": 90.0, "inc_us": 100.0}]}}}
    assert loop.sanity(dict(res), board=board)["status"] == "error"
    assert loop.sanity({"status": "ok", "timings": {}}, pinned=False)["status"] == "error"
    assert loop.sanity(dict(res), pinned=False)["status"] == "ok"   # every target pattern of the op matched


def test_a_near_miss_is_retired_once_a_child_of_it_is_promoted(kb):
    from kforge.beams import MAX_EXPAND
    loop = make(kb, FakeAgent("// cost: 99\n__global__ void k() {}\n", "// cost: 85\n__global__ void k() {}\n"))
    loop.run(1, poll_s=0.001)
    assert loop.ledger.rows()[0]["verdict"] == "near_miss"
    from kforge.loop import Task
    inc = loop.ledger.state()["incumbent"]
    row = loop.run_task(Task(Beam("nm", "near_miss"), {"id": "0001", "dir": loop.ledger.rows()[0]["dir"]},
                             inc=dict(inc)))
    assert row.get("promoted") and loop.ledger.state()["expanded"]["0001"] == MAX_EXPAND


def isa_submit(calls):
    """fake_submit plus compile jobs that report an isa_sha from a `// isa: X` tag in each kernel."""
    def submit(job_id, mode, cand, inc, out_dir, cases, repeats):
        calls.append((mode, cand.name))
        if mode == "compile":
            tag = lambda d: (re.search(r"// isa: (\w+)", (d / "kernel.cu").read_text()) or [None, ""])[1]
            return {"status": "ok", "build": {"cand": {"ok": True, "isa_sha": tag(cand), "resources": {}},
                                              "inc": {"ok": True, "isa_sha": tag(inc), "resources": {}}}}
        return fake_submit(job_id, mode, cand, inc, out_dir, cases, repeats)
    return submit


def test_tidy_with_the_same_isa_is_promoted_without_gpu_timing(kb):
    calls = []
    loop = make(kb, FakeAgent("// cost: 90\n// isa: A\nint  x ;\n", "// cost: 90\n// isa: A\n// why: short\nint x;\n"),
                submit=isa_submit(calls), tidy=True)
    loop.run(2, poll_s=0.01)
    rows = loop.ledger.rows()
    assert [r["kind"] for r in rows] == ["exploit", "tidy"]
    assert rows[1]["promoted"] and rows[1].get("same_isa") and rows[1]["verdict"] == "neutral"
    tidy_modes = [m for m, name in calls if name == rows[1]["id"]]
    assert tidy_modes == ["compile"]                       # no explore or confirm job for the tidy
    st = loop.ledger.state()
    assert st["incumbent"]["id"] == rows[1]["id"] and st["incumbent"]["board"]   # the board is kept


def test_tidy_with_a_different_isa_is_timed(kb):
    calls = []
    loop = make(kb, FakeAgent("// cost: 90\n// isa: A\nint  x ;\n", "// cost: 90\n// isa: B\nint x;\n"),
                submit=isa_submit(calls), tidy=True)
    loop.run(2, poll_s=0.01)
    rows = loop.ledger.rows()
    tidy_modes = [m for m, name in calls if name == rows[1]["id"]]
    assert tidy_modes[0] == "compile" and "explore" in tidy_modes and not rows[1].get("same_isa")


class RecordingAgent(FakeAgent):
    """FakeAgent that also keeps each attempt's TASK.md, stack patches and agent budget."""

    def __init__(self, *kernels):
        super().__init__(*kernels)
        self.seen = []

    def __call__(self, adir, cfg, ro_dirs):
        self.seen.append({"task": (adir / "TASK.md").read_text(), "budget": cfg.budget_usd,
                          "timeout": cfg.agent_timeout_s,
                          "patches": sorted(p.name for p in adir.glob("stack-*.diff.patch"))})
        return super().__call__(adir, cfg, ro_dirs)


def _loop_with(kb, beams, agent):
    run = kb / "runs" / "r1"
    init_run(kb, run, RunCfg(name="r1", op="demo", host="local", beams=beams))
    loop = Loop(kb, run, submit=fake_submit, agent_fn=agent, reachable=lambda: True)
    loop.busy_wait_s = 0
    loop.calibrate()
    return loop


def test_stack_beam_hands_one_attempt_the_near_miss_diffs(kb):
    from kforge.beams import MAX_EXPAND
    agent = RecordingAgent("// cost: 96\n__global__ void k() {}\n")
    loop = _loop_with(kb, [Beam("st", "stack", 1), Beam("ex", "exploit", 0)], agent)
    inc = loop.ledger.state()["incumbent"]
    ids = []
    for obj in (0.015, 0.014):                       # each under the demo bar (2 %), together over 1.3 x of it
        i = loop.ledger.next_id()
        d = loop.dir / "attempts" / i
        d.mkdir(parents=True)
        (d / "diff.patch").write_text(f"--- a/kernel.cu\n+++ b/kernel.cu\n+// change {i}\n")
        loop.ledger.append({"id": i, "beam": "ex", "kind": "exploit", "parent": inc["id"], "dir": f"attempts/{i}",
                            "verdict": "near_miss", "objective": obj, "per_case": {"P8K_s20": 1 + obj},
                            "idea": f"idea {i}"})
        ids.append(i)
    task = loop.next_task()
    assert task.beam.kind == "stack" and set(task.stack) == set(ids)
    row = loop.run_task(task)
    seen = agent.seen[0]
    assert seen["patches"] == [f"stack-{i}.diff.patch" for i in ids]
    assert f"stack-{ids[0]}.diff.patch" in seen["task"] and "+1.50 % alone" in seen["task"]
    st = loop.ledger.state()
    assert set(st["stacked"]) == set(ids) and row["stack"] == ids
    assert row["promoted"] and all(st["expanded"][i] == MAX_EXPAND for i in ids)


def test_structural_plan_moves_on_after_a_correct_step_with_the_beam_budget(kb):
    beam = Beam("redesign", "structural", 1, steps=("split PV by dims", "drop the V^T store"), budget_usd=12.0,
                agent_timeout_s=7200)
    agent = RecordingAgent("// cost: 105\nint a;\n", "// cost: 104\nint b;\n")
    loop = _loop_with(kb, [beam], agent)
    loop.run(2, poll_s=0.01)
    first, second = agent.seen
    assert "1. split PV by dims <- this attempt" in first["task"]
    assert "1. split PV by dims (done)" in second["task"] and "2. drop the V^T store <- this attempt" in second["task"]
    assert first["budget"] == 12.0 and first["timeout"] == 7200
    assert loop.ledger.state()["plans"]["redesign"] == {"step": 2, "head": "0002"}


def test_a_plan_step_that_changed_nothing_does_not_count(kb):
    beam = Beam("redesign", "structural", 1, steps=("a", "b"))
    base = (kb / "ops" / "demo" / "checkpoints" / "00-base" / "kernel.cu").read_text()
    loop = _loop_with(kb, [beam], RecordingAgent(base, "// cost: 104\nint b;\n"))
    loop.run(2, poll_s=0.01)
    rows = loop.ledger.rows()
    assert not rows[0].get("changed")                           # the agent restored the parent
    assert loop.ledger.state()["plans"]["redesign"] == {"step": 1, "head": "0002"}


def test_the_next_step_builds_on_the_last_step_even_when_slower(kb):
    beam = Beam("redesign", "structural", 1, steps=("a", "b", "c"))
    agent = RecordingAgent("// cost: 101\nint a;\n", "// cost: 108\nint b;\n", "// cost: 103\nint c;\n")
    loop = _loop_with(kb, [beam], agent)
    loop.run(3, poll_s=0.01)
    rows = loop.ledger.rows()
    assert [r["parent"] for r in rows][1:] == ["0001", "0002"]   # step 3 starts from step 2, not the faster step 1


def test_wrappers_are_rewritten_when_their_body_changes(kb):
    loop = make(kb, FakeAgent())
    w = loop.wrappers()
    first = (loop.dir / "bin" / "counters").read_text()
    assert first.index('"$@"') < first.index("--run")              # the run's arguments come last
    (loop.dir / "bin" / "counters").chmod(0o555)
    (loop.dir / "bin" / "counters").unlink()
    (loop.dir / "bin" / "counters").write_text("#!/bin/sh\necho old\n")
    (loop.dir / "bin" / "counters").chmod(0o555)
    loop.wrappers()                                                  # a read-only stale body is replaced, no error
    assert (loop.dir / "bin" / "counters").read_text() == first and w["counters"].endswith("counters")
