import json
import sys

from kforge import agent


def test_command_is_sandboxed(tmp_path):
    museum = tmp_path / "museum"
    museum.mkdir()
    cmd = agent.command("opus", "high", 5, [museum, tmp_path / "missing"])
    assert cmd[1:3] == ["-p", agent.PROMPT]
    for flag in ("--restricted", "--no-session-persistence"):
        assert flag in cmd
    assert cmd[cmd.index("--permission-prompts") + 1] == "none"
    assert cmd[cmd.index("--allowedTools") + 1:cmd.index("--allowedTools") + 4] == ["Bash(./compile:*)", "Bash(./check:*)",
                                                                                  "Bash(./bench:*)"]
    deny = cmd[cmd.index("--disallowedTools") + 1:cmd.index("--add-dir")]
    assert deny == [f"Edit(/{museum.resolve()}/**)", f"Write(/{museum.resolve()}/**)"]
    assert deny[0].startswith("Edit(//")
    assert json.loads(cmd[cmd.index("--json-schema") + 1])["required"] == ["idea", "expected_gain_pct", "arithmetic"]
    assert "--add-dir" not in agent.command("opus", "high", 5, [])


def test_parse_transcript(tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text("\n".join(json.dumps(e) for e in [
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "hi"}]}},
        {"type": "result", "subtype": "success", "is_error": False, "num_turns": 9, "total_cost_usd": 1.25,
         "permission_denials": [{"tool_name": "Bash"}],
         "structured_output": {"idea": "hoist LDS bases", "expected_gain_pct": 2, "arithmetic": "x"}},
    ]) + "\n")
    r = agent.parse_transcript(t)
    assert (r.ok, r.cost_usd, r.turns, r.denials, r.answer["idea"]) == (True, 1.25, 9, 1, "hoist LDS bases")


def test_missing_answer_and_timeout(tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text(json.dumps({"type": "result", "subtype": "error_max_budget_usd", "is_error": True}) + "\n")
    assert not agent.parse_transcript(t).ok
    r = agent.run([sys.executable, "-c", "import time; time.sleep(5)"], tmp_path, 0.3, tmp_path / "x.jsonl")
    assert not r.ok and "timed out" in r.error
