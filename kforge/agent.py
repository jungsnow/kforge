"""One sandboxed, bounded `claude -p` call per attempt.

Sandbox (checked against Claude Code 2.1.310 on 2026-10-26):
- `--restricted` confines file tools to the working directory and the `--add-dir`s and ignores user settings and
  hooks; Edit/Write deny rules (`//abs/path/**`) make the added dirs read-only.
- Bash runs only the wrappers (`Bash(./compile:*)`); anything else, compound commands included, needs approval,
  and `--permission-prompts none` turns every approval into a denial. acceptEdits also lets shell commands that
  only write inside the working directory through, which is the attempt's own sandbox.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "idea": {"type": "string", "description": "the change, in one line"},
        "expected_gain_pct": {"type": "number", "description": "expected speedup of the target cases over the "
                              "incumbent, percent: +10 means 10 % faster; negative means slower"},
        "arithmetic": {"type": "string", "description": "the bound that limits the kernel and why the idea helps"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "risk": {"type": "string"},
    },
    "required": ["idea", "expected_gain_pct", "arithmetic"],
}

PROMPT = "Read TASK.md in the current directory and carry out the attempt it describes."


@dataclass
class AgentResult:
    ok: bool
    answer: dict | None = None
    cost_usd: float = 0.0
    turns: int = 0
    denials: int = 0
    seconds: float = 0.0
    error: str = ""


def command(model: str, effort: str, budget_usd: float, ro_dirs: list, prompt: str = PROMPT,
            schema: dict = ANSWER_SCHEMA, wrappers: tuple = ("./compile", "./check", "./bench"),
            tools: str = "Read,Edit,Write,Glob,Grep,Bash", allow: tuple = ()) -> list:
    """`wrappers` are the only shell commands allowed; `allow` pre-approves other tools (e.g. WebFetch)."""
    exe = shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")
    allowed = [f"Bash({w}:*)" for w in wrappers] + list(allow)
    cmd = [exe, "-p", prompt, "--model", model, "--effort", effort, "--restricted", "--tools", tools]
    if allowed:
        cmd += ["--allowedTools", *allowed]
    ro = [Path(d).resolve() for d in ro_dirs if Path(d).exists()]
    if ro:
        cmd += ["--disallowedTools", *[f"{tool}(/{d}/**)" for d in ro for tool in ("Edit", "Write")],
                "--add-dir", *map(str, ro)]
    return cmd + ["--strict-mcp-config", "--permission-mode", "acceptEdits", "--permission-prompts", "none",
                  "--no-session-persistence",
                  "--max-budget-usd", f"{budget_usd:g}", "--output-format", "stream-json", "--verbose",
                  "--json-schema", json.dumps(schema)]


def parse_transcript(path: Path) -> AgentResult:
    result = None
    for line in Path(path).read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "result":
            result = e
    if result is None:
        return AgentResult(False, error="no result event in the transcript")
    answer = result.get("structured_output")
    err = "" if answer else f"no structured answer ({result.get('subtype')}): {str(result.get('result'))[:300]}"
    return AgentResult(ok=bool(answer) and not result.get("is_error"), answer=answer,
                       cost_usd=float(result.get("total_cost_usd") or 0), turns=int(result.get("num_turns") or 0),
                       denials=len(result.get("permission_denials") or []), error=err)


def run(cmd: list, cwd: Path, timeout_s: float, transcript: Path) -> AgentResult:
    t0 = time.time()
    with open(transcript, "w") as out:
        try:
            p = subprocess.run(cmd, cwd=cwd, stdout=out, stderr=subprocess.PIPE, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return AgentResult(False, seconds=time.time() - t0, error=f"agent timed out after {timeout_s:.0f} s")
    res = parse_transcript(transcript)
    res.seconds = time.time() - t0
    if p.returncode != 0 and not res.error:
        res.ok, res.error = False, f"claude exited {p.returncode}: {p.stderr[-500:]}"
    return res
