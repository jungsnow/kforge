# kforge core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A working kforge v1: a code-owned agent loop that edits one kernel file per attempt, evaluates it on a GPU host
with the op's own harness, decides keep/discard in code, and leaves checkpoints, logs, repro scripts, a museum and a
knowledge base. MV-5243 is wired in as the first op.

**Architecture:** Mac side (loop, scheduler, prompt, sandboxed `claude -p`, decision, ledger) talks to a node side
(`python -m kforge.node`) over a transport (local / kubectl / ssh) with detached jobs and sha256-checked transfers. The
node side is the frozen evaluator: idle gate, lock, sha-keyed build, ISA resources, the op's `node_eval.py`.

**Tech Stack:** Python ≥ 3.11 stdlib only on the Mac (tomllib, json, subprocess, threading); pytest for tests (uv);
node side: the pod's Python with torch + aiter + Phuc's MV-5181 op-test; ROCm llvm tools for ISA.

**Spec:** `docs/design.md`

## Global Constraints

- No third-party runtime dependencies in `kforge/` (dev: pytest only).
- `kforge/node/**` must not import anything from the Mac-only modules and must run on Python ≥ 3.10 (pod).
- Every write of state (`state.json`, `result.json`) is atomic (write temp + `os.replace`).
- Agent flags (verified 2026-10-26, Claude Code 2.1.310): `--restricted --tools Read,Edit,Write,Glob,Grep,Bash
  --allowedTools "Bash(./compile:*)" "Bash(./check:*)" --disallowedTools "Edit(/<abs>/**)" "Write(/<abs>/**)"` per
  read-only dir, `--add-dir <ro dirs> --permission-mode acceptEdits --permission-prompts none
  --no-session-persistence --max-budget-usd X --output-format stream-json --verbose --json-schema <schema>`.
  The final answer is `structured_output` in the `result` event; cost is `total_cost_usd`.
- Verdict names: build_fail, check_fail, invalid, inconclusive, suspicious, regress, neutral, near_miss, win, simpler.
- Decision defaults: min_gain 0.01, max_regress 0.01, line_cost 0.0005, near_miss_floor -0.05, repeats 3,
  confirm_repeats 5.
- GPU idle gate: VRAM used ≤ 2 % and busy ≤ 5 % on the job's GPU at job start.

## Review Focus

- A result produced by an older evaluator (pod not re-synced after a change) must be rejected as `invalid`, never
  decided on — test in Task 6.
- A timing where runs disagree on the direction (one run faster, one slower) must not be a `win` even if the median
  is above min_gain — test in Task 2.
- An attempt whose agent call fails or times out must be logged as `inconclusive` (agent) and must not reach the
  graveyard — test in Task 9.
- A promotion racing with an in-flight attempt: the attempt is decided against the incumbent at evaluation time, not
  its parent — test in Task 9.
- A human idea added while the loop runs is consumed exactly once — test in Task 9.

---

### Task 1: Scaffold + config

**Files:** Create `pyproject.toml`, `.gitignore`, `kforge/__init__.py`, `kforge/config.py`, `hosts.toml.example`,
`tests/conftest.py`, `tests/test_config.py`.

**Interfaces — Produces:**
- `Gates(min_gain, max_regress, line_cost, near_miss_floor, repeats, confirm_repeats, max_head_cos_diff)` frozen dataclass.
- `Op(name, title, arch, lang, root: Path, editable: tuple, tags: tuple, start: Path, target_cases: tuple,
  gates: Gates, node: dict, confirm: dict)`; `load_op(repo: Path, name: str) -> Op` reads `ops/<name>/op.toml`.
- `Beam(name, kind, weight=1, brief="", tags=())`; kinds: exploit, near_miss, structural, human, tidy.
- `RunCfg(name, op, host, beams, model, effort, budget_usd, agent_timeout_s, parallel, max_attempts, stall_after, tidy)`;
  `load_run(run_dir) -> RunCfg`; `write_run(run_dir, cfg)`.
- `Host(name, transport, target, context, namespace, workdir, env, python, gpu, ops: dict)`;
  `load_hosts(repo) -> dict[str, Host]` reads `hosts.toml` (gitignored; example committed).

- [ ] Test: `load_op` on a tmp op.toml fills defaults (gates.min_gain == 0.01) and resolves `start` under the op dir;
  unknown beam kind raises `ValueError`; `load_hosts` on the example parses a kubectl host.
- [ ] Implement with tomllib; run `uv run pytest tests/test_config.py -q` → pass; commit.

### Task 2: Decision logic (`kforge/decide.py`)

**Interfaces — Consumes:** `Gates`. **Produces:** `Verdict(verdict, objective, per_case: dict, reasons: list, promote: bool)`;
`decide(result: dict, gates: Gates, noise: dict[str, float] | None, dlines: int) -> Verdict` (`Verdict.promote` is a property);
`speedups(timings) -> dict[case, list[float]]`; `geomean(xs)`; `median(xs)`.

Result contract (node → Mac): `status`, `build.cand.ok`, `identity.ok`, `checks: [{case, set, passed, head_cos_diff_max}]`,
`timings: {case: {target: bool, floor_us: float|None, runs: [{cand_us, inc_us, prod_us?}]}}`.

- [ ] Tests (table-driven): build fail → build_fail; any failed check → check_fail; identity false → invalid;
  status gpu_busy/contaminated/error → inconclusive; cand median below floor → suspicious; target gain 3 % in all runs,
  no regress, dlines 0 → win; same with dlines +80 → near_miss (bar 0.01 + 0.04); gain 0 and dlines −30 → simpler;
  one non-target case −4 % → regress; runs disagree on sign with median +2 % → near_miss not win;
  gain +0.4 % → neutral; head_cos_diff above gate → check_fail.
- [ ] Implement; run tests; commit.

### Task 3: Ledger (`kforge/ledger.py`)

**Produces:** `Ledger(run_dir)` with `next_id() -> str` ("0001"…), `append(row: dict)`, `rows() -> list[dict]`,
`bury(row: dict)`, `state() -> dict`, `save_state(d)`, `update_state(fn)` (lock-protected read-modify-write).
`results.tsv` columns: id, beam, parent, verdict, objective, dlines, cost_usd, idea.

- [ ] Tests: ids increase across instances; append writes one jsonl line and one tsv line; bury appends
  "- [id] idea — verdict: reasons"; save_state is atomic (temp file removed); concurrent `update_state` from 8 threads
  increments a counter to 8.
- [ ] Implement; tests pass; commit.

### Task 4: Beams + inbox (`kforge/beams.py`, `kforge/inbox.py`)

**Produces:** `pick_beam(beams, swrr: dict, available: set) -> Beam` (smooth weighted round-robin, mutates swrr);
`pick_parent(beam, rows, incumbent: dict, expanded: dict) -> dict` (`{"id", "dir"}`);
`inbox.add(run_dir, kind, text, file=None) -> Path`; `inbox.items(run_dir) -> list[Item(id, kind, text, file, ts)]`.

- [ ] Tests: weights 2:1:1 over 8 picks → 4/2/2 with no beam twice in a row when avoidable; near_miss beam skipped when
  no near-miss rows; structural parent = best correct row of its own beam else incumbent; near_miss parent = best
  near-miss with expanded < 2; inbox ids are unique and sorted by time.
- [ ] Implement; commit.

### Task 5: Node side (`kforge/node/`)

**Files:** `node/__init__.py`, `node/__main__.py`, `node/job.py`, `node/gpu.py`, `node/isa.py`, `node/hipext.py`.

**Produces:**
- `gpu.state(index) -> dict` (`busy`, `vram`, `source`; sysfs via PCI bus id from torch, else rocm-smi, else unknown);
  `gpu.idle(st, max_vram=0.02, max_busy=0.05) -> bool`; `gpu.lock(index)` context manager (fcntl.flock).
- `isa.parse_notes(readelf_text) -> dict[kernel, {vgpr, agpr, sgpr, vgpr_spill, sgpr_spill, lds, scratch}]`;
  `isa.waves_per_simd(arch, vgpr, agpr, lds, threads) -> int`; `isa.inspect(so_path, arch, llvm_bin) -> dict`.
- `hipext.build(src_dir, binding, arch, flags, cache) -> Built(ok, module, so, log, sha, resources)`; flags allowlist
  `^-O[0-3]$`, `^-mllvm$` followed by `^-amdgpu-[\w-]+(=\S+)?$`, `^-ffast-math$` is NOT allowed.
- `job.run(job_path) -> dict`: envelope = evaluator sha (sha256 over `kforge/node/**/*.py`, `ops/<op>/node_eval.py`,
  `ops/<op>/binding.cpp` if present, sorted by path), gate (skipped for compile), lock, `node_eval.evaluate(Job)`,
  `result.json` atomic. `Job(mode, op, cand, inc, work, cfg, repeats, cases, gpu, log)`.

- [ ] Tests: parse_notes on a fixture (two kernels, AGPRs, spills) → exact dict; waves_per_simd gfx942 (256+128 regs,
  64 KB LDS, 256 threads) == 1, (128 regs, 0 LDS) == 4; flags allowlist rejects `-ffast-math` and `; rm`; job.run with
  the toy op (Task 10) in local mode writes result.json with `evaluator_sha` and status ok.
- [ ] Implement; commit.

### Task 6: Transport + evaluate (`kforge/transport.py`, `kforge/evaluate.py`)

**Produces:** `make_transport(host) -> Transport` with `run(cmd, timeout) -> (rc, out, err)`, `push(files: dict[str, Path],
remote_dir)` (tar stream + `sha256sum` verification), `fetch(remote_path) -> bytes` (sha-verified);
`evaluate.evaluator_sha(repo, op_name) -> str` (same algorithm as the node); `evaluate.sync(repo, host)`;
`evaluate.submit(repo, op, host, job_id, mode, cand_dir, inc_dir, out_dir, repeats, cases) -> dict` (detached
`nohup` + poll for `result.json` every 10 s, wall timeout → status error); a result whose `evaluator_sha` differs from
the local one becomes `{"status": "invalid", "reason": "evaluator drift: run kforge sync"}`.

- [ ] Tests: kubectl command lines include `--context` only when set and `-n` only when set; local transport push/fetch
  round trip with sha check; tampered fetch (sha mismatch) raises; drifted evaluator sha → invalid; local submit of the
  toy op end-to-end returns status ok.
- [ ] Implement; commit.

### Task 7: Knowledge, museum index, prompt (`kforge/museum.py`, `kforge/knowledge.py`, `kforge/prompt.py`)

**Produces:** `museum.cards(repo) -> list[Card(slug, title, tags: set, path, summary)]`; `museum.write_index(repo)`
(INDEX.md + index.json); `knowledge.reading_list(repo, tags: set, limit=12) -> list[(path, summary)]` over museum cards,
`knowledge/lessons/*.md`, PRIORS sections; `prompt.build_task(op, run, beam, parent, ctx) -> str`.

- [ ] Tests: card front matter parsed; index lists every card; reading_list ranks by tag overlap and is bounded;
  TASK.md contains the scoreboard, the beam brief, the human idea when given, the graveyard lines, and never the
  op's confirm/hidden settings; size stays under 60 KB with 500 ledger rows.
- [ ] Implement; commit.

### Task 8: Agent runner (`kforge/agent.py`)

**Produces:** `ANSWER_SCHEMA` (idea, expected_gain_pct, arithmetic, tags, risk); `command(run, attempt_dir, ro_dirs,
prompt) -> list[str]`; `run(cmd, cwd, timeout_s, transcript) -> AgentResult(ok, answer, cost_usd, turns, error, denials)`;
`KFORGE_FAKE_AGENT=<script>` runs `python3 <script> <attempt_dir>` instead and reads `answer.json` (tests only).

- [ ] Tests: command contains `--restricted`, `--permission-prompts none`, one disallow pair per ro dir with a `//`
  absolute prefix, `--json-schema`; parse of a recorded stream-json fixture yields answer + cost; timeout → ok False.
- [ ] Implement; commit.

### Task 9: Loop + CLI (`kforge/loop.py`, `kforge/cli.py`)

**Produces:** `Loop(repo, run_dir, submit=evaluate.submit, agent=agent.run)`; `Loop.step() -> dict`;
`Loop.run(max_attempts)`; `Loop.try_file(path, note)`; `Loop.calibrate_noise()`; CLI subcommands init-run, run,
status, idea, note, try, pause, resume, report, sync, noise, compile, check, publish, repro, harvest, museum, knowledge,
advise, distill, selftest.

- [ ] Tests with a fake submit (verdict from a `// cost: N` comment) and the fake agent: a win is confirmed and promoted
  (state incumbent changes, run checkpoint dir exists); a check_fail is buried; an agent failure is inconclusive and
  not buried; an idea is consumed exactly once; PAUSE stops before the next attempt; an attempt evaluated after a
  promotion compares against the new incumbent.
- [ ] Implement; commit.

### Task 10: Ops — toy op and MV-5243

**Files:** `ops/toy_softmax/{op.toml,CONTRACT.md,node_eval.py,checkpoints/00-naive/kernel.py}`;
`ops/mv5243/{op.toml,CONTRACT.md,binding.cpp,node_eval.py,beams.toml,vendors.toml,checkpoints/00-e04f7d91/{kernel.cu,README.md}}`.

**Produces:** `node_eval.evaluate(job) -> dict` per the result contract. MV-5243: builds via `hipext`, registers
`kf_cand` / `kf_inc` into Phuc's `ops.test_sparse_mla` registry in a subprocess per run, runs `--mode time --phase prefill
--window trace` (explore) or + hidden settings (confirm), parses `time_*.jsonl`, runs the edge suite against
`run_torch`, checks kernel identity from `kernel_names`.

- [ ] Tests (CPU): toy evaluate end-to-end; MV-5243 pure helpers: `parse_rows(jsonl)` → per-case runs; `identity(names,
  cu_source)`; `globals_in(cu_source)` finds templated `__global__` names; edge-suite case list is deterministic.
- [ ] Implement; commit.

### Task 11: Harvest, report, publish/repro

**Produces:** `harvest.leaderboard(rows) -> list`, `harvest.run(repo, op, host)`; `report.render(run_dir) -> str`;
`publish(run_dir, ckpt, dest)` writes README.md, `repro.sh`, `run_optest.py`.

- [ ] Tests: leaderboard picks best per case and overall geomean; report includes scoreboard and verdict counts;
  publish writes the three files and README quotes the numbers.
- [ ] Implement; commit.

### Task 12: Knowledge + museum content, prompts, README

**Files:** `knowledge/PRIORS.md`, `knowledge/sources.toml`, `knowledge/lessons/README.md`, `prompts/{attempt,tidy,
advise,distill,scout}.md`, `museum/moreh-*/CARD.md`, `README.md`.

- [ ] `kforge museum index` runs clean on all cards; README quickstart commands run against the toy op locally.
- [ ] Commit.
