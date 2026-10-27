# Handoff briefs for long-running optimizer sessions

Each brief is a standing prompt that a Claude Code session re-reads every iteration. The kforge maintainer session
(minhdung-4f [d0554f]) edits the briefs as tools change and logs each edit in the brief's Changelog.

| Ticket | Brief | State file (the session writes it) |
|---|---|---|
| MV-5243 prefill | `MV-5243-prefill.md` | `state/MV-5243.md` |
| MV-5244 decode | `MV-5244-decode.md` | `state/MV-5244.md` |

Start a session from `/Users/minhdung` and type:

    /loop Read /Users/minhdung/work/kforge/handoff/MV-5243-prefill.md and carry out the next iteration of it.

(or the MV-5244 brief). `/loop` without an interval lets the session pace itself; each wakeup re-sends the line, so
the session always works from the current brief.
