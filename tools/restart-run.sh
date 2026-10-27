#!/bin/bash
# usage: tools/restart-run.sh <run worktree> <run name> [kforge commit]
# Stop a kforge loop after its attempts in flight, optionally move the run worktree to another kforge commit, restart.
# The loop re-reads run.toml and hosts.toml on every use; restart only for kforge code changes or after a STOP.
set -e
wt=$1 run=$2 commit=${3:-}
cd "$wt"
if pgrep -f "kforge run $run" >/dev/null; then
  uv run kforge stop "$run"
  echo "waiting for the attempts in flight to finish..."
  until ! pgrep -f "kforge run $run" >/dev/null; do sleep 20; done
fi
if [ -n "$commit" ]; then git checkout -q --detach "$commit" && git log --oneline -1; fi
rm -f "runs/$run/STOP" "runs/$run/PAUSE"
(caffeinate -is nohup uv run kforge run "$run" >> "runs/$run/console.log" 2>&1 &)
sleep 10
tail -3 "runs/$run/loop.log" | cut -c1-160
echo "restarted $run in $wt"
