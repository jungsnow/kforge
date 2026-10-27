#!/bin/sh
# Re-measure this checkpoint on a GPU host from hosts.toml: the confirm stage (target + hidden cases, checks, five
# runs) against the previous checkpoint, with production alongside. Writes repro-<host>-<date>.md next to this file.
set -e
cd "$(dirname "$0")/../../../.."
exec uv run kforge repro "ops/mv5243/checkpoints/03-three-small-changes-on-0036-each" --host "${1:?usage: ./repro.sh <host>}" --against "ops/mv5243/checkpoints/02-keep-0017-sorted-gathers-one-ds"
