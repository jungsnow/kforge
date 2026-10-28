#!/bin/sh
# Re-measure this checkpoint on a GPU host from hosts.toml: the confirm stage (target + hidden cases, checks, the
# op's confirm runs) against the previous checkpoint, with production alongside. Writes repro-<host>-<date>.md here.
set -e
cd "$(dirname "$0")/../../../.."
exec uv run kforge repro "ops/mv5244/checkpoints/04-row-table-merge-word-early-exit" --host "${1:?usage: ./repro.sh <host>}" --against "ops/mv5244/checkpoints/03-store-the-split-k-partials-each"
