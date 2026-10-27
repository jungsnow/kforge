#!/bin/bash
# usage: fetch_isa.sh <kernel dir> <out.s> [pod]  -- copy the device ISA (.s) of the dir's last kforge build from the pod
set -e
so=$(python3 "$(dirname "$0")/so_of.py" "$1")
kubectl exec "${3:-dung-thai-v029-mi300-9}" -- cat "$(dirname "$so")/kernel-hip-amdgcn-amd-amdhsa-gfx942.s" > "$2"
wc -l "$2"
