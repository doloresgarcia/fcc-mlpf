#!/bin/bash
# Split the source lists of the samples into per-job lists and write queue.txt for run.sub.
#   make_queue.sh -n 20 [-o OUTROOT] zuds91=lists/zuds91.txt zuds240=lists/zuds240.txt ...
# With -o OUTROOT, files whose shard (.ptz and .json, both non-empty) already exists in OUTROOT/<sample>/cache are left
# out, so a rerun submits only what is missing or broken.
set -euo pipefail
N=20; HERE=$(cd "$(dirname "$0")" && pwd)
while getopts "n:o:" o; do case $o in n) N=$OPTARG ;; o) OUTROOT=$OPTARG ;; *) exit 1 ;; esac; done
shift $((OPTIND - 1))
mkdir -p "$HERE/lists" "$HERE/logs"; : > "$HERE/queue.txt"
for arg in "$@"; do
  S=${arg%%=*}; L=${arg#*=}
  todo=$(mktemp)
  while read -r f _; do
    [ -z "$f" ] && continue
    key=$(basename "$(dirname "$f")")_$(basename "$f" .edm4hep.root)      # data.py _shard_paths
    if [ -n "${OUTROOT:-}" ] && [ -s "$OUTROOT/$S/cache/$key.ptz" ] && [ -s "$OUTROOT/$S/cache/$key.json" ]; then continue; fi
    echo "$f"
  done < "$L" > "$todo"
  rm -f "$HERE/lists/${S}_"[0-9][0-9][0-9]
  split -l "$N" -d -a 3 "$todo" "$HERE/lists/${S}_"; rm -f "$todo"
  for l in "$HERE/lists/${S}_"[0-9][0-9][0-9]; do [ -e "$l" ] && echo "$l $S ${l##*_}" >> "$HERE/queue.txt"; done
done
echo "$(wc -l < "$HERE/queue.txt") jobs in $HERE/queue.txt"
