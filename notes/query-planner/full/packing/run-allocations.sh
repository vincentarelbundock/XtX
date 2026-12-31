#!/usr/bin/env bash
# From the repository root, supply the two source snapshots including c and python.
set -euo pipefail
baseline=$(realpath "$1")
candidate=$(realpath "$2")
export PATH="$PWD/python/.venv/bin:$PATH"
work=$(mktemp -d /tmp/xtx-verify-pack.XXXXXX)
echo "$work"
cp notes/query-planner/full/storage/instrument.py "$work/"
cp notes/query-planner/full/packing/{build-one.sh,allocation_probe.py,allocation_summary.py,measure.sh} "$work/"
cd "$work"
bash build-one.sh base "$baseline"
bash build-one.sh test "$candidate"
bash measure.sh >allocations.csv
python allocation_summary.py allocations.csv
