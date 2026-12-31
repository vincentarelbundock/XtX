"""Check outputs and collapse two visits of three calls per build and shape."""
import csv
import statistics
import sys
from collections import defaultdict

groups = defaultdict(lambda: defaultdict(list))
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        key = tuple(row[k] for k in ("op", "n", "p", "k", "threads"))
        groups[key][row["build"]].append(row)
builds = ["current", "short", "shared", "whole"]
assert len(groups) == 34
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["op", "n", "p", "k", "threads", "build", "median_ms",
                 "pass1_ms", "pass2_ms", "gap_ms", "worst_gap_ms", "polls", "peak_bytes"])
for key, versions in groups.items():
    hashes = {row["hash"] for rows in versions.values() for row in rows}
    assert len(hashes) == 1, (key, hashes)
    for name in builds:
        rows = versions[name]
        assert len(rows) == 6 and len({(r["polls"], r["peak_bytes"]) for r in rows}) == 1
        times = [float(r["ms"]) for r in rows]
        gaps = [float(r["gap_ms"]) for r in rows]
        writer.writerow([*key, name,
                         *(round(statistics.median(x), 4) for x in (times, times[:3], times[3:], gaps)),
                         max(gaps), rows[0]["polls"], rows[0]["peak_bytes"]])
