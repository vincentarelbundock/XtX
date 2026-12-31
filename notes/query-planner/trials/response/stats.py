"""Summarize elapsed medians without mixing bypassed or declined calls into hits."""
from pathlib import Path
from statistics import median
import csv
import sys
for f in sys.argv[1:]:
    rows = list(csv.DictReader(Path(f).open()))
    print(f, len(rows), "cases")
    for k in ("hit", "partial", "wide", "short", "late", "decline", "control", "small"):
        durations = [[], []]
        for x in rows:
            n = int(x["n"])
            state = x["state"]
            if state != "ready":
                group = state
            elif n == 150:
                group = "small"
            elif x["squares"] == "none":
                group = "control"
            elif x["squares"] == "first":
                group = "partial"
            elif n == 1000:
                group = "short"
            elif x["qa"] == "64":
                group = "wide"
            else:
                group = "other"
            if k == group or (k == "hit" and group in {"other", "partial", "short", "wide"}):
                durations[int(x["threads"]) == 4].append(float(x["ratio"]))
        print(k, *(f"{len(d)} cases, median {median(d):.3f}, range {min(d):.3f}-{max(d):.3f}" for d in durations if d))
