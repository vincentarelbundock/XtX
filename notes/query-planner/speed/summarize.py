"""Summarize paired runs and flag differences in the original comparison."""
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).parent
rows = list(csv.DictReader((root / "results.csv").open()))
assert len(rows) == 300 and all(r["rounds"] == "2" for r in rows)
assert all(r["base_steps"] == r["new_steps"] for r in rows)
for host in ("r", "py"):
    data = [r for r in rows if r["host"] == host]
    for label, group in [
        ("all", data),
        ("large", [r for r in data if int(r["n"]) > 503]),
        ("long", [r for r in data if r["case"] in ("complex","many_rhs","many_partial")]),
        ("controls", [r for r in data if r["case"].startswith("outside")]),
    ]:
        fields = "base_record_us new_record_us base_plan_us new_plan_us ratio delta_ms".split()
        print(host, label, len(group), *(round(median(float(r[k]) for r in group),3) for k in fields))

if len(sys.argv) > 1:
    # These filters select measurements for retesting only. No execution decisions use them.
    def key(r):
        return tuple(r[k] for k in ("host", "threads", "n", "case"))
    repeat = {key(r): r for r in csv.DictReader(open(sys.argv[1]))}
    for r in rows:
        if float(r["min_ratio"]) > 1.1 and float(r["delta_ms"]) > .25:
            s = repeat[key(r)]
            print(*key(r), r["ratio"], s["ratio"], s["min_ratio"], s["delta_ms"])
