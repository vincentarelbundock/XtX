import csv
from pathlib import Path
for filename in sorted(Path(".").glob("*-*.csv")):
    cases = list(csv.DictReader(filename.open()))
    assert len(cases) in (12,72)
    print(filename, "max delta",max(float(d["maxdiff"]) for d in cases))
    for groups in (None, "slope","repeated","additive","independent","crossed","overlap"):
        total = [0.] * 6
        losses = []
        for d in cases:
            if groups and d["type"] != groups:
                continue
            t, r, actual = map(float, [d["table"],d["rows"],d["stock_ms"]])
            use = d["stock"] == "1"
            pure = d["type"] == "crossed"
            grouped = float(d["visits"]) < float(d["n"]) if d["visits"] else pure
            modes = [actual,r if use else t,t,r,r if pure else t,r if grouped else t]
            total = [a+b for a,b in zip(total,modes)]
            losses.append((modes[4]-modes[1],d["type"],d["n"],d["p"],d["threads"]))
        print(groups, *[round(v,2) for v in total],max(losses))
