from csv import DictReader
from pathlib import Path
from statistics import median
import sys

def group(x):
    if x["request"]=="invalid":
        return "decline"
    if x["request"] in ("full","diag","full_live","weighted"):
        return "control"
    if x["design"] in ("dense","wide","numeric"):
        return "other"
    return "selection" if x["request"] in ("near","random") else "combined"

for path in map(Path,sys.argv[1:]):
    rows=list(DictReader(path.open()))
    print(path,len(rows))
    if "ratio" not in rows[0]:
        for col in ["peak","rise"]:
            diffs=[float(x[f"new_{col}"])-float(x[f"base_{col}"]) for x in rows]
            for f in [min,max]:
                v=f(diffs)
                x=rows[diffs.index(v)]
                print(col,f.__name__, x["design"],x["request"],x["threads"],x["base_"+col],x["new_"+col],round(v,4))
            print("median",col,round(median(diffs),4))
        continue
    for g in ("control","selection","combined","other","decline","full","diag","near","random","diag_near","diag_random","overlap","weighted","tiny"):
        selected=[x for x in rows if (x["design"]=="tiny" if g=="tiny" else
                  x["design"]!="tiny" and (group(x)==g or x["request"]==g))]
        if not selected:
            continue
        ratios=[float(x["ratio"]) for x in selected]
        total=lambda col:sum(float(x[col]) for x in selected)
        print(g, len(selected),sum(x<1 for x in ratios),
              *(round(median(float(x["ratio"]) for x in selected if x["threads"]==t),3) for t in ["1","4"]),
              round(total("new_ms")/total("base_ms"),3),
              round(max(float(x["new_ms"])-float(x["base_ms"]) for x in selected),3))
