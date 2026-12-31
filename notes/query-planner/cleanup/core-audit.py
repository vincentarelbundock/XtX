"""Conservative source inventory. A lexical reference alone does not establish reachability."""
from collections import Counter
from pathlib import Path
import re
import statistics
import csv
import sys

units = [p for root in ("c/src", "c/include", "r/src", "python/src/XtX") for p in Path(root).rglob("*")
         if p.suffix in (".c", ".h") and "core" not in p.parts
         and not any(q in p.name for q in ("sql", "dialect"))]
refs = Counter(name for p in units for name in re.findall(r"\bxtx_\w+\b", p.read_text()))
defs = [name for p in units if p.parent == Path("c/src")
        for name in re.findall(r"^\w[^\n{};(]*?\b(xtx_\w+)\(", p.read_text(), re.M)]
print("C definitions scanned", len(defs))
print("At most two appearances including declarations", sorted(name for name in defs if refs[name] <= 2))
for path in sys.argv[1:]:
    code = Path(path).read_text()
    clean = re.sub(r"/\*.*?\*/|//[^\n]*", "", code, flags=re.S)
    print(Path(path).name, len(code.splitlines()), "lines", Counter(re.findall(r"\b(?:if|for|switch|while)\b", clean)))
rows = list(csv.DictReader(sys.stdin))
for n in sorted({int(row['nodes']) for row in rows}):
    group = [row for row in rows if int(row["nodes"]) == n]
    ratio = [float(row["candidate_us"])/float(row["baseline_us"]) for row in group]
    print(n, "nodes, median and range", *(round(x, 4) for x in (statistics.median(ratio), min(ratio), max(ratio))))
