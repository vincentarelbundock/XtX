"""Compare isolated direct timings to the best isolated reference block."""
import sys
from pathlib import Path


def cells(filename):
    for line in Path(filename).read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] in ("main", "pr", "current"):
            build, threads = fields[:2]
        elif fields[0] in ("f", "fg", "128", "512", "10"):
            yield (lang, threads, fields[0]), build, list(map(float, fields[1:]))
        elif "XtX" in line:
            lang = "Python" if "__init__.py" in fields[0] else "R"


base = {}
for key, build, ms in cells(sys.argv[1]):
    base.setdefault(key, {})[build] = ms
assert len(base) == 20
rows = []
for key, build, ms in cells(sys.argv[2]):
    assert build == "current"
    main, pr = base[key]["main"], base[key]["pr"]
    full, fused, calls, joint, host, gram, pred, score, kernel, asym = ms
    ref = min(main[1], pr[1])
    rows.append((calls / ref, key, [full, main[0], pr[0], calls, main[1], pr[1], joint, kernel, gram, host, fused,
                                   pred + score, calls - gram - pred - score, asym]))
assert len(rows) == len({row[1] for row in rows}) == 20
print("language threads case full main_full pr_full direct main pr joint kernel gram host fused pred+score residual asymmetry ratio")
for ratio, key, values in sorted(rows, reverse=True):
    print(*key, *(f"{v:.4f}" for v in values), f"{ratio:.3f}")
print("G1 cells within budget", sum(row[0] <= 1.25 for row in rows), "of 20")
