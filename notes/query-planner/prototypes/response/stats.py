import pandas as pd
from pathlib import Path
for fn in sorted(Path('.').glob('*.csv')):
    d = pd.read_csv(fn)
    q = d.widths.map(lambda x: sum(map(int,str(x).split("+"))))
    d["policy"] = d.aug_ms.where((d.p**2 <= d.rows) & (q <= d.p), d.sep_ms)
    d["ratio"] = d.direct_ms / d.policy
    print(fn, len(d), "wins", sum(d.ratio < 1), "ties", sum(d.ratio == 1),
          "median direct/policy", round(d.ratio.median(),3),
          "by threads", d.groupby("workers").ratio.median().round(3).to_dict())
