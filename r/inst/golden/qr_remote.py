"""Writes qr_remote_data.csv and qr_remote.csv, the fixture of qr() on remote designs (see README.md).

Run with the Python package installed: python r/inst/golden/qr_remote.py

The coefficients are the exact least squares solutions of the columns kept, from rational arithmetic, so they do not
come from the code under test. The ranks, the pivots and the numbers of statements are written by hand below: the
tests compare the first two with lm() too.
"""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix

HERE = Path(__file__).resolve().parent
N = 60

# (name, formula in R's syntax, scale, filter, columns dropped (from 1), statements of qr(), statements of qr.coef():
# 2 stands for 2 to 4, when the coefficients are refined from the rows)
CASES = [
    ("numeric", "~ x + z", "", "", [], 2, 1),
    ("factors", "~ f * g", "", "", [], 1, 1),
    ("mixed", "~ f * x + z", "", "", [], 2, 1),
    ("no_intercept", "~ 0 + f + z", "", "", [], 2, 1),
    ("far", "~ far + f", "", "", [], 4, 1),
    ("far_by_factor", "~ year * f", "", "", [], 2, 1),
    ("polynomial", "~ year + I(year^2)", "", "", [], 4, 2),
    ("not_centered", "~ z + f:far", "", "", [], 5, 2),
    ("aliased", "~ x + twice + f", "", "", [3], 4, 1),
    ("near_dropped", "~ x + near9 + f", "", "", [3], 4, 1),
    ("near_kept", "~ x + near6 + f", "", "", [], 5, 2),
    ("zero", "~ zero + x", "", "", [2], 4, 1),
    ("missing", "~ m + f", "", "", [], 2, 1),
    ("weighted", "~ year + f", "w", "", [], 2, 1),
    ("filtered", "~ x + f", "", "z > 0", [], 2, 1),
    ("filtered_weighted", "~ x + f + g", "w", "z > 0", [], 2, 1),
]


def data() -> pd.DataFrame:
    i = np.arange(N)
    x = ((i * 7) % 11) / 4 + 1
    d = pd.DataFrame({
        "y": ((i * 13) % 17) / 4 + x,
        "y2": 1000 + ((i * 11) % 7) / 2,
        "x": x,
        "z": ((i * 5) % 9) / 2 - 2,
        "far": 1e5 + ((i * 3) % 13) / 8,
        "year": 1990.0 + (i * 7) % 25,
        "twice": 2 * x,
        "near6": x + 1e-6 * ((i * 5) % 7),
        "near9": x + 1e-9 * ((i * 5) % 7),
        "zero": 0.0,
        "m": np.where(i % 9 == 4, np.nan, ((i * 11) % 19) / 2),
        "w": 0.5 + (i % 4) / 4,
        "f": np.array(["a", "b", "c"])[(i + i // 7) % 3],
        "g": np.array(["u", "v"])[(i // 3) % 2],
    })
    return d


def least_squares(X: np.ndarray, y: np.ndarray) -> list[float]:
    """The exact solution, by Gauss-Jordan elimination of the normal equations in rational numbers."""
    rows = [[Fraction(v) for v in r] for r in np.column_stack([X, y]).tolist()]
    p = X.shape[1]
    A = [[sum(r[i] * r[j] for r in rows) for j in range(p + 1)] for i in range(p)]
    for i in range(p):
        A[i] = [v / A[i][i] for v in A[i]]
        for k in range(p):
            if k != i:
                A[k] = [a - A[k][i] * b for a, b in zip(A[k], A[i])]
    return [float(A[i][p]) for i in range(p)]


def main() -> None:
    d = data()
    d.to_csv(HERE / "qr_remote_data.csv", index=False, float_format="%.17g")
    d = pd.read_csv(HERE / "qr_remote_data.csv")
    out = []
    for name, formula, scale, keep, dropped, q, c in CASES:
        e = d.query(keep) if keep else d
        D = model_matrix(formula.replace("^", "**"), e, materializer=XtX.FormulaicMaterializer)
        X = D.to_numpy()
        e = e.loc[D.index]
        s = e[scale].to_numpy() if scale else np.ones(len(e))
        kept = [j for j in range(X.shape[1]) if j + 1 not in dropped]
        row = {"name": name, "formula": formula, "scale": scale, "filter": keep, "rank": len(kept),
               "pivot": " ".join(str(j + 1) for j in kept + [j - 1 for j in dropped]), "qr": q, "coef": c}
        for y in ("y", "y2"):
            b = np.full(X.shape[1], np.nan)
            b[kept] = least_squares(X[:, kept] * s[:, None], e[y].to_numpy() * s)
            row[y] = " ".join("NA" if np.isnan(v) else "%.17g" % v for v in b)
        out.append(row)
    pd.DataFrame(out).to_csv(HERE / "qr_remote.csv", index=False)


if __name__ == "__main__":
    main()
