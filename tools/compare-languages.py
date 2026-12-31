"""The same random data, formulas and operations in R and Python: the two packages must give the same numbers.

    python tools/compare-languages.py            # seeds 0 to 49
    python tools/compare-languages.py 100:400
    python tools/compare-languages.py 0:5 duckdb sqlite   # fails when it cannot use these databases

It needs both packages, installed or found through PYTHONPATH and R_LIBS, and Rscript on the path. The R package duckdb
is needed for the tables in DuckDB, and RSQLite for those in SQLite (without one, its cases are left out, with a note).

For each seed, Python draws a data set, a formula that means the same matrix in both languages, and operands. It writes
them as R code, with every number in hexadecimal, runs each operation of the tables below in both languages, and
compares the numbers. A result is held to the error bound of a sum, 64 (n + p) eps times the same product of absolute
values, as in python/tests/test_differential.py. Every operation must give numbers in both languages, except on data that
changed or that have a new level, where both must raise the error that says so. The numbers of the two languages come from the
same C core: that they are right is for the tests of each package.
A failure prints the seed, the operation in both languages, and the file of R code, which runs on its own.

Left out, because the languages define them differently or only one has them: names of columns, the coding of an
interaction without its main effects, an interaction f:g after g (R writes g:f, which orders the columns differently),
formulas without an intercept, splines other than bs(), signs of R and Q in qr(), missing values that stay in the
matrix (NA against nan), text in the order of the session's locale (R runs here with that of Python, the C locale),
design_matrix() of a fitted model, from_blocks(), options, and explain().
"""

import os
import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

# Both processes inherit these numbers of threads. The libraries read them when they load, hence before the imports.
# (DuckDB has its own: each connection below takes one thread, and one for reading files, where the default is 64.)
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")

import numpy as np
import pandas as pd
from formulaic import Formula, ModelSpec

import XtX

# Terms: R, Python. An interaction comes with its main effects. f * g comes first in a formula (see above).
TERMS = [("f * g", "f * g"), ("x", "x"), ("z", "z"), ("k", "k"), ("f", "f"), ("g", "g"), ("log(z)", "np.log(z)"),
         ("I(x^2)", "I(x ** 2)"), ("abs(x)", "abs(x)"), ("sqrt(z)", "np.sqrt(z)"), ("x * z", "x * z"), ("k * x", "k * x"), ("f * x", "f * x"),
         ("g * log(z)", "g * np.log(z)"), ("g * k", "g * k")]
MEMORY_TERMS = [("poly(z, 2)", "poly(z, 2)"), ("C(f, contr.sum)", "C(f, contr.sum)"), ("bs(z, df = 4)", "bs(z, df=4)"),
                ("C(g, contr.treatment, base = 2)", "C(g, contr.treatment(base='v'))"),
                ("C(g, contr.helmert)", "C(g, contr.helmert)")]

# Operations: R, Python, and the bound in NumPy, where A is |X|, and ay, aw, ab, aB, aV are the absolute values of the
# operands. A bound of 0 is for equal numbers. Arrays by group have the groups first in Python and last in R. A pattern
# in fourth place is for the formulas with which the operation must be an error: the data changed, or have a new level.
MEMORY = [
    ("design_fuse({crossprod(D)[I, J, drop = FALSE]})",
     "XtX.design_fuse(g=lambda: (D.T @ D)[np.ix_(I, J)])['g']", "A[:, I].T @ A[:, J]"),
    ("design_fuse({diag(D %*% V %*% t(D))})",
     "XtX.design_fuse(q=lambda: np.diag(D @ V @ D.T))['q']", "((A @ aV) * A).sum(1)"),
    ("design_fuse({diag(M %*% t(D))})",
     "XtX.design_fuse(q=lambda: np.diag(M @ D.T))['q']", "(abs(M) * A).sum(1)"),
    ("design_fuse({diag(crossprod(M))})", "plain_diagonal(M)", "(M * M).sum(0)"),
    ("as.matrix(D)", "np.asarray(D)", "0 * A + A.max(0)"),  # (poly() and bs() are accurate to the size of a column)
    ("D %*% b", "D @ b", "A @ ab"),
    ("D %*% B", "D @ B", "A @ aB"),
    ("crossprod(D, y)", "D.T @ y", "A.T @ ay"),
    ("crossprod(w * D, y)", "D.T @ (w * y)", "A.T @ (aw * ay)"),
    ("crossprod(D)", "D.crossprod()", "A.T @ A"),
    ("crossprod(D, weights = w)", "D.crossprod(weights=w)", "A.T @ (aw[:, None] * A)"),
    ("crossprod(s * D)", "(s * D).crossprod()", "A.T @ (s[:, None] ** 2 * A)"),
    ("crossprod(D, by = by)[, , labels, drop = FALSE]", "D.crossprod(by=by)", "np.stack([A[m].T @ A[m] for m in masks])"),
    ("crossprod(D[, I], D[, J], weights = w)", "D[:, I].crossprod(D[:, J], weights=w)", "A[:, I].T @ (aw[:, None] * A[:, J])"),
    ("D[rows, ] %*% b", "D[rows] @ b", "A[rows] @ ab"),
    ("colSums(D)", "D.sum()", "A.sum(0)"),
    ("colMeans(D)", "D.mean()", "A.mean(0)"),
    ("rowSums(D)", "D.sum(axis=1)", "A.sum(1)"),
    ("colSums(w * D)", "D.sum(weights=w)", "A.T @ aw"),
    ('design_statistic(D, "mean", weights = w)', "D.mean(weights=w)", "4 * A.T @ aw / aw.sum()"),
    ('design_statistic(D, "sum", by = by, weights = w)[labels, , drop = FALSE]',
     'XtX.design_statistic(D, "sum", by=by, weights=w).to_numpy()', "np.stack([A[m].T @ aw[m] for m in masks])"),
    ('design_statistic(D, "mean", by = by)[labels, , drop = FALSE]', 'XtX.design_statistic(D, "mean", by=by).to_numpy()',
     "np.stack([A[m].mean(0) for m in masks])"),
    ('design_statistic(D, "sd", by = by)[labels, , drop = FALSE]', 'XtX.design_statistic(D, "sd", by=by).to_numpy()',
     "1e4 * np.stack([A[m].max(0) for m in masks])"),
    ('design_statistic(D, "min", by = by)[labels, , drop = FALSE]', 'XtX.design_statistic(D, "min", by=by).to_numpy()',
     "np.stack([A[m].max(0) for m in masks])"),
    ('design_statistic(D, "varying", by = by)', 'XtX.design_statistic(D, "varying", by=by)', "0"),
    ("XtX:::gram_diagonal(D, weights = w)", "XtX._diagonals.gram_diagonal(D, weights=w)", "(aw[:, None] * A * A).sum(0)"),
    ("XtX:::quadratic_diagonal(D, V)", "XtX._design.quadratic_diagonal(D, V)", "4 * ((A @ aV) * A).sum(1)"),
    ("gram_operator(D, weights = w)$mult(b)", "XtX.gram_operator(D, weights=w).mult(b)", "4 * A.T @ (aw * (A @ ab))"),
    ("design_sweep(D, colMeans(D)) %*% b", "XtX.design_sweep(D, D.mean()) @ b", "4 * (A + A.mean(0)) @ ab"),
    ("design_finite(D)", "XtX.design_finite(D)", "0"),
    ('design_statistic(g, "counts")', "g.counts", "0"),
    ("crossprod(g, D)", "g.T @ D", "np.stack([A[m].sum(0) for m in masks])"),
    ("g %*% seq_len(g$G)", "g @ np.arange(1, g.G + 1)", "0"),
    ("(D1 - D) %*% b", "(D1 - D) @ b", "(A1 + A) @ ab"),
    ("crossprod(s * D1 - 2 * D)", "(s * D1 - 2 * D).crossprod()", "(abs(s)[:, None] * A1 + 2 * A).T @ (abs(s)[:, None] * A1 + 2 * A)"),
    ("XtX:::quadratic_diagonal((D1 - D)[, I], V[I, I, drop = FALSE])", "XtX._design.quadratic_diagonal((D1 - D)[:, I], V[np.ix_(I, I)])",
     "4 * (((A1 + A)[:, I] @ aV[np.ix_(I, I)]) * (A1 + A)[:, I]).sum(1)"),
    ("qr(D)$rank", "XtX.qr(D).rank", "0"),
    ("qr(D)$pivot - 1", "XtX.qr(D).pivot", "0"),
    ("qr.fitted(qr(D), y)", "XtX.qr(D).fitted(y)", "kappa * ay.max()"),
    ("is.na(qr.coef(qr(D), y))", "np.isnan(XtX.qr(D).coef(y))", "0"),
    ("unlist(design_fuse({ e <- y - D %*% b; list(a = sum(e^2), b = crossprod(D, e), c = crossprod(D, w * e)) }))",
     "flat(XtX.design_fuse(a=lambda: ((y - D @ b) ** 2).sum(), b=lambda: D.T @ (y - D @ b), c=lambda: D.T @ (w * (y - D @ b))))",
     "flat(dict(a=((ay + A @ ab) ** 2).sum(), b=A.T @ (ay + A @ ab), c=A.T @ (aw * (ay + A @ ab))))"),
    ("design_matrix(D, newlevel, na.action = na.omit) %*% b", "design(D.model_spec, newlevel) @ b", "A @ ab", r"\bf\b"),
]
REMOTE = [
    ("crossprod(D)", "D.crossprod()", "A.T @ A"),
    ("crossprod(D, weights = \"w\")", "D.crossprod(weights='w')", "A.T @ (aw[:, None] * A)"),
    ("crossprod(D, \"y\")", "D.T @ 'y'", "A.T @ ay"),
    ("colSums(D)", "D.sum()", "A.sum(0)"),
    ("colMeans(D)", "D.mean()", "A.mean(0)"),
    ("XtX:::gram_diagonal(D, weights = \"w\")", "XtX._diagonals.gram_diagonal(D, weights='w')", "(aw[:, None] * A * A).sum(0)"),
    ("design_statistic(D, \"sum\", by = \"key\", weights = \"w\")", "XtX.design_statistic(D, 'sum', by='key', weights='w').to_numpy()",
     "np.stack([A[m].T @ aw[m] for m in masks])"),
    ("rows(D %*% b)", "rows(D @ b)", "A @ ab"),
    ("rows(XtX:::quadratic_diagonal(D, V))", "rows(XtX._design.quadratic_diagonal(D, V))", "4 * A.shape[1] * ((A @ aV) * A).sum(1)"),
    ("crossprod(D[with(D, z > 1.2), ], \"y\")", "D.filter(D.column('z') > 1.2).T @ 'y'", "A.T @ ay"),
    ("crossprod(with(D, z - 1.5) * D)", "(D.column('z - 1.5') * D).crossprod()", "A.T @ ((z[:, None] - 1.5) ** 2 * A)"),
    ("sum((with(D, y) - D %*% b)^2)", "((D.column('y') - D @ b) ** 2).sum()", "((ay + A @ ab) ** 2).sum()"),
    ("qr(D)$rank", "XtX.qr(D).rank", "0"),
    ("qr(D)$pivot - 1", "XtX.qr(D).pivot", "0"),
    ("rows(D %*% nona(qr.coef(qr(D), \"y\")))", "rows(D @ np.nan_to_num(XtX.qr(D).coef('y')))", "kappa * ay.max()"),
    ("unlist(design_fuse({ e <- with(D, y) - D %*% b; list(a = sum(e^2), b = crossprod(D, e), c = colSums(D)) }))",
     "flat(XtX.design_fuse(a=lambda: ((D.column('y') - D @ b) ** 2).sum(), b=lambda: D.T @ (D.column('y') - D @ b), c=lambda: D.sum()))",
     "flat(dict(a=((ay + A @ ab) ** 2).sum(), b=A.T @ (ay + A @ ab), c=A.sum(0)))"),
    # (the table gains a row with a new level: these are the last operations)
    ("{ DBI::dbExecute(con, change); rows(D %*% b) }", "(con.execute(change), rows(D @ b))[1]", "(A @ ab).max()", r"\b[fg]\b"),
    ("crossprod(D)", "D.crossprod()", "0", ""),
]

# One line for each result: seed, number of the operation, then the values by rows (or "error" and the message).
PRELUDE = """\
suppressPackageStartupMessages({ library(XtX); library(splines) })
options(xtx.threads = 2L, na.action = "na.omit")
invisible(Sys.setlocale("LC_COLLATE", "C"))  # (the order of text in Python)
out <- file(OUT, "w")
nona <- function(x) replace(x, is.na(x), 0)
rows <- function(x) { x <- as.data.frame(x, keep = "id"); x[order(x$id), 2] }
values <- function(v) {
    if (length(dim(v)) == 3L) v <- aperm(v, c(2, 1, 3)) else if (length(dim(v)) == 2L) v <- t(as.matrix(v))
    v <- as.numeric(v)
    paste(ifelse(is.na(v), "nan", sprintf("%a", v)), collapse = " ")
}
run <- function(seed, i, code) {
    v <- tryCatch(suppressWarnings(values(code())), error = function(e) paste("error", gsub("[\\n\\t]", " ", conditionMessage(e))))
    cat(seed, "\\t", i, "\\t", v, "\\n", sep = "", file = out)
}
connect <- function(kind, d) {
    con <- if (kind == "duckdb") DBI::dbConnect(duckdb::duckdb(config = list(threads = "1", async_threads = "1"))) else DBI::dbConnect(RSQLite::SQLite(), ":memory:")
    DBI::dbWriteTable(con, "d", d)
    con
}
"""


def to_r(v):
    """R code for a value: numbers in hexadecimal, text with its code points."""
    if isinstance(v, pd.DataFrame):
        return "data.frame(" + ", ".join(f"{c} = {to_r(v[c])}" for c in v) + ")"
    if isinstance(v, pd.Series) and isinstance(v.dtype, pd.CategoricalDtype):
        return f"factor({to_r(v.astype(object))}, levels = {to_r(v.cat.categories.to_numpy())})"
    v = np.asarray(v)
    if v.ndim == 2:
        return f"matrix({to_r(v.T.ravel())}, {v.shape[0]})"
    if v.ndim == 0:
        return to_r(v[None])
    if v.dtype.kind == "f":
        items = ["NaN" if np.isnan(a) else float(a).hex() for a in v]
    elif v.dtype.kind == "b":
        items = ["TRUE" if a else "FALSE" for a in v]
    elif v.dtype.kind in "iu":
        big = np.abs(v.astype(float)).max(initial=0) > 2**31 - 1
        items = [f'"{a}"' if big else f"{a}L" for a in v]
        if big:
            return f"bit64::as.integer64(c({', '.join(items)}))"
    else:
        items = ["NA_character_" if pd.isna(a) else '"' + "".join(f"\\u{{{ord(c):x}}}" for c in a) + '"' for a in v]
    return f"c({', '.join(items)})"


def plain_diagonal(matrix):
    with XtX.design_fuse() as block:
        x = block.input(matrix)
        block.output(diagonal=np.diag(x.T @ x))
    return block["diagonal"]


def flat(values):
    return np.concatenate([np.ravel(v) for v in values.values()])


def rows(column):
    return column.to_frame(keep="id").sort_values("id").iloc[:, 1].to_numpy(dtype=float)


def design(formula, data, **params):
    if not isinstance(formula, ModelSpec):
        formula = Formula(formula)
    return ModelSpec.from_spec(formula, output="XtX", materializer=XtX.FormulaicMaterializer,
                               **({"materializer_params": params} if params else {})).get_model_matrix(data)


def connect(kind, d):
    if kind == "duckdb":
        import duckdb

        con = duckdb.connect(config={"threads": 1, "async_threads": 1})
        con.register("frame", d)
        con.execute("CREATE TABLE d AS SELECT * FROM frame")
        con.unregister("frame")
    else:
        import sqlite3

        con = sqlite3.connect(":memory:")
        d.to_sql("d", con, index=False)
    return con


def draw(seed, kind):
    """The formulas of a seed in R and Python, and the variables that both languages use."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(30, 120))
    levels = [["a", "b", "c", "d"], ["Montréal", "Zoë", "été", "l'île"], ["10%s", "a%%b", 'q"', "a b"]][rng.integers(3)]
    x = np.round(rng.normal(size=n), 3) * 10.0 ** rng.choice([0, 0, 0, 5, -5])
    d = pd.DataFrame({
        "x": x, "z": np.round(rng.uniform(0.5, 3, n), 3), "k": rng.integers(-9, 10, n).astype("int32"),
        "f": pd.Categorical(rng.choice(np.array(levels[:3], dtype=object), n), categories=levels),  # (one unused)
        "g": rng.choice(["u", "v", "w"], n), "w": rng.uniform(0.1, 2, n), "y": rng.normal(size=n),
        "key": rng.integers(0, 4, n).astype("int32"), "id": np.arange(n, dtype="int32")})
    if rng.random() < 0.3:
        d.loc[rng.random(n) < 0.1, "x"] = np.nan
    terms = TERMS if kind != "memory" else TERMS + MEMORY_TERMS
    terms = [terms[i] for i in sorted(rng.choice(len(terms), rng.integers(1, 4), replace=False))]
    if kind != "memory":
        d["f"] = d["f"].astype(object)
        return ["~ " + " + ".join(t) for t in zip(*terms)], {"d": d}
    d1 = d.assign(z=d["z"].to_numpy()[::-1]) if rng.random() < 0.5 else \
        d.assign(f=pd.Categorical([levels[0]] * n, categories=levels), x=d["x"] + 1)
    keys = [np.arange(4, dtype="int32"), np.array(["Alma", "Zoé", "alma", "été"]), np.array([-0.5, 0.0, 2.0, 1e9]),
            np.array([5, 2**53, 2**53 + 1, 2**60])][rng.integers(4)]
    return ["~ " + " + ".join(t) for t in zip(*terms)], {"d": d, "d1": d1, "keys": keys}


def case(seed, kind, operations):
    """The R code of a case, what the operations give in Python, and the bounds."""
    warnings.simplefilter("ignore")
    (formula_r, formula), shared = draw(seed, kind)
    rng, d = np.random.default_rng([seed, 1]), shared["d"]
    env = {"np": np, "XtX": XtX, "plain_diagonal": plain_diagonal, "flat": flat, "rows": rows, "design": design, "d": d}
    code = [f"d <- {to_r(d)}"]
    if kind == "memory":
        D = env["D"] = design(formula, d)
        code.append(f"D <- design_matrix({formula_r}, d)")
        kept = np.flatnonzero(d["x"].notna() | ("x" not in formula))
    else:
        con = env["con"] = connect(kind, d)
        D = env["D"] = design(formula, con, table="d")
        code.append(f'con <- connect("{kind}", d)\nD <- design_matrix({formula_r}, con, table = "d")')
        kept = np.flatnonzero(d["x"].notna() | ("x" not in formula))
    A = env["A"] = np.abs(np.asarray(design(formula, d), dtype=float))
    n, p = A.shape
    assert n == len(kept)
    V = rng.normal(size=(p, 3))
    operands = {"b": rng.normal(size=p), "V": V @ V.T + np.eye(p)}
    by = d["key"].to_numpy()[kept]
    if kind == "memory":
        codes, by = by, shared["keys"][by]
        env["D1"] = design(D.model_spec, shared["d1"])
        env["A1"] = np.abs(np.asarray(env["D1"], dtype=float))
        code.append(f"d1 <- {to_r(shared['d1'])}\nD1 <- design_matrix(D, d1, na.action = na.omit)")
        new = d.assign(f=d["f"].astype(object).where(np.arange(len(d)) != kept[0], "new"))
        env["newlevel"] = new
        code.append(f"newlevel <- {to_r(new)}")
        operands |= {"B": rng.normal(size=(p, 2)), "y": rng.normal(size=n), "w": rng.uniform(0, 2, n),
                     "s": rng.normal(size=n), "by": by}
        for name, size, most in (("I", p, p), ("J", p, p), ("rows", n, n)):
            i = rng.integers(0, size, rng.integers(1, most + 1))
            operands[name] = i
        operands["M"] = rng.normal(size=(n, p))
        labels = shared["keys"][np.unique(codes)]
        code.append(f"labels <- as.character({to_r(labels)})")
        env["masks"] = [by == v for v in labels]
    else:
        operands |= {"y": d["y"].to_numpy()[kept], "w": d["w"].to_numpy()[kept]}
        env["z"] = d["z"].to_numpy()[kept]
        env["masks"] = [by == v for v in np.unique(by)]
        env["change"] = change = ("INSERT INTO d SELECT x, z, k, 'new' AS f, 'new' AS g, w, y, key, 1000 AS id FROM d "
                                  f"WHERE id = {d['id'][kept[0]]}")
        code.append(f'change <- "{change}"')
    for name, v in operands.items():
        env[name] = v
        code.append(f"{name} <- {to_r(np.asarray(v) + 1 if name in ('I', 'J', 'rows') else v)}")
    for name in ("b", "B", "V", "y", "w"):
        if name in env:
            env["a" + name] = np.abs(env[name])
    if kind == "memory":
        env["g"] = XtX.design_groups(D, by)
        code.append("g <- design_groups(D, data.frame(by = by))")
    s = np.linalg.svd(A / np.where(np.any(A, 0), np.linalg.norm(A, axis=0), 1), compute_uv=False)
    env["kappa"] = 1e3 * s[0] / s[s > 1e-7 * s[0]][-1]
    results = []
    for i, (r, python, bound, *refuse) in enumerate(operations):
        code.append(f"run({seed}, {i}, function() {r})")
        try:
            value = np.ravel(np.asarray(eval(python, env), dtype=float))
        except Exception as e:
            value = f"error {type(e).__name__}: {e}"
        refused = bool(refuse and re.search(refuse[0], formula))
        results.append((value, refused, np.ravel(eval(bound, env)) * 64 * (n + p + 1) * np.finfo(float).eps))
    if kind != "memory":
        code.append("DBI::dbDisconnect(con)")
        con.close()
    return "\n".join(code), results, (formula_r, formula)


def differ(r, value, refused, bound):
    """What differs between the result of R (text) and that of Python, or None."""
    errors = {name: v for name, v in (("R", r), ("Python", value)) if isinstance(v, str) and v.startswith("error")}
    if refused:
        good = [name for name, v in errors.items() if re.search("new level|not one of its levels|the design again", v)]
        return None if len(good) == 2 else "not the error of data that changed in " + " and ".join(k for k in ("R", "Python") if k not in good)
    if errors:
        return "an error in " + " and ".join(errors)
    r = np.array([float.fromhex(v) for v in r.split()])
    if r.shape != value.shape:
        return f"{len(r)} numbers in R, {len(value)} in Python"
    if not np.array_equal(np.isnan(r), np.isnan(value)):
        return "missing values in different places"
    err = np.where(np.isnan(r) | (r == value), 0, np.abs(r - value))
    bad = err > np.broadcast_to(bound, err.shape)
    k = int(np.argmax(np.where(bad, err, -1)))
    return f"R {r[k]!r}, Python {value[k]!r}, bound {np.broadcast_to(bound, err.shape)[k]:.3g}" if bad.any() else None


def main(first=0, last=50, need=()):
    folder = Path(tempfile.mkdtemp(prefix="xtx-compare-"))
    has = subprocess.run(["Rscript", "-e", 'cat(requireNamespace("duckdb"), requireNamespace("RSQLite"))'], capture_output=True, text=True)
    kinds = ["memory"] + [k for k, ok in zip(("duckdb", "sqlite"), has.stdout.split()) if ok == "TRUE"]
    if missing := set(need) - set(kinds):
        sys.exit(f"R does not have the package for {', '.join(sorted(missing))}")
    failures = done = 0
    for kind in kinds:
        operations = MEMORY if kind == "memory" else REMOTE
        script, output, cases, code = folder / f"{kind}.R", folder / f"{kind}.txt", {}, []
        for seed in range(first, last):
            text, *cases[seed] = case(seed, kind, operations)
            code.append(text)
        script.write_text(f'OUT <- "{output}"\n' + PRELUDE + "\n".join(code) + "\nclose(out)\n", encoding="utf-8")
        ran = subprocess.run(["Rscript", "--vanilla", str(script)], capture_output=True, text=True)
        if ran.returncode:
            sys.exit(f"{script} failed:\n{ran.stderr[-3000:]}")
        lines = output.read_text(encoding="utf-8").splitlines()
        if len(lines) != len(cases) * len(operations):
            sys.exit(f"{script} gave {len(lines)} results, and not {len(cases) * len(operations)}")
        for line in lines:
            seed, i, r = line.split("\t")
            results, formulas = cases[int(seed)]
            value, refused, bound = results[int(i)]
            what, done = differ(r, value, refused, bound), done + 1
            if what:
                failures += 1
                print(f"seed {seed}, {kind}: {what}\n  R       {operations[int(i)][0]}    {formulas[0]}\n"
                      f"  Python  {operations[int(i)][1]}    {formulas[1]}")
                if "error" in what:
                    print("".join(f"  {e[:300]}\n" for e in (r, value) if isinstance(e, str) and e.startswith("error")), end="")
    print(f"{done} results of seeds {first} to {last - 1} on {', '.join(kinds)}: {failures} differences"
          + (f". R code: {folder}" if failures else ""))
    return failures > 0


if __name__ == "__main__":
    sys.exit(main(*map(int, sys.argv[1].split(":")), need=sys.argv[2:]) if len(sys.argv) > 1 else main())
