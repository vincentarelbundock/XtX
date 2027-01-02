# Prepare ordinary estimator functions

See the [subsequent implementation and experiments](opportunities/README.md) for changes since validation.

The [freeze assessment and validation command](verification/README.md) cover the final candidate, outstanding checks and known performance losses.

Start with the [operation contracts](CONTRACTS.md), [execution path](PLANNER.md), [design storage](SPEC-design_matrix_metadata.md)
and [arithmetic target](ARITHMETIC.md). The [matrix and grouping results](metadata/RESULTS.md)
collect the performance and accuracy checks. The [deletion audit](audit/DELETION.md)
describes which paths were removed and what still needs measurement.
Results from the [workload study](study/README.md), [factor fits](audit/MARGINS.md)
and [earlier accuracy checks](audit/CONTRACT.md) predate the latest changes.
The [removal report](audit/RETIREMENT.md) covers migration from dynamic capture.

Write an ordinary function and call it on
dense matrices. Compile it once without data. Bind the same calculation
to local designs or DuckDB. At binding, choose whether to reduce over
all rows or separately by group. At each call, choose which answers to
return. Use `design_prepare()` to compile and bind in one call, or
`design_compile()` to reuse the same plan across data sets. See the
[public API](audit/API.md).

Keep loops, solves, decisions and arbitrary helpers in the calling language.
Use `design_explain(step)` to inspect the bound outputs without running
the step. Use `design_groups(..., lazy = TRUE)` in R or `lazy=True` in
Python for a remote group table consumed by a lookup or another aggregate.
For a small number of distinct predictor values, `design_cells()` returns
explicit counts and sums from DuckDB. See [how the compiler works](PLANNER.md).

## R

```r
library(XtX)
options(xtx.threads = 1L)

logistic <- function(X, b, y) {
    eta <- as.vector(X %*% b)
    p <- plogis(eta)
    q <- plogis(-eta)
    list(gradient = crossprod(X, (1 - y) * p - y * q),
         hessian = crossprod(X, X * (p * q)))
}

bind <- XtX::design_compile(logistic, fixed = "y")
d <- data.frame(x = mtcars$wt, y = as.double(mtcars$am), cluster_id = mtcars$cyl)
M <- model.matrix(~ x, d)
X <- design_matrix(~ x, d)
b <- c(0.1, -0.2)
y <- d$y
reference <- logistic(M, b, y)
local_step <- bind(X, fixed = list(y = y))
both <- local_step(b = b)
only_score <- local_step(b = b, outputs = "gradient")

group_step <- bind(X, fixed = list(y = y), by = d$cluster_id)
grouped <- group_step(b = b)
scores <- grouped$gradient
from_scores <- crossprod(scores)

finish <- function(gradient) list(G = crossprod(gradient))
clustered <- bind(X, fixed = list(y = y), by = d$cluster_id, then = finish)
local_G <- clustered(b = b)$G

con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "cars", d)
D <- design_matrix(~ x, con, table = "cars")
remote_step <- bind(D, fixed = list(y = "y"))
remote_score <- remote_step(b = b, outputs = "gradient")

clustered_db <- bind(D, fixed = list(y = "y"), by = "cluster_id", then = finish)
remote_G <- clustered_db(b = b)$G
DBI::dbDisconnect(con, shutdown = TRUE)
```

## Python

Save the function in a source file so Python can inspect it.

```python
import numpy as np
from scipy.special import expit
import XtX
from XtX import design_compile

XtX.options(threads=1)

def logistic(X, b, y):
    eta = X @ b
    p = expit(eta)
    q = expit(-eta)
    return dict(gradient=X.T @ ((1 - y) * p - y * q),
                hessian=X.T @ ((p * q)[:, None] * X))

plan = design_compile(logistic, fixed=("y",))
M = np.column_stack([np.ones(20), np.linspace(-1, 1, 20)])
X = XtX.from_array(M)
b = np.array([0.1, -0.2])
y = np.arange(20, dtype=float) % 2
reference = logistic(M, b, y)
local_step = plan.bind(X, fixed={"y": y})
both = local_step(b=b)
only_score = local_step(b=b, outputs="gradient")

cluster_id = np.arange(len(y)) % 4
group_step = plan.bind(X, fixed={"y": y}, by=cluster_id)
grouped = group_step(b=b)
scores = grouped["gradient"]
from_scores = scores.T @ scores

def finish(gradient):
    return dict(G=gradient.T @ gradient)

clustered = plan.bind(X, fixed={"y": y}, by=cluster_id, then=finish)
local_G = clustered(b=b)["G"]

import duckdb
import pandas as pd
from formulaic import model_matrix

d = pd.DataFrame({"x": M[:, 1], "y": y, "cluster_id": cluster_id})
with duckdb.connect() as con:
    con.execute("CREATE TABLE observations AS SELECT * FROM d")
    D = model_matrix("~ x", con.table("observations"), materializer=XtX.FormulaicMaterializer)
    remote_step = plan.bind(D, fixed={"y": "y"})
    remote_score = remote_step(b=b, outputs="gradient")

    clustered_db = plan.bind(D, fixed={"y": "y"}, by="cluster_id", then=finish)
    remote_G = clustered_db(b=b)["G"]
```

## Grouped reductions and clustered scores

Use `by` at binding to change the unit of aggregation without changing
the estimator. In memory, pass one nonmissing key per observation. For
DuckDB, pass the name of a source column. Ordinary grouped calls return
the sorted group labels in `keys`. The first axis of each output follows
that order. For G groups and designs with p and q columns, the shapes are

| Reduction | All rows | Grouped |
|---|---|---|
| Sum | Scalar | G |
| Score | p | G × p |
| Weighted product | p × q | G × p × q |

In the logistic examples each row of `scores` is a cluster's contribution
to the gradient of the negative log likelihood. If S stacks those rows,
the middle matrix of the cluster sandwich is SᵀS. The examples show two
ways to obtain it. Compute `from_scores` when the individual scores are
also useful. To return only the final matrix, pass an ordinary function
as `then` alongside `by` at binding. DuckDB can compute both stages in one
statement and send back just the matrix.

Each argument of `then` names a grouped result. Choose any subset of the
scores and sums. A sum becomes a G × 1 matrix for this stage. Grouped
matrix products cannot be inputs. Return a named list or dictionary
of unweighted cross-products of those arguments. With `then`, the call
returns only these final results and omits `keys`. Use `outputs` to select
final names. XtX computes only the grouped inputs needed for that selection.

The [Gaussian example](#gaussian-location-and-log-scale) uses two scores.
Their cross-product gives the rectangular block of the joint sandwich
matrix between location and log scale. Apply any small-sample correction
and the outer sandwich factors separately.

## Products without a predictor

A function can request any combination of a weighted product, a transpose
product and a sum without projecting a coefficient vector. The executor follows the requested outputs back to their inputs at call time.

```r
products <- function(X, w, y) {
    list(gram = crossprod(X, X * w), score = crossprod(X, y), total = sum(y))
}
bind_products <- XtX::design_compile(products, coefficients = NULL, rows = c("w", "y"))
step <- bind_products(X)
step(w = rep(1, nrow(X)), y = y, outputs = "gram")
```

```python
def products(X, w, y):
    return dict(gram=X.T @ (w[:, None] * X), score=X.T @ y, total=np.sum(y))

products_plan = design_compile(products, coefficients=None, rows=("w", "y"))
step = products_plan.bind(X)
step(w=np.ones(len(y)), y=y, outputs="gram")
```

## Gaussian location and log scale

Both designs describe the same rows in
the same order. The first predicts the mean and the second predicts the
log standard deviation. The functions return the log likelihood including
the normalizing constant, both scores and the three distinct blocks of
the observed Hessian. The mixed weight changes sign with the residual.
The lower left block is the transpose of `H12`.

```r
library(XtX)
options(xtx.threads = 1L)

location_scale <- function(X1, X2, b1, b2, y) {
    mu <- as.vector(X1 %*% b1)
    s <- as.vector(X2 %*% b2)
    e <- y - mu
    prec <- exp(-2 * s)
    u <- e * prec
    q <- e * u
    w <- -2 * u
    v <- -0.9189385332046727 - s - 0.5 * q
    list(value = sum(v),
         score1 = crossprod(X1, u), score2 = crossprod(X2, q - 1),
         H11 = crossprod(X1, X1 * (-prec)),
         H12 = crossprod(X1, X2 * w),
         H22 = crossprod(X2, X2 * (-2 * q)))
}

x <- seq(-1, 1, length.out = 20)
M1 <- cbind(1, x, x * x)
M2 <- cbind(1, x)
response <- sin(3 * x)
b1 <- c(0, 0.5, 0)
b2 <- c(0, 0.1)
dense <- location_scale(M1, M2, b1, b2, response)
designs <- list(X1 = design_matrix(M1), X2 = design_matrix(M2))
bind_pair <- XtX::design_compile(location_scale, designs = c("X1", "X2"),
                                     coefficients = c("b1", "b2"), fixed = "y")
evaluate <- bind_pair(designs, fixed = list(y = response))
all_results <- evaluate(b1 = b1, b2 = b2)
trial <- evaluate(b1 = b1, b2 = b2, outputs = "value")

con <- DBI::dbConnect(duckdb::duckdb())
cluster <- rep(1:4, length.out = length(x))
DBI::dbWriteTable(con, "observations", data.frame(x = x, xx = x * x, y = response, cluster = cluster))
D1 <- design_matrix(~ x + xx, con, table = "observations")
D2 <- design_matrix(~ x, con, table = "observations")
evaluate_db <- bind_pair(list(X1 = D1, X2 = D2), fixed = list(y = "y"))
trial_db <- evaluate_db(b1 = b1, b2 = b2, outputs = "value")

finish_pair <- function(score1, score2) {
    list(G = crossprod(score1), H = crossprod(score1, score2))
}
joint <- bind_pair(designs, fixed = list(y = response), by = cluster, then = finish_pair)
joint_db <- bind_pair(list(X1 = D1, X2 = D2), fixed = list(y = "y"),
                      by = "cluster", then = finish_pair)
blocks <- joint(b1 = b1, b2 = b2)
mixed_db <- joint_db(b1 = b1, b2 = b2, outputs = "H")$H
DBI::dbDisconnect(con, shutdown = TRUE)
```

Save the Python example in a source file.

```python
import numpy as np
import XtX
from XtX import design_compile

XtX.options(threads=1)

def location_scale(X1, X2, b1, b2, y):
    mu = X1 @ b1
    s = X2 @ b2
    e = y - mu
    prec = np.exp(-2 * s)
    u = e * prec
    q = e * u
    w = -2 * u
    v = -0.9189385332046727 - s - 0.5 * q
    return dict(value=np.sum(v),
                score1=X1.T @ u, score2=X2.T @ (q - 1),
                H11=X1.T @ ((-prec)[:, None] * X1),
                H12=X1.T @ (w[:, None] * X2),
                H22=X2.T @ ((-2 * q)[:, None] * X2))

x = np.linspace(-1, 1, 20)
M1 = np.column_stack((np.ones(20), x, x * x))
M2 = np.column_stack((np.ones(20), x))
response = np.sin(3 * x)
b1 = np.array([0., 0.5, 0.])
b2 = np.array([0., 0.1])
dense = location_scale(M1, M2, b1, b2, response)
designs = dict(X1=XtX.from_array(M1), X2=XtX.from_array(M2))
pair = design_compile(location_scale, designs=("X1", "X2"),
                    coefficients=("b1", "b2"), fixed=("y",))
evaluate = pair.bind(designs, fixed={"y": response})
all_results = evaluate(b1=b1, b2=b2)
trial = evaluate(b1=b1, b2=b2, outputs="value")

import duckdb
import pandas as pd
from formulaic import model_matrix

def finish_pair(score1, score2):
    return dict(G=score1.T @ score1, H=score1.T @ score2)

cluster = np.arange(len(x)) % 4 + 1
joint = pair.bind(designs, fixed={"y": response}, by=cluster, then=finish_pair)
blocks = joint(b1=b1, b2=b2)
d = pd.DataFrame({"x": x, "xx": x * x, "y": response, "cluster": cluster})
with duckdb.connect() as con:
    con.execute("CREATE TABLE observations AS SELECT * FROM d")
    table = con.table("observations")
    D1 = model_matrix("~ x + xx", table, materializer=XtX.FormulaicMaterializer)
    D2 = model_matrix("~ x", table, materializer=XtX.FormulaicMaterializer)
    evaluate_db = pair.bind({"X1": D1, "X2": D2}, fixed={"y": "y"})
    trial_db = evaluate_db(b1=b1, b2=b2, outputs="value")
    joint_db = pair.bind({"X1": D1, "X2": D2}, fixed={"y": "y"},
                         by="cluster", then=finish_pair)
    mixed_db = joint_db(b1=b1, b2=b2, outputs="H")["H"]
```

## Contract

- At compilation, declare argument names. The defaults are one design
  `X` and one coefficient vector `b`. Declare several designs by name
  in `designs`. Each coefficient vector must appear in a projection.
  Give fixed column names in `fixed` and varying column names in `rows`.
- Bind designs and fixed columns once per dataset. For multiple designs
  use a named list in R or a mapping in Python. All designs in a binding
  must use the same observations in the same order.
- A local binding can share private, immutable buffers. It captures borrowed
  values it needs to retain. Use `design_own()` once to share a snapshot of
  borrowed data across several bindings. Supply one value per observation
  for each row input. On DuckDB, use the same connection,
  source and included rows. Supply numeric column names or simple column
  references such as `design_column(D, "y")` or `D.column("y")`. Keep
  the connection open and the source unchanged while using the binding.
- Reserve `outputs` for selection and `keys` for the labels
  of grouped results.
- At each call, supply all coefficient vectors and varying inputs by name.
  A coefficient vector has one entry per column of its design. Use plain
  vectors, since a column matrix changes broadcasting in NumPy.
- By default a step returns all final outputs in declaration order.
  Select any nonempty subset by name. For ungrouped results a sum is a scalar. A score has one entry
  per column of its design. A weighted product has one row per column of
  the left design and one column per column of the right design. Only a
  same-design product is necessarily symmetric. R's single-column score is
  returned as a vector and array labels are omitted. Results are owned
  independently of subsequent calls.

## Which functions work

The front ends read a restricted, straight-line subset of ordinary host
syntax. Neither invokes the estimator during preparation. Use simple
assignments to fresh names and finish with a named list or dictionary of
reductions. Several outputs may use the same kind of reduction.
Output labels are ASCII identifiers up to 63 bytes.

| Operation | R | Python |
|---|---|---|
| Project | `as.vector(X %*% b)` or `drop(X %*% b)` | `X @ b` |
| Arithmetic | `+ - * /`, unary minus, parentheses | Same |
| Numeric mask | `eta < 0` used in arithmetic, e.g. `1 - (eta < 0)` | Same, no chained comparisons |
| Unary math | `exp log log1p expm1 sqrt abs` | NumPy equivalents |
| Sigmoid | `plogis(z)` | `expit(z)` from SciPy |
| Pairwise maximum | `pmax(x, y)` | `np.maximum(x, y)` |
| Scalar reduction | `sum(v)` | `np.sum(v)` |
| Score | `crossprod(X, u)` | `X.T @ u` |
| Weighted Gram | `crossprod(X, X * w)` | `X.T @ (w[:, None] * X)` |
| Mixed product | `crossprod(X1, X2 * w)` | `X1.T @ (w[:, None] * X2)` |

Arbitrary helpers, control flow, masked function names, implicit captures,
defaults and variadic parameters are outside the contract. The R front
end inspects the function body and accepts direct calls with trusted
base or stats bindings. Python needs an undecorated `def` with retrievable
source. It checks the parsed syntax against the loaded code. Interactive,
generated or edited definitions may be rejected. Neither host attempts
a fallback that silently runs an unsupported function.

## Execution

The host readers emit numbered operations for the [C compiler](../../c/src/plan.c).
Each projection names a design and a coefficient vector. Each reduction
identifies its row expression and the designs needed to form its result.
The compiled plan contains input slots and instructions. Binding supplies
the data and, when requested, group membership. The caller selects output
records in the desired order. Their dependencies determine which row
expressions are active. The same plan can therefore serve a full iteration,
a likelihood-only trial and a separate grouped score calculation.

Local prepared functions and eligible ordinary products share the
[C reducer](../../c/src/reduce.c). A selection changes which entries a
row presents. A grouping changes which output receives a contribution.
Neither needs a separate cross-product loop. Eligible designs use dense
tiles or compact factor layouts. The general reader supplies the row
entries for other designs. A doubtful result can use a compensated dot
product and then an exact sum of products for that cell. These checks
start with the supplied operands. QR, quadratic forms, specialized
statistics and application callbacks have separate limits.

For a DuckDB binding, `xtx_rows_sql` renders a query
over the common source with the projections and selected reductions.
The two backends consume the same compiled instructions. For grouped
calls the local executor takes integer group codes. The SQL renderer
groups by a quoted source column. With `then`, the local executor runs
again on grouped rows and DuckDB sums products of the requested pairs
of grouped columns in an outer query.

The prepared DuckDB path separates integer and fractional contributions
and keeps a correction for multiplication in both stages. Ordinary SQL
aggregates can still lose the unit in `1e16 + 1 - 1e16`. Even prepared
queries can round small fractional residuals or exceed double range.
See the [earlier backend comparison](audit/NUMERICS.md).

## Earlier experiments

[Consolidation](CONSOLIDATION.md), [comparison with main](COMPARISON.md),
[first results](RESULTS.md) and [dense products](WEIGHTED.md) document
earlier revisions. The [benchmark notes](audit/Benchmarks.md) describe
the current scripts and the differences from older runs.

### Reproduction

Use a Linux checkout with the package build dependencies. The shell
commands below start from the repository root. The two benchmark hosts
run one after the other with the same thread budget. Keep other builds
and tests off the machine during timing.

```sh
ulimit -c 0
mkdir -p .arch/lib
export R_LIBS="$PWD/.arch/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
make sync-check
make install
make py-install
Rscript tools/test-r.R 4
PYTEST_XDIST_AUTO_NUM_WORKERS=2 make py-test
FUZZ_GRAPHS=150000 make fuzz-plan
python/.venv/bin/python notes/architecture/compare.py
bash notes/architecture/memory.sh
python/.venv/bin/python notes/architecture/profile.py
Rscript notes/architecture/preparation.R > .arch/preparation.tsv
Rscript notes/architecture/binding.R > .arch/bindingR.tsv
python/.venv/bin/python notes/architecture/binding.py > .arch/bindingPython.tsv
METHODS="dispatch prepared native" bash notes/architecture/bench.sh --smoke
METHODS="dispatch prepared native" SKIP_SLOW=1 \
    bash notes/architecture/bench.sh > .arch/grid.tsv
METHODS="split prepared" OUTPUTS=full bash notes/architecture/bench.sh f fg f5 fg5 > .arch/shared.tsv
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MALLOC_ARENA_MAX=2 \
    Rscript notes/architecture/series.R > .arch/series.tsv
```

Run the original XtX.fit block with main and the prepared function with
the draft. Set MAIN_LIB and DRAFT_LIB to the two R library directories.
Each pair shares a solver trace on disk. The original block contains
control flow outside the draft grammar. These commands compare the
math and convergence, without testing downstream source compatibility.

```sh
ulimit -c 0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MALLOC_ARENA_MAX=2
compare_fits() {
    R_LIBS="$MAIN_LIB" Rscript notes/architecture/fit.R ../XtX.fit/R/objective.R "$@" --reference &&
    R_LIBS="$DRAFT_LIB" Rscript notes/architecture/fit.R ../XtX.fit/R/objective.R "$@"
}
mkdir -p .arch
XTX_TRACE=.arch/trace.rds compare_fits
for n in 200000 5000000; do
    XTX_TRACE=".arch/matched$n.rds" compare_fits --time "$n" matched
done
```

See [measurements and limits](RESULTS.md) for comparator definitions,
raw data and which parts of the larger proposal remain untested.
