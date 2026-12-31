# Prepare ordinary estimator functions

This private experiment targets repeated evaluations on in-memory designs
that share the same observations. Write the estimator's mathematics in
R or Python, run it on dense matrices, then prepare the **same function**
for local XtX designs. Choose the required outputs at each call.

**Breaking change in the draft**. R braced blocks now accept straight-line
algebra. Put helper calls and control flow outside the block. The named
form of `design_fuse()` and SQL scheduling remain separate. The current
capture and execution changes are untested. Measurements below describe
earlier revisions.
Preparation takes a function. It accepts no text specification.
[The common planner](PLANNER.md) covers the removal of the separate
recipe compiler and the measured tradeoff for single-output blocks.
[Earlier consolidation](CONSOLIDATION.md) covers the executor and
grouped sums.
[Comparison with main](COMPARISON.md) covers complete fits, ordinary
products and the effect of reusing validated data and repeated expressions.
[First results](RESULTS.md) include one-time costs, warm
performance and the comparison with downstream optimization.
[Shared dense product results](WEIGHTED.md) cover ordinary and prepared
weighted cross-products and the first complete dense fits in both languages.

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

M <- model.matrix(~ wt + factor(cyl), mtcars)
X <- design_matrix(~ wt + factor(cyl), mtcars)
b <- rep(0, ncol(M))
y <- mtcars$am
reference <- logistic(M, b, y)
step <- XtX:::xtx_prepare_rows(logistic, X, fixed = list(y = y))
both <- step(b = b)
only_score <- step(b = b, outputs = "gradient")
stopifnot(isTRUE(all.equal(both$gradient, as.vector(reference$gradient))),
          isTRUE(all.equal(both$hessian, unname(reference$hessian))))
```

## Python

Save the function in a source file so Python can inspect it.

```python
import numpy as np
from scipy.special import expit
import XtX
from XtX._prepared import prepare

XtX.options(threads=1)

def logistic(X, b, y):
    eta = X @ b
    p = expit(eta)
    q = expit(-eta)
    return dict(gradient=X.T @ ((1 - y) * p - y * q),
                hessian=X.T @ ((p * q)[:, None] * X))

M = np.column_stack([np.ones(20), np.linspace(-1, 1, 20)])
X = XtX.from_array(M)
b = np.zeros(M.shape[1])
y = np.arange(20, dtype=float) % 2
reference = logistic(M, b, y)
step = prepare(logistic, X, fixed={"y": y})
both = step(b=b)
only_score = step(b=b, outputs="gradient")
for name in reference:
    np.testing.assert_allclose(both[name], reference[name], atol=1e-12)
```

[compare.py](compare.py) includes both languages with a likelihood,
case weights and offsets. [fit.R](fit.R) also shows Poisson, a line
search and a comparison with `XtX.fit`'s `xo_products()`.

## Products without a predictor

A function can request any combination of a weighted product, a transpose
product and a sum without projecting a coefficient vector. The executor follows the requested outputs back to their inputs at call time.

```r
products <- function(X, w, y) {
    list(gram = crossprod(X, X * w), score = crossprod(X, y), total = sum(y))
}
step <- XtX:::xtx_prepare_rows(products, X, coefficients = NULL, rows = c("w", "y"))
step(w = rep(1, nrow(X)), y = y, outputs = "gram")
```

```python
def products(X, w, y):
    return dict(gram=X.T @ (w[:, None] * X), score=X.T @ y, total=np.sum(y))

step = prepare(products, X, coefficients=None, rows=("w", "y"))
step(w=np.ones(len(y)), y=y, outputs="gram")
```

## Gaussian location and log scale

**Unverified draft.** These examples illustrate the collection interface.
We have no measurements for it. Both designs describe the same rows in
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
evaluate <- XtX:::xtx_prepare_rows(location_scale, designs,
                                    fixed = list(y = response),
                                    coefficients = c("b1", "b2"))
all_results <- evaluate(b1 = b1, b2 = b2)
trial <- evaluate(b1 = b1, b2 = b2, outputs = "value")
```

Save the Python example in a source file.

```python
import numpy as np
import XtX
from XtX._prepared import prepare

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
evaluate = prepare(location_scale, designs, fixed={"y": response},
                   coefficients=("b1", "b2"))
all_results = evaluate(b1=b1, b2=b2)
trial = evaluate(b1=b1, b2=b2, outputs="value")
```

## Contract

- A single design defaults to `X` and one coefficient vector named `b`.
  One design can take several coefficient vectors. For several designs,
  pass a named list in R or a mapping in Python. Use each declared
  coefficient in a projection. The projection determines its width. The hosts check row counts. The caller
  must ensure the row order matches.
- Pass fixed columns once in `fixed`. Declare other row vectors by name
  with `rows`. Supply all dynamic inputs by name on every prepared call.
- Use ordinary vectors of length `p` for coefficients and `n` for rows.
  A column matrix can change broadcasting in NumPy or fail in R and is
  rejected. Use double precision for dense comparisons. XtX converts
  numeric inputs to doubles for arithmetic, including integers, without
  emulating host integer overflow, narrow dtypes or array subclasses.
- By default the step returns every output in declaration order. Select
  any nonempty subset by name. A sum is a scalar. A score has one entry
  per column of its design. A weighted product has one row per column of
  the left design and one column per column of the right design. Only a
  same-design product is necessarily symmetric. R's single-column score is
  returned as a vector and array labels are omitted. Results are owned
  independently of subsequent calls.
- The design and fixed data are snapshotted. Changing the originals
  cannot change a prepared result. All dynamic shapes are checked.
  Numerical checks and arithmetic for unrequested outputs are skipped.
  Every invocation has its own scratch and publishes only complete results.

## Reusing owned inputs

If several functions use the same design and fixed columns, take a single
private snapshot. This moves the cost of copying and validating inputs to
an explicit point. The steps below use the same examples as above.

```r
bind <- XtX:::xtx_own_rows(X, fixed = list(y = y))
step <- bind(logistic)
```

```python
from XtX._prepared import _own_rows
bind = _own_rows(X, fixed={"y": y})
step = bind(logistic)
```

Each call to `bind` checks and compiles the supplied function and returns
a separate callable. It accepts `coefficients` and `rows` as above. It
never reads the caller's original data again. For a dense matrix, each host
holds the validated copy in a private handle. Editing the original or
replacing a closure variable cannot give a raw matrix the handle's
validation status. A serialized and restored R closure loses the live
marker and checks its matrix at execution. Prepare Python callables in
the process that will use them.

The simpler one-shot form
takes a new snapshot every time. Both forms take ownership before checking
function syntax, so even an unsupported function can incur a copy.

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

## Execution and numerical behavior

The R and Python translators emit the same numbered operation records as
captured blocks. Both go through the [C planner](../../c/src/plan.c).
Blocks discover eligible reductions while scheduling. A prepared function
declares them explicitly. Both emit one row step through the same binding.
The same compiler walks the dependencies of the requested reductions.
It shares repeated calculations with identical operands in the same order
and with the same type and shape. For example, writing `exp(eta)` in the
loss, score and weights produces one exponential instruction. It never
reorders a product or a sum. Each result names its final instruction. At call time the executor
walks backwards from those instructions and skips unused arithmetic.
The instruction numbers and input slots stay fixed across calls. The limits are 128
row instructions and 128 inputs and constants combined. No model name
or distribution family enters the compiler.

Each projection identifies a design and a coefficient vector. A reduction
identifies its row expression and the designs used for its output. The
general reference executor evaluates active expressions for each row
and accumulates the selected reductions in one pass. Eligible single-design
steps use the existing [tile kernel](../../c/src/tiles.c). These paths
share a plan. Their numerical behavior and speed have yet to be compared.

The following numerical details describe the earlier single-design tile
path. Dense weighted reductions share the ordinary same-design update.
A value-only call has no derivative buffers. A gradient needs no Gram
buffer. Hessian-only requests still use a scratch gradient in the
second-order tile interface.

The estimator author chooses the loss, signs and statistical domain.
For example, explicitly mask a zero-weight predictor before an exponential
can overflow. Active domain errors, nonfinite values and unsupported
product ranges fail the call. Tiny derivative multipliers can trigger a
retry. The executor measures the largest score and weight separately,
then scales each by an exact power of two to keep as many rows together
as possible. A very wide range can require up to three scaled passes
after the initial attempt and measurement. The scalar sum counts once.
Severe cancellation across different passes can still lose precision.

Evaluating both logistic tails preserves representable derivatives even
when the probability on the other side rounds to one. The prepared
sigmoid can preserve a negative tail beyond the range of a host's
reciprocal formula. A literal `p * (1 - p)` still produces zero when
`p` rounds to one. The implementation preserves the predictor's addition
order across output choices. Reductions can still round differently with
other BLAS libraries, worker counts or design layouts.

## Reproduction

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
cc -g -O1 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all \
    -Ic/include tools/test-recipe.c c/src/plan.c -o .arch/check
ASAN_OPTIONS=detect_leaks=0 .arch/check
FUZZ_GRAPHS=150000 make fuzz-plan
python/.venv/bin/python notes/architecture/compare.py
bash notes/architecture/memory.sh
python/.venv/bin/python notes/architecture/profile.py
Rscript notes/architecture/preparation.R > .arch/preparation.tsv
Rscript notes/architecture/binding.R > .arch/bindingR.tsv
python/.venv/bin/python notes/architecture/binding.py > .arch/bindingPython.tsv
METHODS="dispatch block prepared native" bash notes/architecture/bench.sh --smoke
METHODS="dispatch block prepared native" SKIP_SLOW=1 \
    bash notes/architecture/bench.sh > .arch/grid.tsv
METHODS="block prepared" OUTPUTS=full bash notes/architecture/bench.sh f fg f5 fg5 > .arch/shared.tsv
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MALLOC_ARENA_MAX=2 \
    Rscript notes/architecture/series.R > .arch/series.tsv
```

For the downstream comparison also run
`Rscript notes/architecture/fit.R ../XtX.fit/R/objective.R`. The file
argument points at a local downstream checkout. The script reads it and
uses its objective functions in a separate environment. To include
setup, backtracking and linear solves in the timings, run

```sh
ulimit -c 0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MALLOC_ARENA_MAX=2
for n in 200000 5000000; do
    Rscript notes/architecture/fit.R ../XtX.fit/R/objective.R --time "$n" > ".arch/fit$n.tsv"
    Rscript notes/architecture/fit.R ../XtX.fit/R/objective.R --time "$n" matched > ".arch/matched$n.tsv"
done
```

See [measurements and limits](RESULTS.md) for comparator definitions,
raw data and which parts of the larger proposal remain untested.
