# XtX without a planner: specification

Status: reviewed 2026-12-31. See LOG.md for decisions and measurements.
Branch: `refactor/dispatch`, from `origin/main` (`bcdb4323`), in the worktree `/home/vincent/repos/XtX-dispatch`.
Evidence: `notes/dispatch/evidence/`. PR #37 (`perf/in-memory-algebra-planner`, head `ccb4a2b5`) is a source of fixes, not the base.

## 1. The principle

> `X` behaves like a matrix. Every ordinary matrix operation works on it, and each operation uses the fast method for its own step. XtX never tries to recognise a larger formula.

`X` gets its class when it is built. Dispatch on that class is the only mechanism. A user writes ordinary R or Python, and the same source runs in memory and on a database.

Consequences, all decided by Vincent:

| # | Decision |
|---|---|
| D1 | No `design_fuse()` in any form (block, `with`, named), no `design_compute()`, `design_explain()`, `compress = TRUE`. No graph, no `plan.c`, no rewriting of R code. |
| D2 | No specialised operator for a combination of operations. `quadratic_diagonal()` and `gram_diagonal()` go: ordinary algebra expresses them. No `rowdot()`, no `crossproducts()`, no `collect()`. |
| D3 | No pattern matching of formulas. In particular, no special case for `diag(X %*% V %*% t(X))`, neither by capture nor by a lazy product. |
| D4 | In memory every call runs at once and returns an ordinary value or a design. Nothing in memory waits. |
| D5 | On a database, small results may wait until something first reads their numbers (section 6). XtX never guesses: it runs no request that the user did not write. |
| D6 | One source for both backends is a requirement, tested as a contract (section 4). Downstream developers must not maintain two paths. Only building `X` and naming the other columns may differ. |
| D7 | Results, accuracy and honest errors of `main` still count. A speed gain never weakens arithmetic. |
| D8 | No public name is added. |

A decision above is not open for revision. If one proves impossible, stop that phase, keep the branch working, and write down why (section 10). Everything else in this document may be improved.

## 2. What the user writes

```r
X  <- design_matrix(y ~ x + firm, data)               # in memory
X  <- design_matrix(y ~ x + firm, con, table = "d")   # or on a database

robust <- function(X, y, cl) {
  G <- crossprod(X)
  r <- crossprod(X, y)
  V <- solve(G)
  b <- V %*% r
  e <- y - X %*% b
  h <- rowSums((X %*% V) * X)
  hc1 <- V %*% crossprod(X * e) %*% V
  hc3 <- V %*% crossprod(X * (e / (1 - h))) %*% V
  cr0 <- V %*% crossprod(rowsum(X * e, cl)) %*% V
  list(b = b, hc1 = hc1, hc3 = hc3, cr0 = cr0)
}

logit <- function(X, y, steps = 25) {
  b <- numeric(ncol(X))
  for (i in seq_len(steps)) {
    m <- with(X, plogis(X %*% b))
    b <- b + solve(crossprod(X, X * (m * (1 - m))), crossprod(X, y - m))
  }
  b
}
```

```python
def robust(X, y, cl):
    V = np.linalg.inv(X.T @ X)
    b = V @ (X.T @ y)
    e = y - X @ b
    h = ((X @ V) * X).sum(axis=1)
    S = XtX.design_statistic(X, "sum", by=cl, weights=e).to_numpy()
    return dict(b=b, hc1=V @ (X.T @ ((e**2)[:, None] * X)) @ V,
                hc3=V @ (X.T @ (((e / (1 - h))**2)[:, None] * X)) @ V, cr0=V @ S.T @ S @ V)
```

Use the section 4 exception for non-generic R functions. Test the original bare plogis call as unsupported as well. These functions (finite-sample factors omitted) are acceptance tests. They must run unchanged on both backends.

## 3. Facts to respect

Measured during the discussion. Recheck any number that decides something: some come from builds of PR #37, and direct calls skipped some public checks.

- **Planning costs more than it saves in memory for factor designs.** Report on 200,000 rows and one factor, planner against direct calls, 4 threads: R 7.2 and 4.2 ms, Python 2.7 and 2.3.
- **One real loss.** Logistic step, 20,000 x 128 dense design, 4 threads, separate calls against the joint kernel: R 18.1 and 5.4 ms, Python 6.2 and 5.3. The weighted `crossprod()` is the likely cause, since `X'u` is cheap: XtX took 7.7 ms in R where BLAS on scaled rows took 4.3. Not proven. Gate G1 depends on it.
- **Leverage.** On 200,000 x 101 with one factor, `X %*% V` as a dense matrix costs 38 ms and 154 MiB, the dedicated kernel under 1 ms. Section 5.2 describes how `X * M` can avoid most work after the product, not the product.
- **DuckDB, 5 million rows.** `X'X` and `X'y` with 5 numeric variables took 72 ms in two statements and 68 in one. One logistic iteration, handwritten, took 53 ms in two and 38 in one, and 133 against 79 with 40 ms added per statement.
- **Fetching `y` with `X'X` by anticipation** cost 35 to 83% more on `X'X`. Hence D5.
- **Merging different groupings** in one scan was sometimes slower than separate queries. Do not build a general merger across keys.
- **ALTREP pending matrices in R** gave base R's answer for 31 of 31 ordinary functions, and worked over a real DuckDB connection. The equivalent object in Python worked for 20 of 22: `isinstance(x, np.ndarray)` and item assignment failed.
- **Thread budgets.** `OMP_NUM_THREADS=4` alone gives XtX 2 workers. Set `options(xtx.threads = t)` or `XtX.options(threads=t)` and the BLAS budget explicitly in every benchmark.

### What fails today

`evidence/prototypes/audit.R`, run on `main`. `audit.py` ran on the tree of PR #37, since the editable install shadowed the build of `main`: rerun it in this worktree.

| Operation | R memory | R database | Python memory | Python database |
|---|---|---|---|---|
| `X * M`, `M` an n x p matrix | error | error | error | error |
| `X^2`, `X * X` | error | error | error | error |
| `X + 1`, `abs(X)`, `X > 0`, `X - number` | error | error | error | error |
| `X * as.vector(e)`, `X * c(e)` | ok | error | – | – |
| `X * w[:, None]`, `X / w[:, None]` | – | – | ok | error |
| `plogis()`, `pnorm()`, `dnorm()` (`expit` in Python) of a remote column | ok | error | ok | error |
| `pmax()`, `ifelse()` of a remote column | ok | error | ok | ok |
| `rowsum(e, cl)` | ok | error | – | – |
| `sweep(X, 2, m)` | ok | error | – | – |
| rows `X[1:3, ]` | ok | error | ok | error |
| column `X[:, 1]` | ok | ok | ok | error |
| `np.column_stack([X, y])` | – | – | ok | error |
| `crossprod(cbind(X, y), weights = w)` | **weights silently ignored** | error | – | – |

`crossprod(cbind(X, y))` also loses the factor structure: 63 ms in memory where two direct calls took 0.5, and about a second on DuckDB for a factor model that took 24 ms alone.

## 4. The contract: one source, two backends

Write this test before changing behaviour. It is the main deliverable after the code itself.

- `r/inst/tinytest/test_same_source.R` and `python/tests/test_same_source.py`. Each case is a function of `(X, y, w, cl)`, evaluated on a design in memory, on the same data in DuckDB, and on the dense matrix with base R or NumPy. Align remote rows by a stable key before comparison. All three must agree in value, shape and names (names: as base R where a dense equivalent exists).
- Cases: every row of the table above, the functions of section 2, Poisson, negative binomial with fixed dispersion, probit, complementary log-log, offsets, prior weights, one-way and two-way clusters, `qr()` with solves, demeaning by group, prediction variances for new data.
- Designs: numeric only, one factor, two factors, interaction, varying slopes, no intercept, sum and Helmert contrasts, rank deficient, one-level factor, missing values.
- A list `unsupported` holds the operations that stay errors on a database, each with a short reason and the expected message. It should be short, and the test fails when an entry starts working. Extend the approach of `test_routes.R` rather than duplicating it, and drop its block and named routes.

**Vincent’s additional models.** In each language run the same function on dense matrices, local designs and DuckDB. Check against dense references and verify gradients and Hessians by finite differences once. Use general algebra only and explain any unsupported case.

- Gaussian and logistic ridge with an unpenalised intercept. Reuse G and the right-hand side across several penalty values for a fixed system. Recompute the working system as the logistic coefficients change.
- Gaussian location and log scale with distinct designs on the same rows. Include the summed log likelihood, both scores and all exact Hessian blocks, including the signed mixed product.
- Spline basis columns with a factor and a non-diagonal penalty S. Store basis columns in the database table. Compute coefficients and effective degrees of freedom by solving against the right-hand side and G.

Compact spline storage and general penalties in gram_operator() are separate follow-ups.

**Naming the other columns.** `with(X, y)` works on both backends in R. For clusters, a remote design refuses `with(X, cl)` as `by`. Accept a remote column as `by` in `design_statistic()`, `rowsum()` and `design_groups()`, in R and Python, so that a function receives `cl` and passes it on. In memory it is a vector. Do not keep the whole data frame alive in the design to make `with(X, cl)` work in memory.

**R details.** A residual `y - X %*% b` is an n x 1 matrix. `X * e` must keep working for vectors, n x 1 matrices and remote columns, as must `drop(e)`, `c(e)` and `as.vector(e)`: on a remote column the last two are the column itself, never a download. Base functions that are not generic cannot dispatch. For `plogis()`, `pnorm()`, `dnorm()`, `pmax()`, `ifelse()` choose the least surprising mechanism that also works inside an unmodified downstream function, such as an `Ops`/`Math` group method where one exists or `with(X, plogis(...))`. If a function cannot work without masking a base function, do not mask it. Give an error that names the spelling that works on both backends, such as `1 / (1 + exp(-eta))`, put it in `unsupported`, and use that spelling in the documentation.

## 5. In memory

### 5.1 Which value an operation returns

1. If the result has a compact structure that XtX already represents, return a design (`X * w`, `X[, j]`, `cbind()` of designs and columns, `X^2`).
2. Otherwise compute the ordinary dense matrix in blocks of rows, on all workers. An n x p matrix is what base R and NumPy would return. Do not refuse it.
3. Never build an n x n matrix unless the user's expression is one. `X %*% V %*% t(X)` is one: compute it if it can be allocated. If the allocation fails, the error says that `rowSums((X %*% V) * X)` gives its diagonal. No size threshold.

### 5.2 Entrywise algebra

This replaces both diagonal helpers. It is one feature, not a leverage feature.

- **`X^k`, `abs(X)`, `X * X`.** For a term that is a product of coded contrasts and numeric variables, the entrywise power is the same term with powered contrast entries and powered numerics. So `X^2` is a design with the codes of `X`, whatever the contrasts, and `colSums(w * X^2)` is the diagonal of `X'WX` without the square and at the cost of a column sum. Hold for scaled designs and column selections. A sum of designs has cross terms: use rule 2. Follow R and NumPy for `0^0`, negative bases, non-integer and negative powers, and NaN. Use a dense fallback if powering components separately would lose a representable result to intermediate overflow or underflow. When a structural zero would not stay zero (`X^0`, `X^-1`, `X + 1`), use rule 2.
- **`X * M` and `M * X`, `M` an n x p matrix.** Structural zeros of `X` stay zero only if `M` is finite there: `0 * Inf` is NaN in R and NumPy. Decide and document one rule, checked in the core. For 0/1 codings a row of a factor term has at most one nonzero, so the product is that factor with a row value `M[i, active column]`: a varying slope that XtX can represent without forming n x p numbers. General contrasts, and anything else, use rule 2 or a compact form that you can show is worth it.
- **Broadcasting.** Keep today's meaning of `X * v` for `v` of length n, in both languages, and of `v[:, None]` in Python. Reject a length that is neither, with a clear message. In R do not recycle silently.
- **Reductions of the result.** `rowSums()`, `colSums()`, `rowMeans()`, `colMeans()` and `crossprod()` of these results must agree with the dense answer, including order of summation guarantees that `quadratic_diagonal()` and `gram_diagonal()` have today. Move their tests to the new spellings before deleting them.

Report the time and peak memory of `rowSums((X %*% V) * X)` and `colSums(X^2)` against the two helpers of `main`, honestly. Losing speed on leverage is accepted. Losing accuracy is not.

### 5.3 `cbind(X, y)`

Return a design that keeps the structure of `X` when the other pieces are numeric columns or matrices with n rows, in R and Python (`XtX.column_stack`, `np.column_stack` where the protocol allows). Use `B <- cbind(X, y); crossprod(B, B * w)`. The former weights argument must error after migration. Independently of that, find every other route by which an argument such as `weights` is accepted and ignored, and make it an error. This is a wrong result on `main`: give it its own commit and test.

### 5.4 Weighted cross-products: gate G1

Vincent's decision. Use `crossprod(X, X * w)` and `X.T @ (w[:, None] * X)` in the gate, examples and recipes. First transfer all kernels, SQL and numerical guarantees to the row-scaled route, with exact symmetry for the same design. Then remove the crossprod weights argument and its exclusive paths, migrate tests, both packages' documentation, recipes, benchmarks, affected published results and the built site. A leftover weights argument must error on designs, including through forwarded arguments. List every affected XtX.fit call in the report. Other weight arguments stay unchanged. Include XtX.fit reduce.R:139 and optim_smooth.R:115 in the migration table.

Vincent's decision on 2026-12-31 supersedes the original timing boundary. For G1 precompute b, w and u outside the clock. Time only X %*% b, crossprod(X, X * w) and crossprod(X, u), or Python equivalents. Compare those same three outputs in each reference block. Keep host arithmetic outside both sides of the limit because R runs it serially.

Report the full step first alongside both blocks. Attribute the gap to host arithmetic, weighted Gram and separate passes, distinguishing measured components from residual estimates. The full step is `eta <- X %*% b`, the host's arithmetic for `w` and `u`, `crossprod(X, X * w)` and `crossprod(X, u)`.

- Sizes: 200,000 rows with one factor of 100 levels, and with 100 + 30 levels, plus a numeric; dense 20,000 x 128, 4,000 x 512, 200,000 x 10. R and Python, 1 and 4 threads, equal explicit XtX and BLAS budgets, warm calls, at least seven repetitions, alternating order. Compare medians of elapsed times, with identical inputs and constructors within each language.
- Reference: the faster of the `design_fuse()` block of `main` and that of PR #37 at `ccb4a2b5`.
- **G1 passes if the three separate XtX calls together take at most 1.25 times the reference in every cell**, with accuracy at least that of `main`. Signed and zero weights, and cancellation, stay correct.
- First find where the 18 ms go. Suspects: validation passes, range scans, copies between row and column order, tile dispatch, serial mirroring, BLAS threads competing with XtX workers. PR #37 has relevant work in `3e57c24d`, `ad293812` and the tile engine: take the kernel, not the scheduling.
- The numerical rules, thresholds and routes stay in `c/`. No tuned constant for one machine.

**Vincent’s follow-up after 527b6188.** Once database work has a clean commit, give the single weighted Gram the joint route’s row-tiled kernel directly. Preserve range and cancellation safeguards, measure the kernel beside the joint calls and repeat the full isolated gate with more repetitions for small cells. If any of the 20 cells exceeds 1.25, keep the planner, report which and why, then stop for Vincent. Only a full pass unlocks phase 6.

## 6. On a database: numbers fetched on first read

### 6.1 Semantics

- `crossprod(X)`, `crossprod(X, y)`, weighted forms, `colSums()`, `colMeans()` and scalar reductions of remote columns return a result whose dimensions and names are known at once and whose numbers are not fetched yet. `crossprod()` of a grouped sum is one too. Grouped tables, remote columns and scaled designs stay the lazy SQL relations they are today.
- The first read of any number of a waiting result sends the waiting requests of that connection, merged where the rows and keys agree, using the existing rules of `xtx_sql_fuse()`. Nothing runs before a read. A waiting result that has been garbage collected is dropped and never sent.
- Vincent requires keeping requests separate when regrouping changes a cancellation-sensitive sum from 1 to 0. Order therefore affects the number of queries, never the answer. Ask first, read later: `G <- crossprod(X); r <- crossprod(X, y); solve(G, r)` is one query, `solve(crossprod(X))` followed by `crossprod(X, y)` is two. Document this in one short paragraph.
- **Reads may happen later than the line that asks for them.** Document from this release on that a table must not change between the two, and that a package must read its results before it writes to the table or disconnects. Combined requests see one version of the table, while separate statements never promised that.
- Dependent work needs no plan: `solve()` reads, so the next requests are a second round.
- `qr()` of a remote design runs at once with its own queries, as today. Waiting requests need not be sent first.

### 6.2 R

- An ALTREP double matrix with real `dim` and `dimnames`. `typeof`, `is.numeric`, `length`, `dim`, `names`, `is.null` and `object.size` do not fetch. `Dataptr`, `Elt`, `Extract_subset`, arithmetic, BLAS, printing, `saveRDS()` and `identical()` do. After the fetch it holds an ordinary vector and drops the request.
- `Dataptr_or_null` returns NULL while waiting. R code runs only on the main thread. XtX's own C code must obtain the pointer before it starts workers.
- R disables garbage collection inside `Dataptr`. Fetch through another method where R allows it, and measure peak memory. Results are small, so this should be a check, not a redesign. An error, an interrupt or a warning inside a fetch must leave R and the queue in a good state.
- ALTREP is marked experimental in R's headers. The package must pass `R CMD check --as-cran` without new notes on the R in use, and must build with R 4.4.0, the minimum in `DESCRIPTION`.

### 6.3 Python

- Try an object that implements `__array__`, `__array_ufunc__`, `__array_function__`, `__setitem__`, `__iter__`, `__float__`, `__bool__`, pickling and the operators, and that becomes an ordinary array when read. Test NumPy, SciPy, pandas and polars consumers, writable views, and copies.
- **Gate G3.** If ordinary code can get a wrong number, or if the only failures are not a short documented list such as `isinstance(x, np.ndarray)`, let Python fetch at once and keep the same source syntax. Say so in the documentation. An honest eager result is better than a fragile lazy one.

### 6.4 Failure rules

| Event | Rule |
|---|---|
| A merged statement fails | Run its requests one by one, once. Each good one gets its numbers, each bad one keeps its own error and raises it at every read. |
| Connection lost or closed | One clear error for each unread request. Never reconnect or retry on another connection. |
| Interrupt | The request stays waiting and can be read again. |
| A fetch triggers another fetch | Must work or give a clear error. Never recurse without bound, never return a value for the wrong request. |
| Two connections | Separate queues. |
| Error far from its line | The message names the call that made the request. |
| Fork, or a serialized waiting object | Serialize the numbers. In a forked child, a request of the parent is an error. |

### 6.5 Gate G2

Keep fetching on first read only if, on DuckDB with 300,000 and 5 million rows, a logistic iteration written with separate calls sends one statement instead of two and is not slower than eager calls beyond noise, the report of section 2 sends no more scans than on `main` without `design_fuse()`, and all rules of 6.4 have tests. Otherwise ship eager databases, state the extra scans, and keep the documentation of 6.1 about late reads. The source syntax is the same either way.

### 6.6 Database algebra

- `rowSums((X %*% V) * X)` must give a remote column. `quadratic_diagonal()` of `main` already does this for remote designs: reuse its SQL so that HC3 on a database survives its removal. State the width limit of each dialect as a clear error.
- `X^2`, `X * M` where `M` is a set of remote columns, `X * w[:, None]` and `X / w[:, None]`.
- `plogis`, `pnorm`, `dnorm`, `pmax`, `ifelse` as section 4 says. The SQL texts exist in `c/src/sqltext.c`: write no SQL in R or Python.
- Keep the correct standard deviation (window mean with correction). DuckDB's own is wrong for large offsets.

## 7. What goes and what stays

**Goes.** Check every use first; some files hold helpers that others call.

- C: `plan.c`, the expression programs and panel plans of `tiles.c` that only the planner calls, their declarations in `xtx_core.h`, and the bindings.
- R: `fuse_block.R`, `graph.R`, `graph_plan.R`, `graph_compress.R`, the block and named forms in `fuse.R`, the graph parts of `explain.R`, `diagonals.R`, and every `if (!is.null(xtx_graph_context$current))` branch in `algebra.R`, `columns_matrix.R`, `columns_public.R`, `subcols.R`, `sweep.R`, `statistic.R`, `groups_public.R`, `primitives.R`, `remote.R`, `cell_gram.R`, `group_transform.R`, and `xtx_block_bindings()` and `xtx_block_given()` in `r/src/frame.c`.
- Python: `_graph.py`, `_plan.py`, `_compressed_graph.py`, the public parts of `_fuse.py` and `_explain.py`, `_diagonals.py`.
- Tools and tests: `make fuzz-plan`, `make plan-oracle`, `tools/fuzz-plan.c`, and the tests that only check capture, plans or step kinds.

**Stays.** `xtx_sql_fuse()` as the merger behind section 6, the multi-query driver it needs, `design_groups`, `design_statistic`, `design_sweep`, `design_reduce`, `design_finite`, `design_matrices`, `design_parts`, `gram_operator`, `qr*`, explicit compression that does not depend on the graph, all structured kernels. `gram_operator` imports `eager` from `_graph.py`: untangle it. `xtx_graph_context` also carries `busy`, `counts` and `inspect` for remote code: keep what is needed under an honest name.

**Tests are evidence, not ballast.** Before deleting a test file, sort its assertions: those about the value of an algebraic expression move to the plain spelling, those about capture or plans go. Record the count of each in the commit message. Fusions that only a block did (`within_gram`, `cell_gram`, `group_standardize`, repeated Gram detection) become plain calls: measure the recipes of `website/recipes/` before and after, and list any that lose more than 1.5 times.

**Removed names.** Vincent decided against compatibility shims and deprecations. Give each replacement briefly in NEWS.

## 8. Fixes to take from PR #37

Cherry-picking conflicts. Port by hand, each with its test, and only what `main` needs: reproduce the defect on `main` first.

| Commit | What | Status on `main` |
|---|---|---|
| `f54abf52` | Remote `qr()` shifts derived from the terms, incomplete changes of basis declined | Reproduced: wrong coefficients, RSS 47 to 379 times too large (kata `bgmg`) |
| `b5099fb1` | Current OpenMP processor count when CPU access narrows | Not reproduced on `main` yet (kata `haws`) |
| `ae577925`, part of `e520a60d` | In-memory QR when term centering is unavailable, shifts from terms | Check |
| `1a5c1879` | One-level factor contrasts in packed Gram entries | Check: it may be a defect of the PR only |
| `d90a29d0`, `77f015ec`, `3e57c24d` | Ordered factor projection, row dots, panel validation | Kernels to reuse where section 5 needs them |

## 9. Phases

Each phase is one or more logical commits that leave both suites passing. Commit messages say what and why, and end as `CONTRIBUTING.md` and the recent history do.

0. **Review.** Read this document against the code. Correct it, improve it, and commit it with a short list of the changes and reasons (section 10). Create one kata epic with one child for each phase. Record baselines: both suites, the benchmarks of G1 and of `website/recipes/`, `audit.R` and `audit.py` rerun on this branch, lines by file.
1. **Defects of `main`.** Remote `qr()`, ignored weights with `cbind()`, processor count, others confirmed in section 8.
2. **The contract test** of section 4, with today's failures listed as known.
3. **Entrywise algebra and `cbind()`** (5.2, 5.3), in memory, then on databases (6.6).
4. **The other gaps** of section 3, until the list of known failures holds only `unsupported`.
5. **Weighted cross-products** and G1.
6. **Removal** (section 7), only if G1 passes. Then documentation: help pages, `r/NEWS.md` and the Python equivalent with a migration table (block, named form, `with` form, both diagonals, `compress`), `CONTRIBUTING.md`, website sources, rebuilt site. Delete the pages about fused operations and planning, and rewrite the recipes with plain code.
7. **Fetching on first read** (section 6), G2 and G3.
8. **Group statistics**, only if everything above is done: `design_statistic(M, "sum")` for a plain NumPy matrix takes about 40 ms where the structured route takes 8 for the same size, so use that route. Profile group standard deviations (161 ms in Python, 60 in R) and remove waste without weakening the arithmetic. Stop if it needs a new algorithm.
9. **Final report** (section 11).

Not in scope: caching `X'X` in the design, HC combinations in one statement, replacing the text reader in `fuse.c`, GPU, any change in `XtX.fit` or `marginaleffects`. `XtX.fit` calls the removed diagonals (`gaussian_reduce.R`, `methods.R`, `objective.R`, `optim.R`, `optim_prox.R`): do not edit it, and give the exact replacement for each call in the final report. Check in the same way the branches `xtx-design` and `xtx-from-main` of `/home/vincent/repos/marginaleffects`, read-only.

## 10. Rules of work

- Work only in `/home/vincent/repos/XtX-dispatch`, on `refactor/dispatch`. Never touch the checkout `/home/vincent/repos/XtX`, its untracked files, PR #37 or `main`. Other agents use them.
- Vincent's publishing decision. Push ordinary updates only to origin refactor/dispatch at phase ends and after other commits passing both suites. Keep private material out. Vincent handles the draft PR. Never force, merge, push another branch, mark ready, wait for CI, release or email.
- Edit the core in `c/` only, then `make sync` and `make sync-check`.
- Numerical decisions, thresholds and SQL belong in the core. R and Python keep the same names and behaviour. Prefer fewer arguments and base R or NumPy conventions.
- `python/.venv` of the other checkout imports that checkout's tree. Create the environment of this worktree with `make py-install`, install R into a private library, and print the path of the loaded package in every benchmark.
- `ulimit -c 0` before R or Python. Limit memory with `ulimit -v` for anything that might allocate n x n. At most one benchmark at a time. Run independent test suites in parallel within the machine's limits. Vincent requires parallel agents on disjoint files for independent tasks and review. Only the lead edits c/, runs sync, commits and pushes. Never overlap benchmarks with heavy work.
- The gate is local: `make test`, `make py-test`, the full tier once before the end, `make databases` if containers are available, `python tools/compare-languages.py 0:20`, `make sync-check`, `R CMD check` as CRAN. Do not wait for GitHub CI. A skipped check is reported as skipped.
- Do not weaken, skip or delete a failing test to pass. If a golden result changes, explain why the new one is right.
- When a route fails twice, stop and look for the cause instead of adding a special case. An improvement must speed up one operation or serve every database query. If it needs to recognise a particular formula, it does not go in.
- Do not stop for questions that this document answers. When it does not, take the simpler choice, record it, and go on. Stop only for a failed gate with its named consequence, or for an action these rules forbid.
- Keep a log in `notes/dispatch/LOG.md`: changes to this specification with reasons, decisions, measurements with commands, failures and dead ends. It must let someone resume the work after an interruption.

## 11. Done means

1. The functions of section 2 run unchanged on both backends in R and Python, and match dense references.
2. `unsupported` is short, and each entry has a clear message.
3. No planner, capture, graph or block remains, or G1 failed and the report says exactly why. `git grep` finds no use of a removed name except in `NEWS`, the migration text and `notes/`.
4. All local gates pass, with counts.
5. The final report, `notes/dispatch/REPORT.md`, at most three pages, answer first:
   - lines removed and added in production code, by language, excluding the copies of the core, tests and documentation;
   - tables against `main` with and without `design_fuse()`, and against PR #37: time and peak memory for the report with one and two factors, the logistic step, leverage, the dense reports 20,000 x 128 and 4,000 x 512, small R least squares, and DuckDB statements, scans and time. Losses first;
   - G1, G2 and G3, with numbers;
   - public changes, with the migration table and the calls to change in `XtX.fit`;
   - what is not done, not tested, or doubtful.

### Follow-up authorized by Vincent after 057d411a

Repeat phase 5 once after profiling the remaining single-operation costs. Keep the same numerical safeguards, 20 cells, reference blocks, 1.25 threshold and stop rule. The row-tiled symmetric kernel is already in 057d411a. The earlier full-height panel timings describe 527b6188.
