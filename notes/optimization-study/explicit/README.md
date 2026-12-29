# Explicit grouped computations

The baseline is 3b931a2. The follow-up measurements use the local implementation. Run from the repository root with XtX on R_LIBS, OPENBLAS_NUM_THREADS=1 and the project Python environment. These measurements use DuckDB. Times are median milliseconds within each comparison. Other load varied between runs. The scripts check numerical agreement on the inputs used.

## Centered products without a new API

[scatter.R](scatter.R) computes a weighted scatter from two database queries after construction. First it takes a per-column reference. Then it computes the weighted Gram matrix of a constant column and the shifted columns. The top left entry gives total weight W, the first column below that gives weighted sums r, and the remaining block gives shifted products Q. The mean is the reference plus r/W. The centered scatter is Q − (r/W)r′. The script also combines two partitions while keeping the reference and the small mean offset separate.

On 10,000 rows with a column near 1e15 and range seven, the largest absolute error against a reference computed before adding the large offset was 9.22e18 for unshifted subtraction, 5.82e-11 after shifting, and 4.37e-11 after merging two independently shifted partitions. The script uses a minimum because the ranges are small. An extreme outlier or a zero-weight row far from the weighted center can make that a poor choice. Inputs here are complete and finite with positive weights. The example does not provide a general guarantee of overflow safety or a one-pass streaming accumulator.

## Implemented changes

The ordinary weighted Gram and a scaled design use XtX's weighted product generator. Binding a design into columns first produces ordinary pointwise products. This changes both SQL and intermediate rounding. For example, squaring 1e200 before multiplying by 1e-200 overflows even though the result should be 1e200. The weighted generator protects that calculation.

The shared C generator now uses fixed powers of two for the exceptional cases of a weighted pair. It retains the usual product order for normal intermediates, treats a square separately and keeps the general exponent calculation for longer products. In a DuckDB comparison over two million random signed triples spanning the binary64 exponent range, the old and new expressions agreed for every pair and square tested. The HC1 query in this example shrank from 3,732 to 2,262 bytes including the file newline.

| Ten million rows, eight DuckDB threads | Previous SQL | New SQL |
|---|---:|---:|
| HC1 second query | 89 ms | 82 ms |
| One-way fixed effect including the group count | 305.5 ms | 223.5 ms |

These are eight alternating measured runs with identical coefficients, checking every output at tolerance 1e-8. To reproduce, run [capture.R](capture.R) once with each installed build on R_LIBS, giving each run a different output path prefix. Pass both prefixes to [replay.R](replay.R) from the repository root. The fixed-effect change computes the count once from the shared grouped CTE. See the [separate fixed-effect study](fe.md).

In a fresh five-round [full fit comparison](profile.R), one-way fixed effects took 222 ms for XtX and 235 ms for dbreg. Another run had medians of 251 and 254 ms. HC1 took 125 ms with explicit weights, 126 ms with a scaled design, 99 ms with explicit score columns and 87 ms with dbreg. The score expression can improve timing, but its intermediate rounding and overflow behavior make it unsuitable as an unconditional rewrite.

The [compressed Gram example](cells.R) reuses one grouped table for a normalized Gram, count and response sum of squares. In R, downloading cells versus keeping them in SQL took 26 versus 32 ms for 100 groups and 119 versus 86 ms for 100,000 groups. Grouping remains explicit. The scripts below that use the separate dbreg.R estimator do not automatically use this new expression.

## Baseline fits and isolated reductions

[profile.R](profile.R) runs five measured rounds with fresh designs, 10 million rows, eight threads, and the same dbreg fitting and inference routines in both arms. Coefficients and covariance matrices agreed at tolerance 1e-7.

| HC1 expression | Median ms |
|---|---:|
| dbreg | 80 |
| crossprod(X, weights = e * e) | 128 |
| crossprod(e * X) | 124 |
| crossprod(e * cbind(X)) | 104 |

The scaled design retains guarded weighted arithmetic. Binding the predictors as columns first makes the score products explicit. Intermediate overflow and rounding can differ. The example assumes ordinary finite data. This is a candidate for an explicit score expression. Rewriting every weighted product this way would lose protections.

One fixed effect with 500,000 workers took 295 ms in XtX and 219 ms in dbreg. Isolating just the scatter gave 215 ms for the existing join and 263 ms for grouped covariance on complete data. A separate [join.R](join.R) replay with much noisier timings gave 416 ms for the left join and 460 ms for an inner join. Neither change convincingly closed the gap. These tests do not isolate the entire cause of the difference.

[compression.R](compression.R) takes the path to the user's dbreg.R as its first argument. It times complete XtX HC1 fits using two explicit methods in that script. On three million rows, ordinary moments versus compression took 45 versus 24 ms with 100 patterns and 42 versus 114 ms with 100,000 patterns. Three timed rounds. Both methods used the same data and returned matching coefficients and covariance. The compressed path transfers one row per pattern to R.

## Sparse algebra

[sparse.R](sparse.R) compares an R Matrix calculation after grouped results arrive with a hand-written SQL prototype. Both compute N′ diag(1/d) N and N′ diag(1/d) b. The input has one million complete rows, 100,000 workers, 200 firms, positive weights and known contiguous integer levels. Both use prevalidated groupings. Four threads, three timed rounds.

| Maximum firms per worker | XtX and Matrix | SQL |
|---|---:|---:|
| 2 | 57 | 25 |
| 10 | 128 | 96 |

The SQL prototype returns only the upper triangle and the right-hand side. It requires a self-join whose work can grow quadratically with the number of firms per worker. It assumes complete keys, positive denominators and a small final matrix. At the baseline the R expression N / d failed when N is a dgCMatrix and d is a lazy xtx_group_stat. The implemented expressions now support sparse row division with finite nonzero denominators. They retain separate products for both orientations and compute group totals from original rows to preserve the behavior of signed weights.

The [R implementation](sparse-fit.R) took 61 versus 73 ms for SQL versus local Matrix at degree two and 208 versus 157 ms at degree ten. In [Python](sparse.py), SQL versus SciPy took 45.6 versus 42.7 ms and 189 versus 124.4 ms. SQL used one query for both products. The local comparison required three in Python. The join remains quadratic in the number of occupied columns per row group. Explicitly collecting the inputs allows local multiplication.

## Repeated demeaning

[sweeps.py](sweeps.py) measures graph construction through retrieval of the final Gram matrix. One million rows, four threads, three warm timings. All counts exclude design construction. Each sweep removes two group means.

| Sweeps | Statements | SQL bytes | Median ms |
|---:|---:|---:|---:|
| 2 | 1 | 5,515 | 51.9 |
| 6 | 1 | 15,315 | 140.1 |
| 12 | 1 | 30,051 | 290.6 |
| 20 | 1 | 49,699 | 525.5 |

The script now uses XtX.design_statistic(z, "mean", by=g) throughout. The earlier implementation failed on the second grouping. Computed remote columns now remain on the database in this case.

## Local GLM fusion

[One logistic step](logit-step.R) checks a graph of ordinary arithmetic against a dense gradient and Hessian. The normal-equation right-hand side is the Hessian times the current coefficients minus the gradient. The block uses `plogis()` and can compile the prediction and weighted products into one traversal.

The original check used the former native logit loss. Its largest absolute differences were 7.3e-12 for the Gram matrix and 1.8e-12 for the right-hand side. See the [historical tiled graph measurements](../tiles/results.md) for timing and allocation comparisons.

Keep the fastglm callback until a full fit comparison covers initialization, prior weights, offsets, deviance, clipping, trial rejection, outputs and convergence.
