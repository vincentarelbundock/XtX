# Golden fixtures

Data and expected results shared by the R and Python test suites
(`r/inst/tinytest/test_golden.R`, `python/tests/test_golden.py`). Both
recompute the results with XtX at one thread and compare them under the
contract below, and report every mismatching quantity of a case.

## Contract

The shared C core calls BLAS (`dsyrk`, `dgemm`, `dgemv`, `dtrmm`, through
`r/src/host.c` in R and SciPy's `cython_blas` in `python/src/XtX/_core.c`)
for the dense part of some products. R and Python may load different BLAS
libraries, and one OpenBLAS picks its kernel, hence its summation order, by
CPU (`OPENBLAS_CORETYPE`), so those quantities can differ in the last bits.

- Both bindings compare `X` and `gsum` bit for bit. In R the response
  moments (`*yty`, `*tss`) are summed in `long double`, as R's `sum()`
  does; the fixtures have x87's 64-bit significand, and where `long double`
  is another type (arm64 macOS, MSVC, Linux arm64) the R tests hold them to
  the bound below, with `M` from `|z|` and `|z| + |zbar|`.
- Python computes `mo_yty` and `w_mo_yty` with NumPy matrix multiplication
  and uses the summation error bound for both on every platform.
- Within an error bound: `xtx`, the weighted crossprod (`w_mo_xtx`), `xty`,
  `xb`, `quad`, `colsums`, `mo_xtx`, `mo_xty`, `w_mo_xtx`, `w_mo_xty`. The
  Gram matrices and `quad` (`dtrmm` and small `dgemm`/`dgemv` on the tables)
  go through BLAS in every case; `xty`, `xb` and `colsums` only in some
  (`num_x_num` at present), but the whole key is held to the bound, since
  which cases take the BLAS path is the kernels' choice.

The bound is that of a sum in any order (Higham, *Accuracy and Stability of
Numerical Algorithms*, 2nd ed., section 3.1): each entry must be within
`2 * gamma(m + 4) * M` of the fixture, `gamma(k) = k u / (1 - k u)`,
`u = 2^-53`, with `M` the same product on the absolute values of the exact
inputs (`|X|'|W||X|`, `|X|'|y|`, `rowSums((|X| |V|) * |X|)`, ...) and `m`
the number of summands of the entry (`n` for products over the rows, `p` for
`xb`, `p^2` for `quad`); the `+ 4` covers products of up to five factors
(weights, interactions, `V`). Each implementation is within
`gamma(m + 4) * M` of the exact value, so two of them within twice that. Being relative to `M`, not to the entry, the bound is
meaningful under cancellation, and a structural zero (`M = 0`) must be
exactly zero. NaN and infinite entries must match exactly, and an entry
larger than its bound must keep its sign. On this data the differences seen
across OpenBLAS kernels are below a fifth of the bound (`quad`) and below 1%
of it for the other keys; a real error (a dropped or doubled row) is many
orders of magnitude larger.

`XTX_GOLDEN_BITWISE=1` holds every quantity to bit-for-bit equality, for an
environment whose BLAS is the one that wrote the fixtures.

Without the fixtures, as in a standalone checkout of the Python package,
`python/tests/test_golden.py` skips itself; in the repository layout
`python/tests/test_golden_presence.py` then fails.

## Files

Numbers are stored as hex floats (R `sprintf("%a", x)`, read back with
`as.numeric("0x...")`; Python `float.fromhex`), so they are exact and need no
extra dependency.

- `data.txt`: the data, tab separated (`y x z w` hex, `f g by` text/integer).
- `cases.txt`: case name and formula, tab separated. Every formula gives the
  same matrix under R's `model.matrix()` and formulaic's `model_matrix()`.
- `results.txt`: pairs of lines, `@ <case> <key> <nrow> <ncol>` then the
  values column-major. Keys: `X` (model matrix), `b`, `V` (inputs), `xtx`,
  `xty`, `xb`, `quad`, `colsums`, `gsum`, `mo_*` and `w_mo_*` (`X'X`, `X'y` and
  `y'y` computed together, without and with weights; `w_mo_xtx` is also the
  weighted crossprod).

Regenerate, from `r/`, with XtX installed (it asserts R's own matrix equals
`model.matrix()`):

    Rscript inst/golden/make.R

Then run both test suites. Regenerate only when the cases change, or
deliberately when the R results change; the diff of `results.txt` is the
review.
- `groups.txt` holds the groups of the rows by the values of a key, and new data
  matched to known groups: hand-written, and read by `test_group_keys` in both
  suites. Its first lines give the format.
- `scales.csv` holds reciprocal extreme inputs and their expected scaled values for both bindings.

## qr() of remote designs

`qr_remote_data.csv` is a small table and each row of `qr_remote.csv` a design
on it (`formula` in R's syntax, rows scaled by `scale` and selected by
`filter`), with what `qr()` must give in both packages, in a database:

- `rank` and `pivot` (from 1), those of `lm()`, which the R test checks;
- `y` and `y2`, the coefficients of these responses: the exact least squares
  solutions, computed in rational arithmetic, not by XtX. The tests compare
  them to a relative 1e-7: the coefficients of `not_centered` and
  `near_kept` are wrong by more than 1e-6 unless they are refined from the rows;
- `qr` and `coef`, the numbers of statements that `qr()` and `qr.coef()`
  send once the levels are known. For `coef`, 2 stands for 2 to 4: a refinement
  from the rows is one statement per step, and rounding decides their number.

Regenerate with `python r/inst/golden/qr_remote.py` (needs the Python package).

## Numerical and dispatch boundaries

The hand-written fixtures below are independent of the generated results.
Both suites check them against simple analytical answers.

- Each row in `qr.csv` tests a constant predictor and response (coefficient
  `y / x`) and the numerical rank of the two columns (1, 0) and (1, delta)
  at the default tolerance.
- Each row in `gram.csv` gives the rows per group, factor levels and selected
  width. Two identical groups repeat the levels cyclically. Their Gram blocks
  are diagonal with the counts of the selected levels. Cases straddle the
  group size, parent size and block fraction cutoffs.

In `selected.csv`, `x` is offset from zero to exercise QR centering.
The true coefficients of the response `3 * x - 2` are (-2, 3).
For the difference between the designs scaled by `s` and `t`, select
the intercept twice. With rows (1e16, 1) and (-1e16, 1) in the quadratic
form, the first column cancels and the second sums to 2. The expected
diagonal is `2 * (s - t)^2`. Both bindings must combine repeated columns
in the same order.
