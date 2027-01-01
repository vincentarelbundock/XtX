# Shared numerical fixtures

The R and Python suites read the same data, model matrices and reference
results. The generator uses base R. It never loads either XtX binding.
Both suites run these small comparisons at one thread. Separate tests
exercise repeated calls and different thread settings.

## Contract

The input `X` must match `model.matrix()` exactly, including signed zeros.
The Python test also checks that Formulaic constructs the same inputs.
Keep the signs of infinities and distinguish missing values from ordinary
numbers. R also distinguishes `NA` from `NaN`. NaN payload bits and the
order in which R attributes were inserted do not affect this comparison.

A reduction can use any summation order. For each output, calculate the
corresponding sum of absolute contributions `M` from the inputs. For
example, a weighted Gram uses `|X|′ |W| |X|` and a grouped sum uses the
column sums of `|X|` within that group. Allow at most `m` summands per
cell, using the largest group size for a grouped sum, the number of rows
for a column sum, `p` for a projection and `p²` for a quadratic form.

For these ordinary-range fixtures let `u = 2^-53` and
`g = (m + 4) u / (1 − (m + 4) u)`. The four extra operations allow for
products of up to five factors. A standard forward bound for each of two
summation orders is `g M` (Higham, *Accuracy and Stability of Numerical
Algorithms*, 2nd ed., section 3.1). Since the estimate of `M` itself can
round down, the comparison uses `2 g / (1 − g)` times that estimate.
An entry with zero absolute contributions must be zero.

This compares two rounded calculations on ordinary input. For severe
cancellation, underflow and overflow, use analytical answers or independent
higher precision. In particular, a grouped sum of `2^60, 1, -2^60` must
give 1 even if a naive sum in the reference language gives 0.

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

Regenerate from `r/` when the inputs or reference calculation change.

    Rscript --vanilla inst/golden/make.R

Review the diff, especially any change to `X`, `b` or `V`, then run both
test suites. A new XtX summation order needs no new expected values.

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
