# Golden fixtures

Data and expected results shared by the R and Python test suites
(`r/inst/tinytest/test_golden.R`, `python/tests/test_golden.py`). Both
recompute the results with XtX at one thread and compare bit for bit (the
Python test has a set of operations that are only close, `NOT_YET_BITWISE`, which is empty).

Numbers are stored as hex floats (R `sprintf("%a", x)`, read back with
`as.numeric("0x...")`; Python `float.fromhex`), so they are exact and need no
extra dependency.

- `data.txt`: the data, tab separated (`y x z w` hex, `f g by` text/integer).
- `cases.txt`: case name and formula, tab separated. Every formula gives the
  same matrix under R's `model.matrix()` and formulaic's `model_matrix()`.
- `results.txt`: pairs of lines, `@ <case> <key> <nrow> <ncol>` then the
  values column-major. Keys: `X` (model matrix), `b`, `V` (inputs), `xtx`,
  `xty`, `xb`, `quad`, `colsums`, `gsum`, `mo_*` and `w_mo_*` (design_moments
  without and with weights; `w_mo_xtx` is also the weighted crossprod).

Regenerate, from `r/`, with XtX installed (it asserts R's own matrix equals
`model.matrix()`):

    Rscript inst/golden/make.R

Then run both test suites. Regenerate only when the cases change, or
deliberately when the R results change; the diff of `results.txt` is the
review.
- `scales.csv` holds reciprocal extreme inputs and their expected scaled values for both bindings.
