# Tried and dropped

Ideas that were investigated and measured, and did not pay off. Kept here so
they are not re-tried without new evidence. Not part of the package or the
website.

## Relaxing the limits of the structured kernel (2026-11-29)

**Idea.** The grouped sums use the structured kernel (`src/structured.c`)
only when its accumulator, Q × G doubles per grouping, is at most
max(2^25, 2 (p + 1) G) (`xtx_colsums_struct_ok()` in `R/primitives.R`), and
when `xtx_struct_ok()` passes, which caps the kernel's cross-moments between
factor cells (about Q²/2) at 2^23 doubles, so about 4,000 cells. The cap
applies to the grouped sums too, though they need only Q × G. Loosening the
factor 2 or the cap would keep more fits on the structured kernel.

**Result.** No benefit. `lm_xtx(y ~ x + f | id + yr)` with 1e6 rows and a
factor `f` among the regressors:

| levels of f | structured allowed | structured on | structured off |
|---|---|---|---|
| 2,000 | yes | 38.3 s | 34.8 s |
| 5,000 | no (cap) | 138.9 s | 118.8 s |

Identical coefficients. With thousands of columns, the time goes to the p × p
cross-product and its factorization, not to the sums; the structured kernel
pays off with few columns and many rows, which never reach these limits.
(Measured with an older installed xtx; the conclusion does not depend on it.)

**Decision.** Keep both limits and the row-kernel fallback, which also covers
non-finite or extreme values and combined designs, and serves as an
independent check of the structured kernel in tests
(`options(xtx.structured = FALSE)`).

## Removing the row-kernel fallback of the grouped sums (2026-11-29)

**Idea.** Use only the structured kernel for grouped sums, dropping the
row kernels from `xtx_gsums_memory()` for simplicity.

**Result.** Not possible without extending the structured kernel. On the
current code these inputs fail `xtx_colsums_struct_ok()` and are fitted
correctly by the fallback; without it they would error:

- a numeric variable scaled by 1e60 or 1e-60, or by 1e30 with its square
  (the magnitude bounds of `xtx_struct_ok()`);
- a factor with 5,000 levels among the regressors (the 2^23 cap on the
  cross-moments).

(An earlier check that suggested otherwise ran on an out-of-date install.)

Nor can the fallback be the only path: `lm_xtx()` with 10 regressors and
three fixed effects, one thread, is 2–6.5x slower with
`options(xtx.structured = FALSE)` (1e6 rows: 0.33 s against 1.97 s on
random matching; 5e6 rows: 1.26 s against 7.00 s on low mobility), with
identical coefficients.

A path to a single kernel would be to rescale numeric variables by powers of
two (exact) before the structured kernel and to lift the cross-moment cap for
grouped sums, which do not use those moments.
