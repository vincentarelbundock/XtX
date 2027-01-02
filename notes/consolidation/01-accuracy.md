# Project 1: an accuracy promise that holds by construction

Status: plan, for review. Base: PR 41 at 07b74622. Branch: perf/accuracy-contract (local).

## Problem

ARITHMETIC.md promises a relative error of 2^-26 for every output cell, also where
the true value is nearly zero. Cells near zero are ordinary: centred columns,
orthogonal bases, the score at a fitted solution. Fast sums must then be certified
per cell and repaired. One thread, 200,000 x 64, ms: score of y 3.6, score of OLS
residuals 9.3 (BLAS 2.5); Gram of raw columns 31, of orthonormal columns 148 (BLAS 24-27).
The residual scores are 1e-15 of |x||e|: the repair recovers digits of rounding noise,
since e itself was rounded.

## Proposed contract

For finite inputs, t = sum_i w_i x_i y_i, M = sum_i |w_i x_i y_i|, N = ||sqrt|w| x|| ||sqrt|w| y|| >= M:

1. Sums (no second factor), and every cell indexed by a factor level or a group:
   compensated addition always. |z-t| <= u|t| + c u M for products (c: the roundings of
   one product, at most 2), plus second-order terms (n u)^2 M. A plain sum has no product
   rounding, so 2^60, 1, -2^60 gives 1, for colSums, grouped sums, intercept scores
   and factor scores.
2. Numeric by numeric cells (dense Gram, rectangular products, scores): the backward error
   of blocked dot products, |z-t| <= c h u M with h <= 1024 (blocks merged by TwoSum), so it does
   not grow with n. This is stronger than BLAS on the whole matrix.
3. Projections X b and quadratic diagonals: the ordinary row-wise bound, c p u sum|x_j b_j|.
4. Underflow: an additional absolute allowance n 2^-1074 max(1,|factor|), i.e. gradual
   underflow as in ordinary arithmetic. No range scan.
5. Overflow: a cell whose intermediate sums overflow but whose value is representable is
   still returned correctly. Overflow always leaves a non-finite cell, so "not finite" is the
   only trigger of the exact fallback.
6. NaN, NA, Inf, 0*Inf, symmetry, repeatability, and independence of output selection: as today.

## What goes

reduce.c: estimates and bounds per cell, row_bound, norms, mass, grid ranges (exact_range3),
underflow ranges, settle_signs, settle_blanks, repair tiers (repair_product/repair_rows), retry_column,
shared_bound probability, deferral of ranges (vouched, inspect_columns, observe_deferred),
careful_projection as a repair of doubtful (finite) cells, the quadratic replay.
xtx_arithmetic.h: risk in xtx_dot (3 doubles to 2), acceptance tests.
blocks.h: tile_height's probability model, light/usual/careful tiers reduced to what the two classes need.

## What stays

Kernels and planner: tiles, split tables, row tables, derived sets, strips. STRIP_EXACT (exact.c) for
non-finite cells only, STRIP_HOST for non-finite operands. Finite checks where a map skips zeros that
must meet an Inf or NaN.

## Grouped score strips

Now: plain sums + sums of magnitudes + retry. Proposed: TwoSum sums + corrections in the same
8 doubles per row, no retry, no group counts.

## Gates

- Independent exact (Fraction) checks of the new bounds: random, cancelling, sorted, 1 and 4 threads,
  dense / factor / mixed / grouped / selected / scaled.
- No slower than PR 41 or main on ordinary data; the near-zero cases within ~1.2x of ordinary data.
- Full R and Python suites. A test may only change if it asserts the withdrawn promise
  (relative accuracy of a cancelled numeric cell, or underflow rescue); every such change is listed.

## Open questions

- Is class 2 right for a dense 0/1 column? It gives a weaker answer than the same column as a factor.
- Is dropping the underflow rescue of weighted products (w = 1e200, x = 1e-160) acceptable?
- Is any caller (qr(), center, gram_operator, compress) relying on the relative accuracy of near-zero cells?
