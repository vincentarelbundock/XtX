# Accuracy of local sums of products

The operands decide the arithmetic, never the values. Every result has a
bound that holds before the first row is read, so no finite sum is checked
or computed twice. Near-zero cells of centred or orthogonal columns, and the
score at a fitted solution, take the time of any other cell.

Let `t = Σᵢ wᵢ xᵢ yᵢ` be the exact real sum for the finite binary64 values
supplied to one output cell, `M = Σᵢ |wᵢ xᵢ yᵢ|`, `u = 2⁻⁵³` and `n` the number
of rows. Row expressions, interactions and row scales were rounded before.

## The promise

| Cell | Bound of the error, besides `u·abs(t)` | Example |
|---|---|---|
| Sum of one operand over rows or groups | none to first order | column sums, `X'w` for an intercept or a level, group sums of a column |
| Level by level | none to first order | a factor in `X'X` or `X'WX`, by group too |
| Level (or group) by numeric | `2 u M` | `X'WX` between a factor and a numeric, scores by cluster |
| Numeric by numeric | `c u M`, `c < 520` | a block of `X'X`, a score `X'y`, `diag(X'WX)` |
| Projection `X b`, quadratic form `x'Vx` | `c u M`, with `c` the additions of a row | predictions and their variances |

The first four have a second-order error as well, below `16 n³ u² m`, where `m` is
the largest term of the whole pass, including reference levels and excluded rows.
It concerns all cells of the pass and not only the one that holds this term. For `n = 10⁶` this is `2 × 10⁻¹³ m` if all roundings
have the same sign, and some `10⁻²⁰ m` if their signs are random.

- `2⁶⁰, 1, −2⁶⁰` adds up to 1 for a level, a group or a column sum.
  `10⁴⁰, 1, −10⁴⁰` need not: `10⁴⁰ u²` is far above 1.
- The same weights times a numeric column need not give 1, as with BLAS.
- A 0/1 column given as a number is numeric. An intercept inside a block of
  numeric columns is one of them.
- A level is an entry of 0, 1 or −1. Any other contrast is numeric.
- The first-order bounds do not grow with `n`, as those of one long sum do. They
  are absolute for a cell: a sum that cancels has few correct digits.

**Overflow.** A cell whose exact sum is a binary64 number is finite, even if it
overflows on the way. **Underflow** is gradual: each partial product that is
subnormal loses at most half a unit of 2⁻¹⁰⁷⁴, times the factors that follow it.
Sums by level, and sums of one row at a time, do not lose `w x y` when only
`x y` underflows. BLAS multiplies `w` and `y` first, and a quadratic form the entries
of `x` by those of `V` in any order.

**Missing and infinite values, implicit zeros and symmetry** are in the
[operation contracts](CONTRACTS.md).

## How it holds

Every sum is a pair `xtx_dot {sum, error}` from a kernel to the result, and
pairs merge with TwoSum, across blocks, workers, levels and contrasts.

- **Tiles** ([blocks.c](../../c/src/blocks.c)). BLAS multiplies at most 512 rows.
  Each term then meets at most 512 additions and two products. Dot products
  for a single response use 16 lanes of 1024 rows, which is less.
- **Rows of a table** (level by numeric). One compensated addition per entry, of a
  product with one or two roundings.
- **One row per group.** If the group codes are a permutation of the rows, each cell of a grouped
  score is one product, rounded once and written directly.
- **Split products** (levels). `q = (σ + v) − σ` keeps the bits of a term above a
  fixed position. The position leaves room for the sum of all rows, so these parts
  add exactly. The low parts are below `16 n u m` each, and their ordinary sum gives
  the second-order error. A compensated addition per cell takes about twice the
  time, and its bound is of the same kind.
- **Derived sums** by fewer levels merge the pairs of cells by more levels.

## What is computed again

Only a cell that is not finite. Each operand of a product enters some sum over
all rows, including the sums of reference levels and of excluded rows. An operand
that is not finite therefore leaves a sum that is not finite (`0 × Inf` is NaN).
`finish_product()` looks at the operands only then:

1. With finite operands, `scan_strips()` adds the products of the cell exactly
   ([exact.c](../../c/src/exact.c)) and rounds once.
2. Otherwise a level would have skipped the implicit zeros that must meet this value.
   The host's order of operations, with all zeros present, replaces the cell.

A split cannot hold a product near the largest double. Its term fails as a whole,
and its cells count as not finite. A projection or a quadratic form that is not finite
has an exact sum for that row alone.

## Assumptions about BLAS

Each entry of a product has the error of some order of its multiplications and
additions. Strassen-like algorithms do not have this property. BLAS may skip a zero
that must meet a value that is not finite. A column with such a value shows on the
diagonal of `X'X`. A product of two designs has no such diagonal, so its operands are
checked unless the design already was. Weights are always checked. All cells of such a column are then computed again.

## Host arithmetic

For ordinary products [R](../../r/R/algebra.R) can revisit missing
projection rows with `%*%` in bounded blocks and missing reductions with
`base::crossprod` on the relevant rows. [Sums](../../r/R/primitives.R)
can likewise replay through `sum`, `colSums` or `rowsum`. This preserves
host handling of `NA` and `NaN`. The result can depend on `matprod`.
[Python](../../python/src/XtX/_rows.py) leaves exceptional products to
the native reader. It converts designs in whole rows for `X B` and
quadratic diagonals or whole columns for `Xᵀ W`, keeping each dot within
a single block.

## Row scales and weights

The [local row reader](../../c/src/rows.c) applies each scale in order.
For `(X * a) * b` it rounds each entry after multiplying by `a` and again
after multiplying by `b`. For `(X − Y) * a` it finishes the difference
before applying `a`. A nonfinite scale also reaches implicit zeros.
Exact replay starts from the resulting entries and cannot undo their
rounding, overflow or underflow.

A weight supplies a third factor to a design product. The distinction
matters even with finite inputs. With `m = DBL_MAX`, the weighted product
of ¼ and 2 with weight `m` is `m/2`. Rounding `m * 2` first gives infinity.

- An explicit `weights` argument multiplies two completed entries.
  Any scales on those entries remain in place.
- Without an explicit weight, pair the whole-row scales from the
  inside out. Equal numbers of scales give two completed entries.
  If one side has more scales, use its last multiplier as the weight.
  Thus `(X * s)' ((Y * t) * w)` uses the two rounded entries and
  weight `w` even if the designs or scales occupy different buffers.
  Sharing an input can enable symmetry. It never decides which
  multiplications round before the reduction.
- A column sum of `w * X` uses the rounded entries of `w * X`. A score
  `(w * X)' u` against a response vector does too. Here `w` belongs to
  the design, even if moving it into the response would avoid overflow.

## Checks

[`check_bounds.py`](../consolidation/check_bounds.py) compares each class with exact rational
sums, with and without cancellation, on one and four threads.
