# Accuracy of local sums of products

Within the [operation contracts](CONTRACTS.md), the unit of accuracy is **one output cell**. Let

    t = Σᵢ wᵢ xᵢ yᵢ

be the exact real sum for the finite binary64 values supplied to this
operation. Either factor, or the weight, can be one. A group limits
the rows in the sum. A projection takes its sum over columns. An
implicit design zero must have the same meaning as an explicitly stored zero.

The working target is relative error at most `sqrt(DBL_EPSILON)`
(2⁻²⁶, about 1.49 × 10⁻⁸) for normal results. This extends the existing
target for projections to other local reductions. The fallback rounds
to nearest, ties to even. At zero and in the subnormal range its absolute
error is at most half a binary64 quantum (2⁻¹⁰⁷⁵). A true zero returns zero.
An overflowing cell is rounded at the binary64 boundary.

This is a design target under the assumptions below. It still needs
independent runtime checks across compilers, BLAS libraries and platforms.
Its scope is limited to the checked paths below.

## Scope

- [The local executor](../../c/src/reduce.c) treats the actual design
  entries and row expressions as inputs. Rounding in an interaction,
  a link function or a previous operation has already happened.
- A sufficient bound certifies a fast answer. Doubtful dense products
  get a compensated dot, then exact replay if needed. Ordinary projection screens in
  `reduce.c` go directly to exact replay on failure. Finite operands and disjoint
  support can establish a structural zero without replay.
- Ordinary products can replay exceptional cells in operand order,
  including implicit zeros. Final rounding can produce infinity alongside
  accurate finite cells. Prepared calls require finite active inputs,
  intermediates and outputs. Unrequested expressions are inactive.
- Full and selected local products can use this reducer, including with
  group codes. Variance and standard deviation, sparse crosstabs,
  host fallbacks, SQL, QR and user callbacks need separate checks.
  A well-conditioned dot product also says little about the conditioning
  of an entire regression.

### Host arithmetic

For ordinary products [R](../../r/R/algebra.R) can revisit missing
projection rows with `%*%` in bounded blocks and missing reductions with
`base::crossprod` on the relevant rows. [Sums](../../r/R/primitives.R)
can likewise replay through `sum`, `colSums` or `rowsum`. This preserves
host handling of `NA` and `NaN`. The result can depend on `matprod`.
[Python](../../python/src/XtX/_rows.py) leaves exceptional products to
the native reader. It converts designs in whole rows for `X B` and
quadratic diagonals or whole columns for `Xᵀ W`, keeping each dot within
a single block.

### Row scales and weights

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

### Grouped sums and means

For each group and requested column, a local grouped sum and the
corresponding indicator product reduce the same members under the
finite-cell target above. This includes `rowsum()` on a design in R,
`design_statistic()` in both languages, `crossprod(g, X)` and `g.T @ X`.
A mean divides the checked sum by the group count. A weighted mean
uses a checked dot product for its numerator and a checked sum of weights
for its divisor. The target applies to each sum before division.

Plain local columns use the same checked sums without groups. An
unweighted average of finite entries must fit even if the total
overflows. For an infinite total, repeat the checked product with
a constant power of two `a = 2^-ceil(log2(width))`. Here `width` is
the number of columns for a row mean and the total row count otherwise.
Since `width × a ≤ 1`, the scaled total of finite entries fits. Divide
the replacement by `count × a` and keep all other cells at their original
scale. The extra division can round. This rule also leaves genuine
infinities in place. It does not extend to signed weighted means, whose
divisor can vanish.

In R, each column of a sparse left operand `W` in `crossprod(W, X)`
is one group of stored entries. Each selects a row of `X` and supplies
its weight. Several groups may use the same row. All contributions
to a cell enter one checked reduction. Rounding partial products before
adding them can lose a residual, even when the final sum fits.
Absent entries skip the row. A stored zero is a multiplier.

Supplying `weights = w` to a local statistic asks for a dot product of
the completed column with `w`. Explicitly scaling a column first rounds
each multiplication. For `d = 2^-27`, `x = (1 + d, -1)` and
`w = (1 - d, 1)`, the dot product is `-2^-54`. The first entry in
the explicitly scaled column rounds to 1 and the column sums to 0.

For 2⁶⁰, 1 and −2⁶⁰ in one group,
the sum is 1 and the mean rounds to the binary64 value of ⅓.

The grouping fixes row membership, labels and group order. A column
selection fixes column order and multiplicity. Within these constraints
the reducer can choose the order of additions. With inputs and execution
settings fixed, repeated calls and changes to the other requested outputs
must preserve the bits of each common finite result. Ordinary calls keep
the host's rules for missing values and infinities within each group,
including the distinction between `NA` and `NaN` in R.

### Scores and Gram diagonals

[Transpose products](../../c/src/rows.c) can bind a response as a
score `X' u`. The reducer keeps each response aligned with its original
row. For a constant column of ones and responses `2⁶⁰, 1, −2⁶⁰`, a
plain sum of the responses before multiplication can lose the entire
score of 1. The checked paths retain the original responses for replay.

A mapped bucket with no weight or numeric operand counts structural
ones. Each surviving row contributes once to the bucket. If the full
partition has at most 2⁵³ rows, each partial count and their sum are
exact binary64 integers. Incrementing the high sum alone leaves the
correction and risk at zero, just as the compensated update would.
This also permits adding a whole panel length to an ungrouped intercept.
Group omissions and reference levels still exclude their usual rows.
Signed contrasts combine buckets after counting. Numeric terms, varying
weights and larger partitions retain the compensated update.

The general dense score route uses compensated column sums, with
a separate accumulator per group. Indicator columns can add a response directly
to its level. A dense matrix of responses can instead use a checked
rectangular product. Uncertain cells can replay the original terms.

For a grouped dense transpose with direct inputs, if the group codes
are a permutation of 1 through n, each cell has exactly one term.
The worker owning row i writes its group directly. For a weighted score,
rounding the exact sum means rounding the single product. For a scaled
design the same rounded product is already the design entry. Even a
subnormal product needs no residual since no later term can add to it.
Adding positive zero restores the zero sign of an initially empty sum.
Nonfinite results return to the general checks. The permutation proof
is shared by all scores in the pass. Equal row and group counts alone
would allow a repeated code and an empty group.

For other grouped dense transposes with direct inputs, a worker can own
strips of four columns. With few columns a row split can leave less
work on the busiest worker. Each strip worker reuses a table with one
row per group and a spare row for omitted inputs. A row holds eight
doubles, four sums and four sums of magnitudes.
The worker counts rows per group once. It needs neither column norms
nor a second pass to find groups containing only zeros.

For one cell let m be its row count, S the requested sum, z the computed
sum and A the computed sum of magnitudes. The terms of a weighted score
are exact products. For a scaled design `u * X` the terms are already
rounded entries fl(uᵢ xᵢ). Both use the same rounded values in the first
pass. For exact products only, a nonzero pair of operands must contribute
a positive magnitude even if the product rounds to zero. The vector
loop sets the lowest bit of the magnitude for each such pair and the
scalar tail raises a lost magnitude to DBL_MIN. Both can only increase A.
Thus A = 0 certifies S = 0, including an empty group. A cancellation
with A > 0 and z = 0 always needs another check.

Long strips use the existing two-level sums. A second table costs
eight merges per group and each input row updates eight entries.
The existing budget of one merge per 128 updates gives an interval
of 128 (G + 1) rows, rounded up to a whole block. If this interval
L is shorter than n, the worker accumulates each L-row partial table
into a second table. Otherwise it uses only the first table.

Write u = 2⁻⁵³, ε = 2u and η = 2⁻¹⁰⁷⁴. Each term passes through at most
m roundings, one product and at most m − 1 additions. Adding to an
empty accumulator is exact, including when four consecutive rows are
combined in pairs first. With two levels a path has at most L roundings
in its partial sum and at most ⌈n/L⌉ − 1 further additions. Thus take
d = min(m, L + ⌈n/L⌉ − 1) with two levels and d = m otherwise.
A subnormal sum of doubles is exact since both operands are multiples
of η. Only product rounding needs an additive
allowance, at most η/2 per term. For finite arithmetic let B be the
sum of absolute target terms. Expanding the rounding factors along
each path gives

    |z − S| ≤ ((1 + u)^d − 1) B + (1 + u)^d m η/2
    A ≥ (1 − u)^d B − (1 + u)^d m η/2.

Since d ≤ m ≤ INT_MAX on this route, r = d u < 2⁻²². Using
`(1 + u)^d ≤ 1/(1 − r)` and `(1 − u)^d ≥ 1 − r`, substitution bounds
the error by `r A/(1 − r)² + m η`. The shared projection screen uses

    E = (d + 2) ε A + d DBL_MIN.

The first coefficient leaves almost a factor of two for rounding even
for the largest d. For a nonblank cell d ≥ 1, so d DBL_MIN ≥ 2⁵² η
exceeds m η by a factor of at least 2²¹, leaving room for rounding.
Accept a nonblank cell only if E < 2⁻²⁷ |z| and E < DBL_MAX − |z|.
The first test gives relative error at most 2⁻²⁷/(1 − 2⁻²⁷) < 2⁻²⁶
against |S|, with ample slack for the comparison. Nonfinite results
fail the screen. For each affected column the worker reuses the table
to recompute only flagged groups with compensated dots, retaining
product residuals for scores and adding rounded entries for scaled
designs. Remaining failures go to the general row program for replay.

`gram_diagonal(X, weights = w)` reduces `Σᵢ wᵢ xᵢⱼ xᵢⱼ` for each requested
column `j`, using the same completed entry twice. A selected design
keeps column order and repeats through both fast and exact evaluation.
The accumulator holds a vector even when the row reader needs scratch
space for the full parent. In [R](../../r/src/kernels.c), the native
path for plain integer and logical matrices reuses one double column
and converts missing values before reduction.

### Row quadratic diagonals

For `diag(X V Xᵀ)` the target applies to **one final scalar per row**.
After applying row scales, let x be the requested entries, including a
separate position for each repeat. Write fl for binary64 rounding.
For finite V the staged reference is

    zⱼ = fl(Σᵢ xᵢ Vᵢⱼ)
    t  = Σⱼ fl(xⱼ zⱼ).

Both sums here are real sums. The two roundings matter. For example,
`(1 − 2⁻²⁷)(1 + 2⁻²⁷)` rounds to one, so adding −1 afterwards gives
zero. The [local evaluator](../../c/src/rows.c) screens the whole row.
Dense panels use BLAS. Sparse rows visit only the listed positions in
both sums. Individual intermediate projections have no separate accuracy
promise in a successful fast evaluation.

A failed screen replays the row. Round each exact inner dot once,
round its product with the matching entry, then sum the rounded terms
exactly and round once. If a projection might overflow, replay includes
all target positions, even those whose entry is an implicit zero.
Zero times infinity gives NaN. Nonfinite terms use ordinary addition.

The [tie-breaking fixture](verification/quadratics.py) shows why replay
starts at the inner dots. For x = (1, 1, 1), take the columns of V to be
`(1, 2⁻⁵³, 2⁻¹⁰⁷)`, `(−1, 0, 0)` and zero. The last addend of the first
dot breaks a tie, giving `1 + 2⁻⁵²` after rounding and `2⁻⁵²` after
cancellation. Rounding the low part to `2⁻⁵³` first loses the tie breaker.
Even an exact outer sum then gives zero.

[R](../../r/R/primitives.R) uses host arithmetic for unsupported inputs
or nondefault `matprod`. With native answers it revisits missing rows
only to resolve `NA` versus `NaN`. The argument covers local quadratic
diagonals. The rest of a tile callback or a SQL query needs its own checks.

## The common decision

For a fast result `z` and an upper estimate `B` for `|z − t|`,
[`xtx_dot_accepted`](../../c/include/xtx_arithmetic.h) requires

    B < ½ sqrt(DBL_EPSILON) |z|
    B ≤ |z| − DBL_MIN
    B < DBL_MAX − |z|

A nonfinite value or bound fails. If the first inequality holds with
δ = ½ sqrt(DBL_EPSILON), then |t| ≥ (1 − δ)|z|. The relative
error against the true answer is at most δ/(1 − δ). This leaves
room for rounding in the comparison. The other checks protect the
classification of results at both ends of the normal range.

A size-independent example is `2^60 + 1 − 2^60 + 4096`. The exact
answer is 4097. Returning 4096 loses one unit. A check designed
only to detect complete cancellation can miss it.

## Where the estimates come from

Assume binary64 rounding to nearest with ties to even, gradual underflow, and no unsafe
reassociation or contraction of the compensation steps. Write
`u = DBL_EPSILON/2` for the unit roundoff of the accumulator, and
`γ(k) = k u / (1 − k u)` when k u < 1. The usual product of k rounding
factors differs from one by at most γ(k). This follows by bounding it
between (1 − u)ᵏ and (1 + u)ᵏ.

### Compensated row reduction

An `xtx_dot` cell stores a high part H, a correction L and a nonnegative
risk Q. The risk measures what rounding can still cost in units of u.
Write fl for rounding to binary64. Decline the estimate if
`FLT_EVAL_METHOD != 0`, n u ≥ 1/4 or the state is nonfinite.
Here n bounds the number of contributions to this cell.

A structurally omitted factor of one can be dropped before forming
a contribution. An explicit one can still enter the longer formula.

- A single value v, including the weight on an indicator, starts as
  (v, 0, 0).
- For a pair use (p, fma(x, y, −p), 0), with p = fl(x y) rounded
  separately. A zero factor gives exact zero. For two nonzero factors
  require `|p| ≥ 4 DBL_MIN / DBL_EPSILON = 2⁻⁹⁶⁸`, otherwise replay.
  Then |x y| ≥ 2⁻⁹⁶⁹. The exact product has at most 106 significant
  bits, so its lowest bit is at or above 2⁻¹⁰⁷⁴. Rounding to 53 bits
  leaves a residual of at most 53 significant bits. A correctly
  rounded FMA therefore recovers the entire residual.
- For three factors let a = fl(x y) and v = fl(a w). This order makes
  the cell independent of which entry is on the left. Store (v, 0, |v|).
  With nonzero factors require both a and v normal, otherwise replay.
  Each rounding error is at most u times the rounded magnitude, so
  |v − w x y| ≤ u |v| + u |a w| ≤ (2 + u) u |v|.

On x86-64 with glibc and GCC 8 or later the code requests FMA and
baseline versions of the block and column loops.
The [R](../../r/configure) and [Python](../../python/meson.build) builds
disable automatic contraction when supported. Otherwise
`xtx_rounded_product` stores the product as a volatile double before
forming the residual. The argument above requires a correctly rounded
`fma` on every path, including library implementations.

The same merge combines contributions, blocks, workers and
levels of a factor. TwoSum gives H and h with H + h = H₁ + H₂ exactly.
The remaining steps are

    T = fl(L₁ + L₂)
    L = fl(T + h)
    Q = fl(fl(Q₁ + Q₂) + fl(|T| + |L|))

The two low additions cost at most u (|T| + |L|) in absolute error.
For a single binary64 term, L₂ and Q₂ are zero. Adding zero to L₁ is
exact and needs no charge. The update can use L = fl(L₁ + h) and
Q = fl(Q₁ + |L|). A single worker's finished cell can be checked
directly. Neither shortcut increases the depth of the risk sum.
An addition of binary64 values that rounds to zero or a subnormal is
exact because both operands are multiples of 2⁻¹⁰⁷⁴.

Let S be the real sum of the initial risks and the charges at merges
of two nonempty children, omitting |T| for the single-term update.
Empty children leave H and L unchanged and can only increase Q.
Each row contributes to at most
one level of a given margin. In the tree with empty children removed,
each charge passes through at most 2n nonnegative additions. Hence

    Q ≥ (1 − u)²ⁿ S ≥ (1 − 2 n u) S ≥ S / 2
    |H + L − t| ≤ 2.01 u S ≤ 5 u Q

For z = fl(H + L), add at most u |z|. The implementation allows
`B = 8 u Q + DBL_EPSILON |z|`. A finite z with Q = L = 0 is already
exact and can bypass the common decision even at zero or below DBL_MIN.

The slack covers rounding B even with binary64 `long double`. For normal
z and Q each scaled term is at least one binary64 quantum. Rounding a
quantity that large retains at least two thirds of its value, even at
the midpoint between one and two quanta. The final addition retains
at least 1 − u, enough to cover 5 u Q + u |z|. If Q < DBL_MIN, every
charge is subnormal or zero by monotonicity. Then all low additions
are exact and no nonzero triple was charged. Only the final rounding
of z needs an allowance.

### Block kernels

Products of designs do not keep a risk per addition. The kernels of
[`blocks.c`](../../c/src/blocks.c) add many cells at once. Each cell
then gets one bound, from norms of its two columns. By Cauchy–Schwarz

    Σ |wᵢ xᵢ yᵢ| ≤ M = ‖x‖ ‖y‖,  with ‖x‖² = Σ |wᵢ| xᵢ².

`product_plan` chooses a kernel for each pair of terms. All of them
return a sum in two parts H + L and a bound B of its error. The value
z = fl(H + L) is accepted if `B + DBL_EPSILON |z|` passes the common decision.

**Numeric by numeric, many columns.** The row limit L from
`xtx_tile_height()` is between 1 and 1,024. Divide each panel of m rows
into ceil(m/L) tiles whose lengths differ by at most one. This minimizes
the longest dot for that number of BLAS calls. Let h be the longest
tile actually used across all panels and workers. A short final panel
can itself be the longest tile. Each term meets at
most h − 1 additions and two roundings of its product. The sums of tiles are added by
TwoSum, and the residuals beside them. These residuals are at most u M
each. With b tiles their own additions cost at most (b u)² M, which
stays below u M for all supported lengths. The bound is

    B = (h + 16) u M.

The slack covers these, the final sums and the relative error of the norms, which is far
below 1/h. The norms come from the diagonal if all
weights have one sign. Otherwise `xtx_block_norms()` adds |w| x² separately.

**Numeric by numeric, few columns.** `xtx_wide_dot()` starts each of 16
lanes from a constant C = 1.5 · 2ᵏ. Partial sums that stay in the binade
of C are multiples of one unit U = 2ᵏ⁻⁵². Then t = fma(x, y, s) and
q = t − s are exact multiples of U, and r = fma(x, y, −q) is what rounding
lost, at most U/2. The high sums are exact. A change in the sign or
exponent of any partial sum shows that C was too small, and the block starts
again. Only sums of the small parts r round. For d = m/16 + 1 parts in a
lane they cost less than `DBL_EPSILON² C d (4d + 140)`. If no r is nonzero
the sum is exact.

Repairs use a careful variant. The small parts of a lane add up from a
constant of their own, 2⁴⁴ times below C. It always has room for the 128
parts of a lane, each at most U/2, and their roundings have sums as well. Each
r then rounds at most twice, and their total once, so the cost for m rows is below
`DBL_EPSILON² C (m/2 + 16)`. These sums are close to zero, so that C starts
with room for √m terms rather than m. A wrong guess shows as above.

**Scores.** Most entries of X'u are far from zero. If u takes at most simple arithmetic
on inputs, the first pass is an ordinary sum in 16 lanes, with A = Σ |xᵢ uᵢ| beside it.
Each term of a block of m rows meets at most m/16 + 17 roundings, and

    B = (m/16 + 18) DBL_EPSILON A.

An entry in doubt goes straight to the careful sums. For an input u and no levels in
the product, the range of u is read only if an entry is in doubt, infinite or below `DBL_MIN/DBL_EPSILON`.

**Level by numeric.** Rows are added to the row of a table selected by
the level, with a correction per cell. A product by a scale keeps its
residual, so that only second-order terms remain. For n rows B is
`((n + R + 2) DBL_EPSILON)² M` with R workers, plus `4 DBL_EPSILON M` if the scale
is itself a rounded product. The first norm belongs to the level. Four
successive rows of the same level, as in sorted data, first add up by TwoSum
outside the table. That adds no rounding, and the bound is the same.

**Level by level.** Each product is split at a fixed bit as above, with
q = fl(fl(C + v) − C). The high parts are multiples of U. C leaves room for
all rows of the data, so that their sums stay below 2⁵³ U and are exact. A
larger product needs a larger C. The sums so far are then split again at the
new bit (`xtx_regrid_split()`), and what moves joins the low parts. Workers
agree on the largest C before their cells add up. Let A be the sum of |r| and of
these moves. Each low sum then rounds once per row and per move, and B for n
rows and k moves is `(n + k + 2) DBL_EPSILON A`. Workers add 2R `DBL_EPSILON` A.
Bounds are kept by set of cells, not by cell. With three factors, the residual
of v is exact to second order, and `4 DBL_EPSILON² n max |v|` covers the rest.
Counts are exact. An empty cell has a low part of minus zero, which no row
leaves there, and is a sure zero.

One bound for all cells is loose for small ones. With products up to M, B is below
n³ M 2⁻¹⁰³. A cell of m products of both signs is in doubt if it is within
2²⁶ B of zero, with probability near n³ 2⁻⁷⁵ / √m. If less than one such cell
is expected, the table is split (`shared_bound()`). Otherwise each addition is
compensated and each cell has a bound of its own.

**Exact cells.** If every value of x, y and w is a multiple of 2ᵍ and below
2ᵗ for its own g and t, then products are multiples of 2^Σg and their sum is below
n 2^Σt. If that range has at most 53 bits, no partial sum rounds and B = 0
(`exact_range3()`). This certifies zeros of integers and indicators.

**Derived cells.** Sums by fewer levels add the cells of a finer table if it
has fewer cells than a worker has rows. The cells take the place of rows in a table of the
same kind. The bound of the source covers any sum of its cells, and K
cells round the low parts K more times. Contrasts change signs exactly.

**Underflow.** A product of two factors loses at most u DBL_MIN, times one more factor
at most. If a value is outside 10⁻⁵⁰ to 10⁵⁰, or a weight outside
10⁻¹⁵⁰ to 10¹⁵⁰, every bound includes δ = n DBL_MIN m, where m is the largest
magnitude seen and at least 10⁵⁰. The squares of a norm underflow as
well. A column near 10⁻¹⁶⁵ has a computed norm of zero, but its products
with a column near 10¹⁵⁰ round like any others. So each norm also grows
by √δ (`widen_norms()`). The ranges of plain columns take a second pass over
the data. It is skipped if all norms are within 10⁻⁵⁰ to 10⁵⁰ and no cell is
in doubt: the loss is then far below B.

Independent checks compare the kernels with exact sums
([split.c](verification/split.c)) and whole products with fractions
([extremes.py](verification/extremes.py)).

### Assembly and repairs

For finite operands, a cell outside the structural support is exactly
zero. Each accepted value is stored with its transpose. A doubtful
cell is marked by NaN in the upper triangle. Repairs recompute marked
cells only, from the original operands. The first pass uses compensated
sums with a closer bound, and the second one exact arithmetic.

Two kinds of marks need no repair. Without cancellation the error of a sum
is relative to the sum itself, so a doubtful product of two columns of one
sign, with weights of one sign, keeps its estimate if no product can
underflow (`settle_signs()`). Splines have many such cells, where two
functions hardly overlap. A cell that met only zeros is also exact.
In compensated tables of levels by columns, `settle_blanks()` finds
these cells in one pass over the rows and marks them with a correction
of minus zero, which a sum cannot leave there. Grouped score strips
identify them directly from a zero sum of magnitudes.

Both passes of a repair visit the same
blocks as the initial evaluation. This keeps regenerated
weights in the same expression loops and tail positions under the
assumed common floating-point environment. Nonfinite operands still
require the ordinary evaluation order because multiplication by zero can yield NaN.

### Signed contrasts

With coefficients in {−1, 0, 1}, a contrast changes the sign of an
entry exactly or contributes zero. The mapped path requires finite
inputs. It can store one unrounded cell per level or pair of levels.
Each output gathers only its supporting cells. A negative sign changes
both H and L and preserves Q. For two columns with the same membership,
only levels in both supports contribute. Independent memberships use
the Cartesian product. In either case each observation contributes at
most once per output, so the same bound applies. Exact replay reads
the original columns. A general nonunit multiplier must round with its
entry before reduction and stays on the ordinary row path.

Prediction visits the nonzero coefficients of a level in column order
and uses the full column count in the bound below. Summing a level's
coefficients first can erase a small residual before scaling.

### Projections

The [column loop and dense BLAS projection](../../c/src/reduce.c) use
the common criteria and replay doubtful cells from the original
row and coefficient vector with `careful_projection`.

- For one vector, all rows of a block share one bound. With k terms
  it is `(k + 2) DBL_EPSILON M + k DBL_MIN`, where M = Σⱼ maxᵢ |xᵢⱼ| |bⱼ| over the
  rows of the block. The last term covers underflow in
  individual products. Signed contrasts use the full column count.
  For k positive this bound is at least `DBL_MIN`. The relative test
  implies the lower normal-range check, so `xtx_projection_accepted`
  needs only the relative and overflow comparisons in binary64.
- For several dense directions, the BLAS eligibility scan gives each
  column maximum. One long-double estimate per direction b,
  `M = Σⱼ maxᵢ |Xᵢⱼ| |bⱼ|`, covers every row. The allowance is
  `(p + 2) DBL_EPSILON M` for p columns. The input range checks keep
  nonzero products normal, so M = 0 proves every term is zero.
  For nonzero M the bound B exceeds `DBL_MIN` and is far smaller
  than one ulp at `DBL_MAX` under these range checks and `p ≤ INT_MAX`.
  All rows share the strict interval `fl(B / δ) < |z| < DBL_MAX`.
  Even if the lower cutoff rounds down, the next binary64 number
  exceeds the unrounded cutoff. Rounding up can cause an extra replay.
  Ineligible inputs can run through the row executor in bounded batches.

A conventional binary64 dot has at most k + 2 rounding steps per
contribution. Where this screen can accept, the factor of two between
epsilon and unit roundoff covers rounding of M and the denominator in γ.
The BLAS assumptions below apply here as well.

An explicit list of row entries uses compensated pairs with exact
replay. Selection retains every requested position. With three copies
of a column and coefficients 2⁶⁰, 1, −2⁶⁰, summing coefficients first
could lose the entire column. Ordinary exceptional replay also preserves
the selected order.

### One screen for a quadratic row

Let d count the positions visited, p for dense panels. Put `s = Σ |xᵢ|`
and `a = max |Vᵢⱼ|`. Every partial projection has absolute mass at most
`s a` and the sum of absolute triple products is at most `M = (s a) s`.
The code forms these scales in binary64 and requires both computed
products below `DBL_MAX / 16`. This leaves room for rounding along the
whole path. A zero row or zero V then gives zero. Otherwise apply
`xtx_projection_accepted` to the final scalar with

    B = (2d + 6) DBL_EPSILON M + 2d DBL_MIN (s + 1).

Under the BLAS assumptions below each contribution crosses at most
`2d + 2` roundings through both sums and products. The staged reference
has two. Comparing both to the real quadratic form and adding the errors
gives a relative-rounding contribution at most
`(γ(2d + 2) + γ(2)) M`. For `d ≤ INT_MAX` with 32-bit ints,
`(2d + 2) u < 5 × 10⁻⁷`. The leading allowance `(4d + 12) u M` thus
also covers using the rounded s twice in M and rounding the scale itself.

Under gradual underflow each product or FMA can add at most
`η = u DBL_MIN` of absolute rounding error beyond its relative charge.
Inner errors are multiplied by the corresponding `|xⱼ|` and sum to at
most `d η s` before further rounding. Outer products add at most `d η`.
Binary64 additions in the subnormal range are exact. Counting both
evaluations and subsequent rounding leaves less than `4d η (s + 1)`.
The much larger second allowance in B also covers underflow in forming
the two scale products, whose absolute errors contribute at most
`η (s + 1)` before propagation. For positive d it implies the normal-range
floor used by the projection screen.

### Assumptions about BLAS

The bound of a tile is **conditional on the BLAS implementation**. It assumes
ordinary binary64 dot products or fused multiply-adds with no more
rounding depth than a conventional sum within each call. A BLAS that
reduces precision, flushes subnormals or uses a different algorithm
needs a separate argument.

Tiles are what keeps repairs rare. For five million rows a single call
needs `|z| / M > (n + 2) / 2²⁵ ≈ 0.149`, and many pairs of independent centered
columns fail. With their tiles of some 270 rows the limit is 4 × 10⁻⁶. Cells below it,
such as the products of orthogonal polynomials, need a pass of their own. That
is the price of a relative error target at zero.

## Exact fallback

[`exact.c`](../../c/src/exact.c) contains no model or layout logic.
Finite binary64 numbers are integer multiples of 2⁻¹⁰⁷⁴, with magnitude
below 2¹⁰²⁴. A product of three is therefore a multiple of 2⁻³²²² with
magnitude below 2³⁰⁷². Reserve another width of a row count for the sum.
Two arrays of 32-bit limbs hold the positive and negative magnitudes.
Each product uses at most 159 significant bits.

Subtract the smaller magnitude from the larger, keep the leading 53
bits down to the subnormal spacing, then use the first discarded bit
and the remaining nonzero bits to round once. Bits at and above a
canceled leading word must never enter that decision. A sum smaller
than half a quantum can round to signed zero.

Only uncertain cells need exact storage. The executor reuses its row
decoder and dependency selection for these cells. It limits both the
index and accumulator space by processing wide results in strips.
The scratch allowance covers the reduction cells. Result arrays,
input panels and BLAS workspace have their own storage.

## Independent checks still required

Use hand-expanded matrices and integer or arbitrary-precision references.
Exercise ties at both ends of the exponent range, zero, signed weights,
mixed signs across worker boundaries, cancellation within a factor margin,
one overflowing cell beside a finite residual, sparse replay and execution
with different output subsets. Count the fraction of replayed cells as
well as elapsed time and peak memory. These checks must precede any
public performance or precision claim.
