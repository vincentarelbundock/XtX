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

Dense scores use compensated column sums, with a separate accumulator
per group when grouped. Indicator columns can add a response directly
to its level. A dense matrix of responses can instead use a checked
rectangular product. Uncertain cells can replay the original terms.

For a grouped dense transpose with direct inputs, a worker can own
whole columns and reuse one table of G cells. This avoids merging
copies of the full table. With few columns the row split can leave
less work on the busiest worker. For n rows, p columns and R row
workers, count `ceil(n/R) p` updates and `(R - 1) G p` merges. For
C column workers count `ceil(p/C) n` updates. Use the row split when
its table fits and its count is lower. Computed weights stay in the
row program. Both schedules use the same accumulator. A failed
screen in the column pass hands the reduction to the general row
program for the usual checks and replay.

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

[Contiguous blocks](../../c/src/reduce.c) select the number of operands
before the SIMD loop. Separate four-element arrays hold H, L and Q.
Lane k receives terms k, k + 4, … including any tail term. Lanes merge
in order 0 through 3. Indexed and grouped updates use the same arithmetic
on their destination cells. On x86-64 with glibc and GCC 8 or later the
code requests FMA and baseline versions of the block and column loops.
The [R](../../r/configure) and [Python](../../python/meson.build) builds
disable automatic contraction when supported. Otherwise
`xtx_rounded_product` stores the product as a volatile double before
forming the residual. The argument above requires a correctly rounded
`fma` on every path, including library implementations.

The same merge combines contributions, lanes, blocks, workers and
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

For an ungrouped weighted Gram, two direct numeric columns of a
validated mapped design can contribute a whole block as one leaf.
The structural range check bounds each nonzero coordinate between
10⁻⁵⁰ and 10⁵⁰ in magnitude. Multiplying the coordinates first gives
a normal result or an exact zero. Only the final multiplication by
the weight can underflow. This argument is specific to these columns.

For m ≤ 8192 rows and L = 4 lanes, let d = ceil(m/L) + L + 2.
Each term sees two products, at most ceil(m/L) − 1 lane additions
and at most L − 1 additions combining lanes. Let A be the exact sum
of absolute products and M the same lane sum of absolute rounded
products. With s = DBL_MIN and finite intermediates,

    |H − t| ≤ du/(1−du) A + 2 m u s
    M ≥ (1−du) A − m u s.

The absolute terms cover final product underflow. Subnormal additions
are exact. For M > 0 use the leaf (H, 0, Q) with
Q = fl(0.5 d M + m s / DBL_EPSILON). Since du < 10⁻¹¹, allowing for
rounding in Q gives Q ≥ 0.499 d A + 0.99 m s / DBL_EPSILON.
Thus |H − t| ≤ 2.01 u Q. A nonfinite state requires exact replay.
If M vanishes, the original per-term calculation distinguishes true
zeros from underflow. This leaf uses the same merge rule as above.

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

### Mapped product assembly

For finite operands, a cell outside the structural support is exactly
zero. Clear the dense Gram once and check each merged value as it is
written, including intercept margins. Store finite symmetric pairs
together. A doubtful pair needs only an upper-triangle mark. The bounded replay
pass finds these marks and recomputes them from the original operands.
Replay visits the same worker intervals and block boundaries as the
initial evaluation, including short final blocks. This keeps regenerated
weights in the same expression loops and tail positions under the
assumed common floating-point environment. When no gathered panel
exists, mapped Gram or score repair decodes and checks one sparse row at a time
after evaluating the weights. Its row buffers need O(p) space.
Copy each repaired value to its transpose in the same group. Every
other pair has already been checked, so no additional scan or full
mirror is needed. Nonfinite operands still require the ordinary
evaluation order because multiplication by zero can yield NaN.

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
row and coefficient vector with `exact_projection`.

- For dense or mapped rows the loop sums absolute rounded contributions
  M alongside each answer. With k terms it allows
  `(k + 2) DBL_EPSILON M + k DBL_MIN`. The last term covers underflow
  in individual products. Signed contrasts use the full column count.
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

### Dense contractions

An unweighted rectangle uses `M = n max |xᵢ| max |yᵢ|` from the range
scans. For a Gram, Cauchy–Schwarz gives a tighter scale

    Σ |wᵢ xᵢ yᵢ| ≤ M = √(Σ |wᵢ| xᵢ²) √(Σ |wᵢ| yᵢ²).

With all weights nonnegative or all nonpositive the absolute diagonal
estimates each squared norm. With mixed signs the diagonal can cancel.
Instead, `mixed_square_bound` computes a binary64 sum T of
`abs((wᵢ xᵢ) xᵢ)` to bound S = Σ |wᵢ| xᵢ². This changes only the
screening bound. Repairs still read the original operands.

Let u = 2⁻⁵³ and m = DBL_MIN. Assume gradual underflow, rounding to
nearest and the indicated multiplication order. If the first product
underflows and wᵢ ≠ 0, then |xᵢ| < 2⁵² since |wᵢ| ≥ 2⁻¹⁰⁷⁴. Its
absolute rounding error of at most um therefore contributes at most
m/2 after scaling by xᵢ. The second multiplication can add at most
um in underflow error. Normal products incur relative error at most u.
Each term is thus at least (1−u)² |wᵢ| xᵢ² − m. Subnormal additions
are exact and any reduction tree has at most n−1 nontrivial additions
above each term. Consequently T ≥ (1−u)ⁿ⁺¹ S − nm.

For finite T ≥ nm and positive d = 1−2(n+2)u, use (T+2nm)/d.
In this range d and 2nm are exact. Allow one rounding each for
addition and division and two factors for squaring the rounded square
root. At binary64 precision or better the returned norm N satisfies

    N² ≥ (1−u)ⁿ⁺⁵ S / d ≥ S

by Bernoulli’s inequality since n+5 ≤ 2(n+2). An infinite bound
cannot certify a cell. For unsupported evaluation precision, d ≤ 0,
tiny or nonfinite T, or a uniform-sign weighted diagonal below nm in
magnitude, reconstruct the norm from absolute weights and original
entries in long double. A nonzero contribution below `LDBL_MIN`
invalidates that reconstruction, preventing a false zero from skipping
replay.

The estimate uses the maximum number of rounding steps along any
contribution's path. For a single dense product allow n + 2. In a
row-tiled Gram or rectangular product each partial sum starts from
zero (`beta = 0` in DSYRK or DGEMM). Even a column that loses range
during packing is recomputed from its original operands into a fresh
tile sum. For m rows per tile
and b nonempty tiles, allow m + 2 steps within a tile and at most b − 1
more for combining them. This counts both worker-local and final merges,
since adding a first tile to zero is exact. Updating the same accumulator
with `beta = 1` would not establish that bound. Multiply the depth by
`DBL_EPSILON M`. Weighted products add `n DBL_MIN` for possible underflow. Unweighted
BLAS products rely on range checks before multiplication.

For a weighted Gram with 20,000 rows and 128 columns, m = 500 and b = 40.
The longest path uses at most 541 rounding steps. For a 20,000-row
rectangle with 512 × 8 outputs, the same panel budget permits 126 rows
at a time across both inputs. The 159 partial sums give at most 286
rounding steps in place of 20,002. When a fresh partial result would
exceed the BLAS panel budget, the rectangular product retains the full
length estimate. For an unweighted Gram, each tile spans at least as
many rows as columns unless the last tile is shorter. Extra worker
sums and partials must fit the reduction budget. When even one partial
would exceed it, use a single DSYRK with the full length estimate.

The numeric columns of a formula reach the same tiles without a dense
matrix. Each worker packs one tile of rows, in which a product such as
`x:y` is rounded as in the dense matrix, and the same bounds, checks and
repairs follow. Designs with products of variables use this path for
Gram and cross products and for several directions of a projection. Plain
columns use it for a Gram of eight or more columns, and otherwise stay in
the compensated column loop. Beside factors, that loop computes the
products a block at a time.

This bound is **conditional on the BLAS implementation**. It assumes
ordinary binary64 dot products or fused multiply-adds with no more
rounding depth than a conventional sum within each call. A BLAS that
reduces precision, flushes subnormals or uses a different algorithm
needs a separate argument.

For five million rows a single untiled BLAS call needs
`|z| / M > (n + 2) / 2^25 ≈ 0.149` for an unweighted product.
Many pairs of independent centered columns fail this check.
Such pairs are recomputed with compensation. For two factors the new
check depends on the accumulated low parts. It can certify a small
score near a stationary point even when the individual terms are large.
A zero with unresolved error still needs exact replay. Actual replay
rates and elapsed time require measurement.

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
