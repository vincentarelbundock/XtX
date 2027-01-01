# Accuracy of local sums of products

The unit of the accuracy contract is **one output cell**. Let

    t = Σᵢ wᵢ xᵢ yᵢ

be the exact real sum for the finite binary64 values supplied to this
operation. Either factor, or the weight, can be one. A group limits
the rows in the sum. A projection takes its sum over columns. An
implicit zero must have the same meaning as an explicitly stored zero.

The working target is relative error at most `sqrt(DBL_EPSILON)`
(2⁻²⁶, about 1.49 × 10⁻⁸) for normal results. This extends the existing
target for projections to other local reductions. The fallback rounds
to nearest, ties to even. At zero and in the subnormal range its absolute
error is at most half a binary64 quantum (2⁻¹⁰⁷⁵). A true zero returns zero.
An overflowing cell is rounded at the binary64 boundary.

This is a design target under the assumptions below. It still needs
independent runtime checks across compilers, BLAS libraries and platforms.
It is **not a package-wide accuracy guarantee**.

## Scope

- [The local executor](../../c/src/reduce.c) treats the actual design
  entries and row expressions as inputs. Rounding in an interaction,
  a link function or a previous operation has already happened.
- A sufficient bound certifies a fast answer. A result too close to
  zero, the normal range boundary or overflow goes to exact arithmetic.
  A structural zero can bypass replay when all operands are finite and
  support proves that no term contributes.
- Ordinary arithmetic with a missing or infinite operand goes back to
  the host's exceptional arithmetic. An ordinary result may contain
  infinity from final rounding alongside accurately computed finite cells.
  Prepared calls require finite active inputs, intermediates and outputs.
  Unrequested expressions are inactive.
- SQL, QR, quadratic forms, user callbacks, selected columns and
  combinations with multiple scales have additional arithmetic outside
  this boundary. A well-conditioned dot product also says little about
  the conditioning of an entire regression.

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

A size-independent example is `2^60 + 1 − 2^60 + 4096`. The answer
4096 is much larger than zero but still wrong by one. A check designed
only to detect complete cancellation can miss it.

## Where the estimates come from

Assume round-to-nearest arithmetic, gradual underflow, and no unsafe
reassociation or contraction of the compensation steps. Write
`u = LDBL_EPSILON/2` for the unit roundoff of the accumulator, and
`γ(k) = k u / (1 − k u)` when k u < 1. The usual product of k rounding
factors differs from one by at most γ(k). This follows by bounding it
between (1 − u)ᵏ and (1 + u)ᵏ. For binary64 use `u = DBL_EPSILON/2`.

### Compensated row reduction

Each worker holds the sum, its correction and the sum of absolute
rounded contributions. Margins and worker merges combine these before
conversion to double. On a platform with limited exponent range, losing
range in either multiplication marks the destination for exact replay.

Let A be the sum of absolute rounded terms and M its computed version.
Let r = n u. When r ≥ 1/4 the fast estimate declines. Otherwise

1. Each term has at most two multiplication roundings. Their error
   relative to the rounded terms is bounded by 3u A.
2. In Neumaier addition the larger operand leads the error recovery.
   The computed residual is the exact error of the rounded sum. The
   sum of absolute residuals is bounded by γ(n) A. Summing those
   residuals incurs at most γ(n)² A of error.
3. The absolute sum of the worker sums and corrections is at most
   (1 + γ(n))² A. A merge sees at most 2n nonzero contributions,
   including both parts of each occupied level. Each original row
   contributes to at most one level of a given margin. The additional
   error is at most γ(2n)² (1 + γ(n))² A.
4. A contribution to the absolute scale passes through at most n
   worker additions and n merge additions. Thus A ≤ M/(1 − r)².
   Combining the two bounds, the coefficient of r² M is at most
   ((4/3)² + 4² (4/3)²) (4/3)² < 54. The multiplication coefficient
   is at most 3 (4/3)² < 6.

The code allows (8u + 64r²) M for these sources, and an additional
binary64 epsilon times the reported magnitude for the final conversion.
The slack covers the last compensated addition and rounding in the
estimate. The same check applies to an ordinary score and a prepared
one. None of these estimates needs the number of distinct factor pairs.

### Projections and dense products

For a projection the column loop tracks the absolute contributions
alongside each answer. With k terms the estimate is
`(k + 2) DBL_EPSILON M + k DBL_MIN`. The last term covers the possible
sum of individually underflowing products. A conventional binary64 dot
has at most k + 2 rounding steps on each contribution. In the region
where this check can accept an answer the factor of two between epsilon
and unit roundoff covers the rounding of the scale and the denominator
in γ. A zero estimate from unknown inputs cannot certify a zero result.

For a dense contraction the scale comes from Cauchy–Schwarz,

    Σ |wᵢ xᵢ yᵢ| ≤ √(Σ |wᵢ| xᵢ²) √(Σ |wᵢ| yᵢ²).

An unweighted rectangle can use √n max |xᵢ| for each column. A positive
weighted diagonal can supply the squared norm. Signed weights require
absolute weights in the norm computation. Recompute a tiny diagonal
before treating it as proof of zero. A scaled column that would overflow
or enter the subnormal range during packing cannot use the ordinary
binary64 scaling shortcut.

This bound is **conditional on the BLAS implementation**. It assumes
ordinary binary64 dot products or fused multiply-adds with no more
rounding depth than a conventional sum, including accumulation across
tiles. It allows the same first-order scale as the projection and
includes a tiny absolute allowance for weighted products. A BLAS that
reduces precision, flushes subnormals or uses a different algorithm
needs a separate argument. XtX cannot infer such a proof from a BLAS
function name. Checking accumulated error in this way can be costly
for long, nearly orthogonal columns.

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
