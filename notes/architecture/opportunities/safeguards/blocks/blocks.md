# Block bounds for a dense score

**Prototype 128-row blocks with eight lanes for ordinary ungrouped dense
scores.** This is a candidate for timing. The probe measures acceptance
only. It leaves the existing compensated and exact paths as fallbacks on
the original operands. Start with one- or two-factor terms. The argument
below would be unsafe for a triple whose first multiplication underflows
and whose final weight magnifies that loss.

## A sufficient screen

For a sum of n binary64 inputs, or a dot of n binary64 pairs, form the
rounded products p and reduce p and |p| in parallel to z and A. Use a
fixed tree with at most D additions on each path. For blocks of B rows,
eight lanes, and a balanced merge of blocks, take

    D = ceil(B/8) + 3 + ceil(log2(ceil(n/B)))
    bound = (D+1) DBL_EPSILON A + 2 n DBL_MIN

For nonempty input, accept via the existing xtx_dot_accepted(z,bound).
Decline if the arithmetic environment is unsuitable, a result or bound
is nonfinite, or (D+1)u exceeds 1/16, with u = 2⁻⁵³. Use binary64
round-to-nearest, gradual underflow and separately rounded products.
Prevent compiler reassociation and FMA contraction. Handle exceptional
inputs through the original path. Only normal answers can pass here.

Let S be the exact sum of the rounded absolute products. The first
rounding costs at most u S + n DBL_MIN, including nonzero pairs that
round to zero. Binary64 additions in the subnormal range are exact under
gradual underflow. The tree costs at most γ(D) S with γ(D) = Du/(1−Du).
The nonnegative tree gives A ≥ (1−Du) S. Thus

    |z−t| ≤ (γ(D)+u) A/(1−Du) + n DBL_MIN
          ≤ (16/15)² (D+1)u A + n DBL_MIN.

The proposed bound doubles both coefficients before rounding. The
2 n DBL_MIN term is normal and covers rounding of a subnormal first
term. Normal multiplication, conversion of n and final addition round
by at most u each, well inside this margin. A nonfinite intermediate
cannot become a finite sum on either tree under these semantics.
A failed screen must restart from original input, never the block
subtotals. A serial fold over blocks or a different combination of
thread partials needs its own depth bound.

## Results

Accepted scores out of 256 per column, each with 32,768 terms. Inputs
are deterministic signed 32-bit integers, so individual products can
round in binary64. Positive uses absolute inputs. Near zero corrects
the last two terms to force a residual cycling through powers of two
from 2⁴⁰ through 2⁶³ against absolute mass around 2⁷⁵. Zero and unit
force exact totals of 0 and 1. The probe checks every bound and every
accepted relative error against an integer reference. All 6,400 cases
passed. These fixtures do not exercise the floating-point range limits.

| Block | Depth | Positive | Random | Near zero | Zero | Unit |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 17 | 256 | 256 | 91 | 0 | 0 |
| 128 | 27 | 256 | 256 | 91 | 0 | 0 |
| 512 | 73 | 256 | 256 | 70 | 0 | 0 |
| 2048 | 263 | 256 | 256 | 50 | 0 | 0 |
| 32768 | 4099 | 256 | 252 | 12 | 0 | 0 |

Block 128 matched 32 here with one quarter as many partials.
A frequent near-zero score at solver convergence may pay for both
passes. Measure full fits, particularly late iterations. Keep the
same path and merge order for each result irrespective of other
requested outputs. This may change low bits versus 4f8a233b.

From the repository root, with GCC supporting 128-bit integers, set
the source path to this directory's blocks.c and run

```sh
gcc -O3 -fno-fast-math -ffp-contract=off -Ic/include "$source" -lm -o /tmp/xtx-block-probe
/tmp/xtx-block-probe
```
