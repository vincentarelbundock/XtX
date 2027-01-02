# Integrated safeguards in R and Python

**Keep exact counts. Leave the dense screen experimental.** Both builds
use the same baseline `9962a250`, which includes the mapped assembly change.
The [earlier probes](../README.md) timed individual loops. These timings
include calls through the packages on preconstructed designs.

## Exact counts

[Measured medians](counts.txt) on 200,000 rows, in milliseconds. Each
entry shows baseline → count implementation (`ab162722`). The first
design has an intercept and one 100-level factor. The second adds a
30-level factor. Both use treatment coding.

| Host | Threads | One factor sums | One factor Gram | Two factor sums | Two factor Gram |
|---|---:|---:|---:|---:|---:|
| Python | 1 | 0.272 → 0.117 | 0.274 → 0.118 | 0.555 → 0.305 | 0.590 → 0.346 |
| R | 1 | 0.462 → 0.260 | 0.462 → 0.267 | 0.888 → 0.492 | 0.919 → 0.601 |
| Python | 4 | 0.142 → 0.060 | 0.125 → 0.058 | 0.216 → 0.123 | 0.351 → 0.257 |
| R | 4 | 0.250 → 0.203 | 0.233 → 0.136 | 0.375 → 0.237 | 0.550 → 0.432 |

The unit condition is selected per moment. The compiler can specialize
the same index traversal for counts and weighted updates. The R build
without forced inlining emitted a separate helper outside the FMA
variants. Keeping the traversal inline preserves the target-specific
arithmetic and moves the choice out of the hot loop. Weighted controls
varied. The largest loss was 4.7% for the one-thread R weighted Gram
with two factors. Only implicit unit contributions qualify for counting.
See the [integer argument](../../../ARITHMETIC.md#scores-and-gram-diagonals).

The focused selection passed 48 Python tests and 390 R checks, including
exact grouped sums and crossed counts. At one and four threads the
[shared oracle](../../../verification/oracle.py) reported 3,862 cells per
language and thread count, 2,834 exact checks and maximum relative error
7.78e-16 or less. Across [32 timed fits](fits.py), the two builds agreed
on printed coefficients, loss and trial path within each host, factor
count and mode. These weighted ordinary and prepared fits are controls.
They do not establish faster model fitting.

## Dense first pass

[Experimental patch](screen.patch) and [timings](screen.txt). The patch
also restores the initial count helper without forced inlining to match
the timed prototype. Compare only the dense rows here. On 32 random
integer columns with one thread, Python sums fell from 4.03 to 1.28 ms,
scores from 5.46 to 1.90 ms. R sums fell from 5.47 to 4.49 ms and scores
from 6.76 to 4.84 ms. At four threads R sums rose 4%. On paired opposite
rows, four-thread R sums rose 45% and scores rose 39%. Column scheduling
and memory traversal also changed. Even when every column needed a
second pass Python sometimes ran faster.

Only ordinary direct ungrouped columns enter the screen. Each 128-row
block uses eight lanes and a serial horizontal sum. An online binary
merge adds at most 24 carries and 25 final additions for n ≤ 2³¹−1.
That bounds addition depth by 72. The prototype uses 128 times binary64
epsilon times the computed absolute mass plus 2 n DBL_MIN, with the
[block argument](../blocks/blocks.md) and original acceptance test.
An uncertain result takes a compensated pass over the original operands.
Any remaining uncertain column sends the call through the existing
ordinary route. This can change low bits of well-conditioned answers.
The prototype passed [288 additional rational comparisons](range.py)
and the shared oracle. It still needs independent numerical review and
more consistent performance before integration.

## Reproduction

Linux on a shared Ryzen AI 7 PRO 450, GCC 15.2, BLAS limited to one.
CPU 2 for single-thread calls and CPUs 1,2,3,6 for four-thread calls.
Treat small differences cautiously, especially with mixed core speeds.
Each package process warmed each operation once and checked every
repeat against its first result. Two process rounds reversed build
order. Each median pools 26 calls. Host fixtures use separate seeds
and generators. Compare builds within each host.

Use a fresh checkout containing this study, the [verification
dependencies](../../../verification/README.md) and empty study build
directories. Run from the root.

```bash
d=notes/architecture/opportunities/safeguards/integrated
bash notes/architecture/study/build.sh 9962a250 base
bash notes/architecture/study/build.sh ab162722 inline
bash "$d/run.sh" base inline | python3 "$d/report.py" inline
taskset -c 2 python/.venv/bin/python "$d/fits.py"
```

For the experimental comparison, in a disposable checkout of this study
apply the patch, run `make sync` and commit the three copies locally.
Build that revision as `screen` with the same build script. Substitute
`screen` for `inline` in the timing command. Run the range check with
`PYTHONPATH="$PWD/.arch/study/screen/src/python/src" python/.venv/bin/python "$d/range.py"`.
