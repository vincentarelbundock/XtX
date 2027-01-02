# Screen dense sums and scores before compensating

**Prototype next for direct, contiguous, finite columns with one response.**
The [probe](screen.c) times the four-lane `xtx_dot_block` at `4f8a233b`
against a fixed-tree reduction of the sum and absolute mass, followed by
the same compensated kernel on refusal. Both retry with the core exact
accumulator if compensation fails.

[Measured times](results.tsv) are ns per row for one 200,000-row column.
Positive and zero-mean random inputs passed in all 16 samples per operation.
On those fixtures screening took 0.11 ns for sums and 0.20–0.23 ns for scores,
versus 0.39–0.45 and 0.59–0.67. Alternating 1 + 2⁻⁵⁰ and −1 forced every
retry and cost 29–36% extra. A fitted gradient approaching zero is a
likely adverse case. Measure entire fits, refusal rates and cold-cache
traffic before integration. Streaming prepared calls may lack cheap replay.

## Why a conservative screen should work

Assume finite binary64 inputs, round-to-nearest, gradual underflow, no
reassociation or contraction, and 1 through 2³¹−1 terms. A path encounters
one multiplication at most, 64 lane additions, seven horizontal additions,
22 tree merges and at most 23 final additions. Thus depth is below 128.
An overflowing intermediate makes either the mass or result nonfinite,
forcing refusal. For finite intermediates use a local relative error at
most u = 2⁻⁵³ plus absolute DBL_MIN. There are fewer than 4n potentially inexact operations
per tree (adding zero is exact). With A the exact absolute
mass, the error in either tree is bounded by
`((1+u)^128−1) A + 4n (1+u)^128 DBL_MIN`, below
`256u A + 5n DBL_MIN`. Substituting the computed mass M via
`A ≤ (M + 5n DBL_MIN)/(1−256u)` leaves ample slack in the implemented
`512 DBL_EPSILON M + 16n DBL_MIN`, including rounding of the bound
(the additive floor is normal). The existing acceptance gate additionally
checks relative accuracy and range. This argument needs review before
shipping. The shortcut can change low bits relative to compensation.
Keep the tree fixed across requested output sets. Revisit depth for
parallel merges. Retain all host handling of nonfinite operands.

## Reproduce

From the repository root, set DIR to this directory. On this AMD Ryzen AI 7
PRO 450, GCC 15.2, CPU 3, one process on a shared laptop, the probe averaged
two batches of 48 calls per method in opposite order on the last sample.
No allocation, dispatch through either host, or data generation is timed.
It checks against the core exact accumulator for all 96 large samples,
prefixes of lengths 1–2,000, pairs around the threshold, intermediate
overflow and underflow. This is a smoke test using a shared oracle.

```sh
taskset -c 3 cc -O3 -march=native -fopenmp -ffp-contract=off \
  -DXTX_NO_CONTRACTION=1 -ffunction-sections -fdata-sections \
  -Ic/include -Ic/src "$DIR/screen.c" c/src/exact.c \
  -Wl,--gc-sections -lm -o /tmp/screen
taskset -c 3 /tmp/screen
```
