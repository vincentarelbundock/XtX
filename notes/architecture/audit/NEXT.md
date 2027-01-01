# Five places to simplify row algebra

## Implementation status

The architecture branch now implements the five changes below. Read
[the current walkthrough](../PLANNER.md) for the execution path. The
measurements here describe earlier experiments on `1086f9fa`. The
implementation since `f63ca050` received static review through RoboRev.
It has no new build, test or benchmark results.

| Change | Where the decision lives |
| --- | --- |
| Equal reductions share one result | `c/src/plan.c` checks the ordered design references and weight instruction. Both hosts map public names to the resulting slots, including grouped products. |
| Terms share factor structure | `c/src/reduce.c` shares a decoder for equal code buffers and level maps. It stores the contributing diagonal of an interaction, budgets optional aliases and reserves space for a wide retry in row order. |
| Full weighted products share one kernel choice | `route_product()` in `c/src/reduce.c` handles ordinary primitives and prepared functions. Both bindings distinguish a completed overflow from a decline. Selected or grouped views and combinations still have host adapters. |
| Output selection precedes conversion | `xtx_row_dependencies()` marks live inputs. Local bindings skip dormant buffers. DuckDB keeps row-source checks while omitting unused projections. |
| Borrow for a call or own for reuse | `r/R/storage.R` and `python/src/XtX/_storage.py` capture retained inputs. R copies exposed numerical columns for each independent capture. Bind several functions to one `design_own()` handle to share the checked payload. |

The changes also adapt the interaction QR fixes from `6c55aea6`, the
R binding and product argument fixes from `75f9de62`, and the affinity
fix from `b5099fb1`. Static review identified additional risks in shifted
zero columns, exceptional scales and contrast ownership. The saved QR
example below remains a verification case.

## Evidence from the earlier probes

These figures describe isolated changes on one machine. See the
[original measurements](../study/branch-comparison.md) and
[execution inventory](REMAINING.md) for that revision.

## 1. Share reductions after compilation

Two R spellings of the same operation expose the problem.

```r
function(X, w) list(a = crossprod(X, X * w), b = crossprod(X, w * X))
```

R and Python each compiled this to two records with identical axes and
weight instruction. I simulated a compiler returning one physical slot
under both names in Python. On a prebound 20,000 × 128 matrix with four
threads, the median for requesting both fell from **5.09 to 2.62 ms**
over 16 alternating calls per variant. Both orders and the second name
alone matched exactly. Both returned arrays remained independently
writable. For a two-column DuckDB design the result went from **eight
columns to four**. Both versions generated one statement. Width alone
does not establish how many aggregates DuckDB physically evaluates.

In C, assign a slot for each distinct ordered pair of designs and weight
instruction after rank checks. Return the source-to-slot mapping to both
bindings. Retain syntax sharing in the readers to bound graph size. Do
not reorder floating-point operations or inspect the data for equality.
Most fits request distinct quantities and will see little benefit here.
[Compiler change and alias checks](reduction-identity.md)

## 2. Represent repeated factor partitions once

For `~ x * f`, an indicator for one level and a slope for another level
have disjoint support. In the 64-level case the current layout reserves
4,032 cells for that pair of terms. Only 63 can receive values. The
extra cost comes from reserving, clearing and merging empty cells.
There are already only a few updates per row.

I changed just the addressing for an indicator and slope sharing the
same codes, level count, adjustment and proven simple mapping. For 64
levels this takes the full per-worker Gram from 4,287 cells to 381,
including space for a wide retry. The output is still a dense matrix.
No changes to the compensation or range checks were needed.

Median ordinary Python weighted Gram for 100,000 rows, current → probe.
Times are in ms. Peak extra heap is in decimal MB on the calling thread.

| Columns | One thread | Four threads | Four-thread peak |
| ---: | ---: | ---: | ---: |
| 128 | 1.39 → 1.30 | 0.503 → 0.416 | 0.701 → 0.198 |
| 512 | 4.20 → 2.24 | 4.84 → 2.39 | 10.59 → 2.30 |
| 1,024 | 9.08 → 4.66 | 16.63 → 4.99 | 42.14 → 8.78 |

At each thread budget the two builds ran in opposite orders, 15 warm
calls per process, two processes per build. A separate invocation measured
memory. Both orders favored the probe at the two larger widths. At 128
columns the four-thread process medians ranged from 0.37 to 1.06 ms.
Treat the small-case timing as inconclusive. The larger designs did not
meet the existing intercept partition rule at four threads. Their gains
come from compacting the ordinary interaction rectangle.

For each width and thread setting, byte digests matched across builds for
ordinary Grams, prepared Grams with and without a score, and the score.
Weights included positive, signed, cancellation and extreme cases. A
separately materialized dense reference checked positive weights at 128
columns. These probes do not establish general safety. A production
change needs an explicit retry layout, stable worker selection, tests for
rectangular operands, reversed term order, unrelated codes, contrasts and
all supported platforms. Next share decoding, then try sharing identical
sums within one output. **192 cells** is a derived target with moment
sharing. It was not measured.
[Partition design](factor-partitions.md) · [Probe diff](../study/partition.diff) ·
[360 calls](../study/results/partition.tsv)

## 3. Assign local product selection to C in stages

Tracing signed weighted products showed exactly where the paths diverge.
On `~ x * f` ordinary and prepared calls entered the row executor in both
languages. On `~ x + z` R used it twice. Python called `_core.gram` for the
ordinary product and `_core.tile_expr` for the prepared one. The resulting
matrices agreed within 1e-11 absolute error on these fixtures.

Start with full, plain weighted products. Let one C decision choose
the algorithm, scratch space and retry policy. Keep host validation,
names, missing-value handling and overflow reporting separate. Remove a
host choice only after its previous cases have equivalent coverage.
Selections, combinations and grouped products need richer descriptors.
Deleting those fallbacks today would lose functionality.
[Route and deletion map](product-routing.md)

## 4. Apply selection before moving inputs

In a sum-only request the weight vector belonged exclusively to an
unrequested Gram. R expanded a compact million-element integer sequence.
Python copied **8,000,000 bytes** from a strided float32 vector. With the
unused vector already contiguous float64 the request took 0.375 ms.
With conversion it took 0.697 ms. The Python DuckDB adapter still called
the design-column renderer even though the query returned just one sum.
We measured host work here. We did not count database scans.

Expose the existing C dependency walk after named results and grouped
products resolve to physical slots. Omit dormant conversions and
projections. Preserve declared shapes, source membership checks, filters
and the full program's block boundaries. This avoids copying data without
making row order or numerical checks depend on the requested outputs.
[Selection and SQL tests](output-dependencies.md)

## 5. Give each buffer one lifetime

Borrowed data must remain stable during the call. Own all values that
later calls need to see unchanged. This rule applies to a scale vector
and to each parent of a combination. A second `design_own()` wrapper is
unnecessary for ordinary model-frame columns that XtX already owns.

A fresh R bind of a borrowed 100,000 × 128 matrix took 23.6 ms. Explicit
ownership cost 25.2 ms once. Two different compiled functions then bound
in 0.128 and 0.035 ms. Python's respective figures were 10.6, 10.0,
0.023 and 0.005 ms. When existing private storage is already warm,
explicit isolation can cost more than simply binding the design.

**Reproduction on the earlier build.** An external native write to a borrowed R
matrix can invalidate an existing QR. With one thread I used
`M <- cbind(rep(1, 6), seq_len(6))`, `D <- design_matrix(~0 + M, list(M=M))`,
`Q <- qr(D)` and `y <- c(1,3,4,6,8,11)`. Adding five to the first entry in
place through native code changed `qr.coef(Q,y)` from (−1.2, 1.9143) to
(3.1333, 0.9143). A fresh QR gave (−0.1362, 1.6763). A prepared sum on
an explicit snapshot stayed at 27. Ordinary R replacement copies the
matrix and does not reproduce this external mutation. Freeze borrowed
rows before factoring and centering, then review row-backed operators.
[Storage contracts and tests](two-lifetimes.md)

## Reproduction

Use [the archive instructions](../study/branch-comparison.md#accuracy-and-reproduction).
Run the [R](../study/selection.R) and [Python](../study/selection.py)
probes against the archived build with four matched threads and the same
affinity. The result-slot control edits a temporary Python program object.
The scripts inspect internal records specific to this revision.

For a second local Python archive, apply [the experimental diff](../study/partition.diff)
to the archive's `c/src/tiles.c` at `1086f9fa`, synchronize its copy in
`python/src/XtX/core` and rebuild the extension with the same flags.
Keep the production checkout unchanged. The [driver](../study/partition.py)
expects the original and probe build directory names under `.arch/study`.
Set `XTX_JEMALLOC` as in the [memory protocol](../../../website/benchmarks/profile/README.md#memory)
and run from the repository root.

```sh
ulimit -c 0
python/.venv/bin/python notes/architecture/study/partition.py lab14b layout14
```
