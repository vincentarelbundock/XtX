# What sharing work buys in practice

This comparison covers the draft through `846d319e`. See the
[follow-up](CONSOLIDATION.md) for the current executor and fit measurements.

**Preparing an ordinary function saved time through convergence on the
dense logistic problem in both languages.** The improvement survives
counting the copy, compilation, solves and rejected line-search trials.
The largest single speedup came from fixing a slow path in ordinary
Python multiplication. The existing planner can still be a good choice
for a single fit.

## Dense fits against main

[Complete fit records](fit-comparison.tsv) compare a separate build of
main (`4f94fb5e`) with the experiment (`846d319e`). Each process used
the same benchmark code, simulated data and thread settings for its
language. Main has no prepared function. We timed its ordinary expression
and block, along with a plain matrix control. The experiment adds a
fourth arm using the prepared function.

Medians in milliseconds, 20,000 rows and 128 columns, eight measured
fits per method following a warm-up. Smaller is faster.

| Host | Threads | Main ordinary | Main block | Draft ordinary | Draft block | Draft prepared | Plain matrix on main / draft |
|---|---:|---:|---:|---:|---:|---:|---:|
| R | 1 | 207.81 | 128.86 | 122.35 | 139.41 | 91.84 | 156.09 / 179.37 |
| R | 4 | 111.65 | 83.44 | 61.65 | 75.28 | 51.10 | 90.19 / 112.44 |
| Python | 1 | 6,416.09 | 75.18 | 70.81 | 85.72 | 62.26 | 89.64 / 89.70 |
| Python | 4 | 2,289.18 | 47.28 | 36.61 | 41.57 | 33.71 | 38.90 / 42.50 |

R uses case weights and offsets, and its block calls the downstream
`xo_products()`. Python uses an unweighted objective. Compare methods
within a language. Every R fit took seven steps and 18 product calls,
every Python fit five steps and 14 calls. All rejected three trials.
The maximum coefficient difference from the corresponding dense
reference was below 5 × 10⁻¹⁷. The builds ran separately on a shared
machine, so the plain matrix controls give a useful indication of
run-to-run variation.

There are two distinct comparisons here.

* The draft's existing block took 8% longer in R and 14% longer in Python
  than the main block at one thread. A borrowed matrix still needs a
  range check on every call. We cannot assign the whole difference to
  that scan. The weighted calculation and timing conditions also changed.
* Ordinary Python uses `X.T @ (w[:, None] * X)`. Main treated the scaled
  design as a separate operand and used a much slower general kernel.
  The earlier [weighted comparison](WEIGHTED.md) shows why the enormous
  ratio is specific to this spelling and representation. A better
  estimate of the benefit of preparing the function on this draft is
  36.61 versus 33.71 ms at four threads.

## Where validation mattered

We preserved a build of the previous draft at `abd3f682` and reran the
same fits before and after introducing private dense ownership (`62814295`).
The prepared fit times on one thread dropped from 121.57 to 90.36 ms in
R and 84.75 to 62.60 ms in Python. The block controls moved by less
than one millisecond in both comparisons. The fit records include these
runs separately from the main comparison.

The same matrix contains 2,560,000 doubles. Each time we asked to score
a candidate coefficient vector, the old executor read an extra 20.48 MB
to check a matrix already validated at preparation. With the new owner,
we skip only that scan. The design is still copied once. For a raw
matrix, even a low-level call requesting prepared evaluation must check
the matrix. R also checks the payload again after deserialization.

[Output selection](selection.tsv) uses 16 alternating rounds with new
coefficients. Each cell shows the earlier and later median in milliseconds.

| Host | Threads | Value | Score | Hessian | All three |
|---|---:|---:|---:|---:|---:|
| R | 1 | 2.64 → 1.02 | 2.64 → 1.11 | 9.64 → 8.18 | 10.07 → 8.62 |
| R | 4 | 0.92 → 0.57 | 1.03 → 0.70 | 4.71 → 4.33 | 4.95 → 4.54 |
| Python | 1 | 2.64 → 0.74 | 2.59 → 0.76 | 10.12 → 8.63 | 10.59 → 8.97 |
| Python | 4 | 0.95 → 0.59 | 0.95 → 0.63 | 4.95 → 5.11 | 5.21 → 5.39 |

The largest proportional saving was on calls without a Hessian. Python's
four-thread Hessian timings went the other way. Each build ran in a
separate process. The snapshot and bind times in this file are single
cold observations repeated in every row. The fit comparisons above
are a better guide to setup costs.

## A reason to share the compiler

Both kinds of call now ask the same C builder for an operation on typed
operands. If the same operation already exists with those operands, in
that order, it is reused. This works before output selection, with no
statistical special cases. The builder distinguishes positive and negative
zero. It still rejects broadcasts that could turn a vector into a square.

We wrote a Poisson step twice. One version writes `exp(eta)` three times,
the other saves it in a variable. On 200,000 rows with one factor the
new prepared programs have the same work either way. These are warm
medians from [16 changing-parameter rounds](reuse.tsv), in milliseconds.

| Host | Threads | Earlier repeated | Earlier variable | Current repeated | Current variable |
|---|---:|---:|---:|---:|---:|
| R | 1 | 2.94 | 1.94 | 1.99 | 1.97 |
| R | 4 | 0.89 | 0.60 | 1.01 | 0.99 |
| Python | 1 | 3.35 | 2.34 | 2.35 | 2.36 |
| Python | 4 | 0.91 | 0.63 | 1.17 | 1.20 |

Compare the two spellings within each process. The four-thread controls
also slowed down between runs. Existing blocks showed little difference
between the spellings even in the earlier build. These results support
eliminating the need for a hand optimization in prepared functions. They
give no evidence that the change speeds up every existing block.

## Ordinary dense products

For unscaled dense designs, Python now hands the matrix to NumPy whole.
A view preserves the original dimensions without copying the values.
For one right-hand side in R the package checks finiteness in parallel
then calls BLAS on the original dimensions. Missing entries and
non-default `matprod` settings retain the R fallback. Partitioning the
multiplication as well changed a low bit in an adversarial cancellation
test, so we dropped that version. NumPy's whole transpose product can
round differently from XtX's previous sum of chunks.

[Vector measurements](vectors.tsv) compare `abd3f682` and `a1d372b4`.
Four-thread medians in milliseconds follow. There were 32 timed rounds
in alternating order. The raw BLAS control in R uses `matprod = "blas"`,
which skips R's default input checks.

| Host | Rows × columns | Prediction before → after | Transpose before → after |
|---|---:|---:|---:|
| R | 200,000 × 10 | 0.604 → 0.438 | 0.702 → 0.408 |
| R | 20,000 × 128 | 0.706 → 0.468 | 0.724 → 0.423 |
| R | 4,000 × 512 | 0.577 → 0.346 | 0.522 → 0.340 |
| Python | 200,000 × 10 | 0.168 → 0.126 | 0.147 → 0.116 |
| Python | 20,000 × 128 | 0.153 → 0.119 | 0.124 → 0.106 |
| Python | 4,000 × 512 | 0.092 → 0.075 | 0.077 → 0.067 |

The same review found an independent weighted-product issue. For one
column the scaled entries could overflow while each off-diagonal term
was representable. The exceptional terms were added first, potentially
overflowing before the ordinary term could cancel them. The affected
column now accumulates in row order within each panel. Both hosts check
the sequence 2^1023, −2^1023, 2^1023 and require exactly 2^1023. This
does not provide exact summation under arbitrary cancellation.

## Factor designs and limits

The [16 warm logistic comparisons](factor-check.tsv) use the draft's
block as the control. The prepared-to-block median ratios range from
0.669 to 1.016. Every case passed the 1.25 limit. At five million rows,
all eight ratios were within 3% of parity. Those timings exclude setup.

We also repeated the matched R fits on this build with four threads,
an existing design, weights, offsets and 17 alternating pairs after
warm-up. The block uses the downstream objective. Both arms use the same
arithmetic. They returned identical coefficients.

| Rows | Block total | Prepared total | Block setup | Prepared setup | Prepared wins |
|---|---:|---:|---:|---:|---:|
| [200,000](factor-fit-200k.tsv) | 42.36 | 23.15 | 0.41 | 3.30 | 16/17 |
| [5,000,000](factor-fit-5m.tsv) | 459.58 | 493.60 | 24.84 | 42.64 | 4/17 |

All times are medians in milliseconds. At five million rows the medians
after subtracting setup from each fit were 433.44 ms for the block and
425.42 ms prepared. Medians do not add. The extra ownership cost matters
and the warm advantage is small. The choice should remain explicit.

## Architectural assessment

At `846d319e` the draft has one numerical row executor and one builder for both
front ends. The R bridge no longer translates instructions into a second
format and back. The small change for sharing expressions applies to
both kinds of program. Each still has its own way to discover operations.
Only the block handles broader graphs and database work.

This round added 246 maintained production lines and removed 92. Across
the draft from `bcdb4323`, the counts are 1,581 and 200. These counts
include the host bindings and build changes and count the shared core
once. Dense ownership adds native lifetime handling in two languages.
The next maintenance test is whether the prepared representation can
replace an existing part of the planner while keeping the same numerical
and downstream coverage. The evidence supports keeping the draft open.

The standard R run returned 27,851 checks with no failures. Python
reported 3,348 passes, 349 skips and 85 warnings. The cross-language test
compared 532 entries at each thread count with a maximum scaled difference
below 2.4 × 10⁻¹⁵. A separate downstream check found no change in
optimization steps or rejected trials, with maximum scaled differences
below 3.2 × 10⁻¹⁴. The memory limit check, compiler checks, 150,000
random planner graphs and a local 44-case sanitizer check of dense panels
also passed.

## Reproduction

Follow the [build instructions](README.md#reproduction). Use one host
at a time with no other heavy work. Run these commands from the draft
with the desired build installed and verify the loaded package paths
printed to standard error. To measure main, install `4f94fb5e` separately,
point R and Python at that installation and append `--reference` to the
two fit commands. That option omits the unavailable prepared arm.
The other scripts are for experiment builds. Use separate output directories
for the loaded revisions. Only selection and reuse read `BUILD` directly.
The factor harness labels its rows with the checkout revision. Record
the installed build explicitly when it differs from the checkout.

```sh
ulimit -c 0
export R_LIBS="$PWD/.arch/lib" MALLOC_ARENA_MAX=2
export BUILD=846d319e  # set to the loaded build for each run
out=".arch/$BUILD"
mkdir -p "$out"
for t in 1 4; do
    export OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t BLIS_NUM_THREADS=$t
    Rscript notes/architecture/fit.R ../XtX.fit/R/objective.R --dense > "$out/fit-R-$t.tsv"
    python/.venv/bin/python notes/architecture/dense-fit.py > "$out/fit-py-$t.tsv"
    for test in vectors selection reuse; do
        Rscript "notes/architecture/$test.R" > "$out/$test-R-$t.tsv"
        python/.venv/bin/python "notes/architecture/$test.py" > "$out/$test-py-$t.tsv"
    done
done
for n in 200000 5000000; do
    Rscript notes/architecture/fit.R ../XtX.fit/R/objective.R --time "$n" matched > "$out/match-$n.tsv"
done
METHODS="block prepared" OUTPUTS=full bash notes/architecture/bench.sh f fg f5 fg5 > "$out/factors.tsv"
```

The earlier build for the three focused comparisons is `abd3f682`.
The later builds are `62814295` for output selection, `a1d372b4` for
vectors, and `846d319e` for repeated expressions. Use those revisions
as the build labels when reproducing the individual measurements.
