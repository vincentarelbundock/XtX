# Independent matrix references

[The R script](reference.R) and [the Python script](reference.py) build
the same data independently. Run from the repository root with the
candidate installed in each language. R needs DBI and duckdb. Python
needs NumPy, pandas, Formulaic and duckdb. Each script opens an
in-memory database and sets the XtX and DuckDB thread counts.

```sh
ulimit -c 0
set -e
for n in 1 4
do
    XTX_THREADS=$n OPENBLAS_NUM_THREADS=$n MKL_NUM_THREADS=$n OMP_NUM_THREADS=$n \
        Rscript --vanilla notes/architecture/metadata/reference.R
    XTX_THREADS=$n python3 notes/architecture/metadata/reference.py
done
```

## How to read a failure

The 27 observations cover all combinations of three levels for each of
two factors and one cluster key. A permutation removes any dependence
on sorted input. The two factors have equal counts and different row
memberships. The left design uses a numeric predictor, two factor
columns and their interactions. The right design uses three indicators
of the other factor.

- **Column identity.** The reference explicitly indexes a small encoding
  table. Treatment and sum contrasts use the same observations. A third
  direct construction keeps the treatment indicators and switches just
  the interaction to sum contrasts. All three have the same output names
  in the direct constructor, so a cache keyed by names and dimensions
  alone can give a wrong answer. A gather reverses the rows, duplicates
  one and leaves a declared level absent.
- **SQL rows.** One group per observation with unit weights recovers
  each mathematical row, ordered by its key. This avoids assuming a
  scan order in DuckDB. R checks both formula contrasts remotely.
  Python's remote formula parser accepts the default treatment coding.
  For the sum coding the Python script constructs two numeric columns
  in DuckDB with `CASE` expressions. Both languages check the resulting
  interaction columns and the rectangular product of two remote designs.
- **Products.** Signed weights are integer multiples of one eighth. The
  entries and all intermediate sums of the dense oracle are exactly
  representable. Check ordinary and compiled products, output selection,
  a repeated-column selection and grouped scores. A second stage
  multiplies the two grouped score tables. In memory the same grouping
  covers two designs and a raw matrix. Its order follows first occurrence
  and includes an empty level. Broadcast must invert that order.
- **QR.** Set the intercepts to `(-3, 4, 8)` at `x = 2048` and the slopes
  to `(1, -2, 7)` for levels A, B and C. Subtracting 2048 times
  each slope gives intercepts `(-2051, 4100, -14328)` at zero.
  Treatment coding uses the first level and differences from it.
  Sum coding uses the mean and differences from it for levels A and B.
  The mixed case uses treatment coding for intercepts and sum coding
  for slopes. Require full rank and relative
  coefficient errors at most the square root of double precision epsilon
  on this example. This fixture tests the change of basis on a known fit.
  It does not prove general QR stability.
- **Range.** Each of two groups contributes a cancelling pair `a²` and
  `-a²`. Its surviving term is `(1/a) × (1/a) × a` in the first group
  and half its negative in the second. At `a = 2^620`, the individual
  squares overflow and the first two small factors underflow. The
  representable final answers are `2^-620` and `-2^-621`. Python also
  sums the products as exact fractions. Both languages check these
  signs and magnitudes with weights on either side and with reversed
  group and repeated column selections. A smaller `a = 2^80` also
  fits the prepared input range.

These cases address observable results. They cannot tell whether an
implementation copied a buffer, scanned all group keys, chose a
particular kernel or reused a layout. Those questions require separate
instrumentation. The [metadata assessment](../SPEC-design_matrix_metadata.md)
and [arithmetic target](../ARITHMETIC.md) spell out the wider conditions.

## Partition and contrast probes

Repeat the loop with each installation under test. The grouping scripts
reuse one grouping across two designs and a matrix. They check the
original membership handle at binding and compare first-use allocations
with the size of a single new list of row positions. R reports recorded
vector allocations, including native scratch allocated in R. Python
reports traced peak memory. Its count excludes native malloc.

The signed-table check uses seeded integer and binary fraction inputs.
It checks predictions inside scores, rectangular products in both orders
and grouped outputs against dense matrices. In cancellation cases the
reference omits an exactly cancelling pair before multiplication.

```sh
ulimit -c 0
set -e
for t in 1 4
do
    export XTX_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t OMP_NUM_THREADS=$t
    Rscript --vanilla notes/architecture/metadata/partition_check.R
    python3 notes/architecture/metadata/partition_check.py
    python3 notes/architecture/metadata/signed_check.py
done
```

## Direct Gram diagonals

On Linux, run `bash notes/architecture/metadata/diagonal.sh .arch/study/candidate/lib`
with a matching R installation. The [C fixture](diagonal.c) sends a validated
structured descriptor directly to `xtx_reduce_diagonal`. R and Python normally
send a dense matrix or resolved rows. The dimensions of a diagonal match
a score, but each contribution uses the **square** of an entry. For sum
contrasts with level counts 3, 1 and 2, the diagonal begins with 5 and 3.
Using the linear score instead gives 1 and −1. The script checks all four
columns, including slopes, with and without signed weights.
