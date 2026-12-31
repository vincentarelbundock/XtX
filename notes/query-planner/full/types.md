# Integer and Boolean full Grams

**Keep the production kernels unchanged for now.** The best opportunity is a representation for an already binary block, with its column bits stored once. Packing an arbitrary numeric design anew for each Gram loses on tall narrow matrices and increasingly on wider integer ranges. A column count cutoff would conceal those costs.

## What the kernels receive

- [Python dense designs](../../../python/src/XtX/_design.py) convert Boolean and integer input to double. [Formulaic](../../../python/src/XtX/_formulaic.py) also widens numeric columns before interactions. For ordinary Boolean and integer predictors the numeric input to the C term is double. Formula factors can retain codes and a contrast map. A NumPy Boolean matrix product uses different semantics from the count of co-occurrences. The reference is the XtX design product in double precision.
- [R dense designs](../../../r/R/design_matrix.R) convert integer matrices to double. A raw logical matrix is outside this constructor's numeric contract. On a formula, logical predictors are factors with contrasts. [R's C adapter](../../../r/src/structured.c) also accepts ordinary integer numeric terms directly. The integer and logical examples used here produced the same design entries as the reference matrix with an intercept.
- An integer column is insufficient evidence of a binary design. Missing values, interactions, contrasts, scaled columns and weighted products can all invalidate integer counting. The current factor moment machinery already avoids constructing many indicator blocks.

## Experiment

The [C probe](types.c) checks finite nonnegative integer values while packing the matrix by columns into one, two or four bit planes. Each pair of columns contributes a weighted sum of population counts of bitwise intersections. Only one triangle is computed. For b planes the work per dot is b² times the number of 64-row words. This is a local benchmark for bounded inputs. It has no missing value support, no row weights and no production interrupt machinery. The test specifies the bit count, so discovering the representation is not charged. The one-bit case for a 32,003 × 128 array uses 513,024 bytes in packed form and 32,771,072 bytes in doubles. Caching both copies would add memory.

[Python](gram_types.py) compared XtX dense crossprod, packing plus computation, and computing with an already packed block. Each reported time is the median of nine calls in randomized order. A mixed case packs the first half of the columns and multiplies the other half against the full matrix using NumPy. The latter includes the cost of joining the blocks. [R](types.R) compared formula crossprod, base crossprod of the corresponding double matrix, and packing plus computation through a [temporary adapter](types_r.c), using seven randomized rounds. Formula construction and dense materialization are excluded. The R packing route starts from the preexisting double reference, so its speed relative to a factor design overstates the gain attainable by expanding factors for a single call. The runs requested one and four workers on an AMD Ryzen AI 7 PRO 450. The native compiler was free to use machine-specific instructions. The benchmark does not determine portable dispatch.

All integer blocks agreed exactly across 24 configurations in each Python sweep and 18 in R. The mixed double blocks agreed to numerical tolerance. The table gives one-worker medians in milliseconds. CPU contention varied between the [first Python run](types.csv), [repeat](types-repeat.csv) and [R run](types-r.csv). Read each pair within a run.

| Shape and input | Python dense / pack | Python repeat dense / pack | R formula / dense / pack |
|---|---:|---:|---:|
| 100,003 × 16 binary | 2.54 / 3.02 | 1.41 / 1.56 | 7.11 / 1.62 / 1.46 |
| 32,003 × 128 binary | 19.24 / 8.06 | 12.14 / 4.24 | 26.97 / 11.84 / 4.11 |
| 32,003 × 128 integers 0–3 | 19.82 / 11.71 | 12.05 / 6.29 | 14.31 / 11.47 / 6.02 |
| 32,003 × 128 integers 0–15 | 16.26 / 18.50 | 11.66 / 12.73 | 15.52 / 11.69 / 12.98 |
| 4,099 × 256 binary | 6.95 / 1.82 | 4.97 / 1.12 | 10.27 / 5.20 / 1.19 |

For 32,003 × 128 binary inputs the already packed Python case took 0.65 and 0.36 ms. With four requested workers including packing it took 6.89 and 3.12 ms versus 7.80 and 8.68 ms dense. The corresponding mixed design took 9.75 and 6.33 ms versus 7.21 and 7.13 ms. The change of direction for mixed designs argues for investigating packing where the input encoding or another consumer already supplies the work. Require evidence for the lifetime cost of packing, cache invalidation and exactness before integration. A factor interaction with many levels should retain its compact observed codes.

## Replay

Use installed R and Python packages. The Python measurements used the isolated scheduler baseline. R used the PR build at c882c760. R's BLAS was requested to use one worker. The adapter sets the OpenMP count for its own process, so these timings do not establish how many workers base R actually used.

~~~sh
set -eu
export PATH="$PWD/python/.venv/bin:$PATH" OMP_WAIT_POLICY=PASSIVE
d=$(mktemp -d)
export GRAM_SO="$d/types.so" GRAM_R_SO="$d/types_r.so"
cd notes/query-planner/full
cc -O3 -march=native -fopenmp -fPIC -shared types.c -o "$GRAM_SO"
for t in 1 4 4 1; do
    OPENBLAS_NUM_THREADS=$t OMP_NUM_THREADS=$t python gram_types.py
done
cc -O3 -march=native -fopenmp -fPIC -shared $(R CMD config --cppflags) types.c types_r.c -o "$GRAM_R_SO"
OPENBLAS_NUM_THREADS=1 Rscript types.R
~~~
