# When should a Gram block form the full product?

**Keep the relative storage limit for now.** Both kernels earn their place on expensive inputs. The number 16 limits the size of a full temporary relative to the requested block. It predicts time poorly when one side uses every column, or when the selected columns have different sparsity. Replacing 16 with another single fitted coefficient would move the mistakes around.

The shared C function `xtx_gram_select(pp, na, nb)` in `c/src/rows.c` selects the row kernel when `16 × na × nb ≤ pp`. Here pp is the size of the parent product, p² for a single design. At equality, a square request selects a quarter of the columns on each side. A rectangular request with every column on one side selects one sixteenth on the other. For eligible grouped products, this test applies to each group's temporary. The limit targets that temporary alone. It cannot bound total memory for input copies, workers, partitions or the final result.

## What the same output size hides

Times are median milliseconds per call for 65,536 rows, 128 parent columns and one requested worker. All rows below ask for 1,024 entries and trigger direct computation.

| Design | Selection | Direct | Full then gather |
|---|---|---:|---:|
| Numeric | 32 × 32 symmetric | 16.28 | 26.47 |
| Numeric | 8 × 128 rectangular | 89.90 | 24.04 |
| Mixed, weighted | 32 × 32 from the numeric side | 30.29 | 6.97 |
| Mixed, weighted | 32 × 32 indicator columns | 3.16 | 7.20 |

The symmetric numeric path can read only the requested columns and accumulate one triangle. A rectangular strip enumerates and filters rows. In the mixed design, most indicator entries are zero. Even identical matrix dimensions and weights leave the preferred kernel dependent on the selected columns.

For the unweighted numeric square, changing the width from 32 to 33 switches to full. Direct still won at 33 (19.29 versus 25.87 ms), but lost at 64 (54.81 versus 24.82 ms). In the weighted numeric square at 64 columns, direct took 134.49 versus 40.46 ms. Simply using direct for every explicit selection can impose substantial costs. Always computing full could materialize an impractical parent matrix for very narrow requests.

## Sensitivity to the coefficient

The table sums the time above the faster route in each case, in milliseconds. It counts each tested case once. The rows represent hypothetical choices evaluated on the same measured route times. The sample deliberately overrepresents the current boundary, so the totals describe this experiment only.

| Rule | Numeric square | Strips | Grouped | Mixed square | Factor interaction | Sparse square | Total excess |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always direct | 211.5 | 310.4 | 5.7 | 130.2 | 22.6 | 24.0 | 704.4 |
| 8× | 0.2 | 310.4 | 21.6 | 94.4 | 17.8 | 19.6 | 464.0 |
| 16× | 28.6 | 153.9 | 73.1 | 84.0 | 13.2 | 15.2 | 368.0 |
| 32× | 121.1 | 0.0 | 187.0 | 10.3 | 4.7 | 6.7 | 329.8 |
| Always full | 219.2 | 0.0 | 255.1 | 10.5 | 0.0 | 1.6 | 486.4 |

Switching to 32× improves this aggregate by about 38 ms and permits roughly twice as much temporary storage relative to the block. It also increases total excess time for numeric square requests and grouped requests by about 206 ms combined. On the sparse square cases, the largest individual loss under the current policy was 1.57 ms. Further work should prioritize expensive rectangular numeric selections and the cost of repeatedly subsetting grouped designs. A shape-specific exception would need additional evidence on larger parents and different BLAS libraries.

## Method and limits

- The [case results](results.csv) contain 178 scenarios from 15 designs and two requested worker counts. The [paired measurements](batches.csv) contain 890 pairs. [Policy scores](policies.csv) include the maximum loss per case and the number of losses above one millisecond. In this grid 4× makes the same choices as always direct, and 32× and 64× coincide.
- Numeric designs include an intercept. Mixed designs have 32 numeric variables, an intercept and a factor with 96 levels. The numeric-side request includes the intercept and 31 numeric columns. The interaction is a numeric predictor crossed with a 64-level factor. The sparse design is a single 512-level factor without an intercept. Cases span 2,048 to 65,536 rows, widths 32 to 512, optional positive weights and four shuffled balanced groups where indicated.
- Spread selections take evenly spaced columns at p/8, p/4 minus one, p/4, p/4 plus one and p/2. Strips take the first p/16 or p/16 plus one on the left and every column on the right. Each grouped case meets the independent minimum of one block per group.
- The R script times the two internal functions directly. The isolated build removes just the call to `xtx_gram_select` in `xtx_gram_candidate`, so the grouped full route runs on both sides. It preserves the production selector to score the original decision. Grouped full includes partitioning, row subsets, full products and extraction. Ordinary full includes gathering the requested columns. Design construction, decision time and dense reference generation are excluded. The design is reused and each route runs once before timing. Five pairs alternate order with a randomized first route. Medians use wall time, with no discarded outliers.
- Every route was checked against a dense cross-product of the requested columns, weighted and grouped as applicable. Maximum absolute error divided by max(1, absolute reference) was 2.37 × 10⁻¹² across both routes. The check rejects nonfinite results and errors of 10⁻⁹ or more. These finite synthetic cases do not test exceptional scales, missing values or duplicated selectors.
- Measured on AMD Ryzen AI 7 PRO 450, NixOS x86-64, GCC 15.3, R 4.5.3, OpenBLAS 0.3.33 with OPENBLAS_NUM_THREADS=1 requested. The OpenMP build may use more threads, as the [worker control](../threads/README.md) demonstrates. Affinity included CPUs 2, 3, 10 and 11, two physical cores with four logical CPUs. XtX requested one or two workers. Individual kernels can use fewer. Other benchmarks ran concurrently on separate cores with shared memory bandwidth. Small differences and submillisecond figures should be treated cautiously. Python host costs, other BLAS libraries and peak resident memory were not measured.

## Reproduce

From this directory, point `src` to the synchronized R package containing the 16× gate and the one-block group rule. The run used the pass-five source snapshot with `src/core/rows.c` MD5 `0d44c542a881213bd0597b1680b94382`. The [build script](build.sh) creates an isolated copy and checks the expected source before building. Adjust CPU affinity for the machine.

```sh
src=../../../../r
work=$(mktemp -d)
sh build.sh "$src" "$work"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 R_LIBS="$work/lib" \
  taskset -c 2,3,10,11 Rscript compare.R "$work/batches.csv" "$work/results.csv"
Rscript score.R "$work/results.csv" "$work/policies.csv"
```

[Workload and correctness checks](compare.R) · [Scoring script](score.R)
