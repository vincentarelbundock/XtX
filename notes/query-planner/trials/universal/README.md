# One Gram scheduler over specialized arithmetic

**The execution algorithm can be shared.** In a [C trial](regions.patch) the same term-pair iterator drives sizing, moment interning and assembly of a full Gram, a cross-design rectangle, a response product and a diagonal with arbitrary selected entries. The strongest result is the mixed request. On both runs all 16 designs and worker settings involving factors ran faster for a diagonal plus pairs. The incremental gain depends on how many distinct term pairs the entries touch. Keep specialized arithmetic for dense products, standalone diagonals and direct numeric dots.

This is an independent experiment against c882c760. It does not include the later changes to response destinations, pair normalization, or host API. The patch targets the isolated Python package's C source copies to avoid changing production during measurement.

## How it works

1. Describe full squares and rectangles by implicit bounds. For a partial result, lower a diagonal to one self task per term. Map each requested coordinate to its two terms and intern those term pairs. If a selected entry is inside an existing self term, upgrade the task to compute the needed block. This avoids flattening a diagonal into independent coordinates or allocating a term-by-term mask.
2. The same iterator visits the same term pairs in each planning pass and in final assembly. For each pair, union_cell already computes the distinct factor variables. The scheduler requests only the corresponding numeric moments. An isolated self diagonal needs u = v, so a term with k numeric products requires k moments instead of k(k+1)/2. Pairs sharing an identical moment reuse its existing ID. A pair absent from the request uses no moment table.
3. Accumulate in existing row blocks. For full dense squares and rectangles, keep the existing tiled BLAS implementation. In a mixed projection, compute dense dot products only for requested cells within packed numeric columns. For numeric pairs alone, keep the existing direct dot route. An early forced packing probe on dense pairs took 1.33 ms versus 0.73 ms, motivating this structural distinction.
4. Contract an isolated self diagonal with squared contrasts using the existing diagonal contraction extracted into xtx_diag_term. Other factor terms still use gram_block, with add_cell writing to the diagonal or requested slots or both. A diagonal and a selection that overlap return the entry twice and share the underlying computation. Results for the combined test occupy p + k doubles, with the p diagonal values first.

For eight 32-level factors with an intercept, a diagonal needs eight single-factor tables. With 62 adjacent requests in the test, only the request at zero-based columns 124 and 125 crosses between different factor terms. The original pair kernel still built all 28 cross-factor tables with 1,024 entries each. Avoiding 27 tables saves 221,184 bytes per moment accumulator, before other scratch. Random requests can touch almost every pair and lose much of that advantage.

## Measurements

Median milliseconds for a diagonal plus k selected entries on 30,003 rows. Each path ran 16 times per case in shuffled order. Separate calls use the baseline diagonal and paired kernels followed by concatenation. The trial returns both in one allocation. The controls include both diagonal-only and pair-only calls plus a full Gram on the same data. Timings include the native Python call and C planning, accumulation, assembly and returned array allocation. The inputs and indices already exist. No graph recording or selector normalization is timed.

| Structure | Columns | Workers | Entries | Pattern | Separate | Joint | Ratio in first / second run |
|---|---:|---:|---:|---|---:|---:|---:|
| Dense matrix term | 96 | 1 | 24 | Nearby | 2.922 | 3.174 | 0.92 / 0.98 |
| Continuous × factor | 64 | 1 | 16 | Nearby | 0.183 | 0.087 | 2.11 / 2.04 |
| Eight factors | 249 | 1 | 62 | Nearby | 1.638 | 0.257 | 6.37 / 6.49 |
| Eight factors | 249 | 1 | 61 | Random | 1.499 | 1.115 | 1.34 / 1.33 |
| Continuous × two factors | 128 | 4 | 32 | Random | 0.208 | 0.089 | 2.33 / 2.37 |
| Boolean interaction and factors | 18 | 4 | 5 | Nearby | 0.179 | 0.058 | 3.11 / 3.17 |

Across [run one](first.csv) and [run two](second.csv), dividing sums of baseline medians by sums of trial medians gave about 1.40 for combined requests, 1.61–1.64 for pairs, 0.88–0.91 for diagonals and 0.99–1.00 for full Grams. Equal weighting of cases is arbitrary. The largest dense combined time increase was about 15%. One and four workers are requested maxima. Concurrent machine load varied. Separate and joint timings compare different execution strategies within each run.

The [harness](gram.py) checks 11 designs including explicit sum contrasts, multiway interactions and Boolean terms. For each of two worker counts it compares four full, augmented, paired or cross-design modes with and without weights against baseline. Three coordinate counts with and without diagonals compare to the corresponding entries of a dense Gram. All 308 comparisons per run passed, with relative tolerance 2e-11 and absolute tolerance 1e-9. Each set of timed paths has another 80 checks. This establishes approximate agreement on finite inputs. It does not establish bit identity. Projected numeric dot order and factor accumulation can differ from the standalone diagonal, especially under cancellation.

## What to consolidate

- In [structured.c](../../../../c/src/structured.c), replace repeated upper-triangle and split tests in sizing, interning and assembly with the shared iterator. Retain analytic bounds for regular rectangles. Use the same schedule to admit sparse requests against workspace, so an impossible unrequested table no longer blocks the structured path.
- In [contract.c](../../../../c/src/contract.c), reuse the squared contrast operation across both diagonal routes. Standalone diagonals still benefit from direct input reads and dedicated summation. Keep this as a physical operation selected by an all-diagonal request.
- The graph can pass one design, an optional diagonal destination and canonicalized symmetric entries together. A requested full matrix should continue to satisfy projections by extraction. The trial's packed output is convenient for measurements. Independent host-owned destinations would avoid concatenation and slicing.
- The scheduling layer can also carry the separate response squares from the [response prototype](../../prototypes/response/). Existing structured Gram, row, and direct numeric kernels retain their own arithmetic. Most of the new scheduling work is choosing which terms contribute before building any moment tables.

## Boundaries

The prototype connects a test-only Python binding to a C scheduler. It exercises the common full Gram, split and response path but adds only unweighted partial requests. It assumes validated finite structured inputs, sorted unique coordinates and valid term layouts. Existing eligibility and memory limits, host retries, nonfinite inputs, mutable selectors, naming and error behavior require integration tests in both languages. A touched non-diagonal term block may still compute all of that term pair's moments, and packed dense columns can include unused inputs. The existing sparse row fallback still matters for enormous level sets. Do not replace the specialized standalone diagonal routine or claim reduced public API latency from this experiment alone.

## Replay

Run from the repository root on Linux with the project's Python environment, Meson, Ninja and patch. The script extracts c882c760 into a temporary directory, applies the zero-context patch there and reports where the two CSVs are saved. The tests used one BLAS thread and CPUs 8–11. Omit CPUS when those CPU numbers are unavailable.

~~~sh
CPUS=8-11 bash notes/query-planner/trials/universal/replay.sh
~~~
