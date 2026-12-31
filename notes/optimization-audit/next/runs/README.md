# Factor accumulation within a block

**Keep the endpoint check for now.** Eliminating either accumulation loop in [add_cells](../../../../c/src/structured.c#L228) causes material slowdowns on large inputs. The endpoint heuristic itself is fallible. These measurements give no reason to replace it with a different sample or a fitted hit rate.

The direct loop reads and updates the output location for every row. The run loop holds each consecutive group's partial sum locally until the code changes. It must test for the end of each run. Repeated updates to one address can limit the direct loop. Unpredictable changes between codes can limit the run loop. Both accumulate in input order and use constant additional space.

## Measurements

The [520 narrow cases](narrow.csv) include unweighted and weighted factor Gram matrices (G and W), a single response against the factor (Y) and a single response against a factor by continuous interaction (X). The [40 wider cases](wide.csv) cover a factor interacting with eight numeric columns in a weighted Gram (A) or sixteen numeric columns in a single-response product (B). All factors have full indicator maps with 2, 64 or 256 levels. A two-level factor here has two columns. An isolated treatment dummy may enter a separate dense kernel.

One-worker GCC -O3 wall times in milliseconds for complete C entry points, including setup and assembly, follow.

| Operation | Rows | Levels | Codes | Endpoint | Direct | Runs |
|---|---:|---:|---|---:|---:|---:|
| Y | 1,048,579 | 64 | Sorted | 0.82 | 2.74 | 0.67 |
| Y | 1,048,579 | 2 | Random | 1.91 | 1.40 | 3.98 |
| A | 524,291 | 64 | Sorted | 19.51 | 52.26 | 16.24 |
| A | 524,291 | 64 | Random | 10.48 | 11.06 | 16.48 |
| A | 524,291 | 64 | Partly sorted | 31.15 | 34.11 | 16.95 |
| B | 524,291 | 64 | Sorted | 10.28 | 24.97 | 10.43 |
| B | 524,291 | 64 | Random | 7.15 | 7.45 | 9.24 |
| B | 524,291 | 64 | Partly sorted | 16.41 | 17.08 | 9.09 |

The endpoint check asks whether both the first and the last pair in each block match. The strategy selection rate in the files is hits / blocks, ignoring singleton tails. For random two-level codes it selected runs on 119 of 513 blocks in the narrow million-row test. For sorted 64-level codes it selected runs on 492 of 513. Disrupting one entry in each sorted block (false_miss) drove the check to zero. Forcing two matched pairs in otherwise random blocks (false_hit) drove it to 100%.

For the million-row grid, sums of 200 medians were 212.47 ms current, 277.92 direct and 185.58 runs. The apparent advantage of runs comes almost entirely from false_miss, which alone saved 32.67 ms. Removing that artificial layout makes current faster in aggregate. The sum gives equal weight to all included cases. It does not estimate user workload frequency.

For the 40 wider cases the sums were 512.25 ms current, 848.16 direct and 419.46 runs. Partially sorted blocks and skewed codes accounted for 89.39 ms of the 92.79 ms saved by runs. A fixed mixture that gave those workloads more weight would favor run accumulation. Dense interactions with random high-cardinality codes still lose enough to rule out an unconditional switch. At two levels, the random codes in the wide workload actually favored runs, whereas in the narrow workload direct indexing won. Reusing the same code sequence for many moments may make branches more predictable. These timings do not directly measure branch mispredictions.

In a [second wide sweep](wide-O2.csv) built with GCC -O2, runs won all 20 weighted Gram comparisons. Across the 40 cases, the sums were 751.70 ms current, 878.75 direct and 441.34 runs. The random 64-level Gram went from 18.67 to 15.35 ms with runs, reversing the first result. Other machine activity could have changed between sweeps. The [narrow -O2 repeat](narrow-O2.csv) still lost substantially on the random two-level million-row Y, with 1.96 ms current, 1.38 direct and 3.47 runs. The broad benefit for sorted codes is repeatable. The case for always using runs is more sensitive to build and workload.

## Method and reproduction

[Cases](cases.c) use deterministic pseudo-random draws. The layouts are uniform random, sorted, cycling, sorted first half of each block then random, 90% forced to zero and otherwise random, pairs, the two endpoint counterexamples, runs of 16 and constant. Each case uses zero-based or one-based codes. One and two requested workers were pinned to CPU 0 and its sibling 8 on a Ryzen AI 7 PRO 450. Other studies ran concurrently on other cores. Treat small differences as noise. These results cannot establish scaling across physical cores.

[run.sh](run.sh) compiles the original C kernel and builds where the condition is constant false or true. The compiler removes the unreachable loop. The earlier [host shims](../../followup/structured/bench.c) supply the allocator and BLAS hooks. Each variant runs twice in forward and reverse order. After warmup each pass times three batches of 60 calls at 2,049 rows, three calls for larger narrow cases or one call for wider cases. Each CSV entry is the median of six per-call times. Every batch's final output was compared byte for byte against an independently accumulated full result. Small binary fractions keep the sums exact in every reduction order. These checks do not evaluate roundoff on general floating-point data.

From this directory, set CPPFLAGS and LDFLAGS for CBLAS and OpenBLAS if needed, and adjust CPU affinity to the local topology.

```sh
out=$(mktemp -d)
taskset -c 0,8 sh run.sh ../../../../c "$out/narrow"
WIDE=1 taskset -c 0,8 sh run.sh ../../../../c "$out/wide"
OPT=-O2 taskset -c 0,8 sh run.sh ../../../../c "$out/narrow-O2"
OPT=-O2 WIDE=1 taskset -c 0,8 sh run.sh ../../../../c "$out/wide-O2"
python3 report.py "$out/narrow/results.csv" "$out/wide/results.csv" "$out/wide-O2/results.csv"
```
