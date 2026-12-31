# Gram and response fusion

**Keep both checks in the current planner. A shared C path that writes only requested blocks is the strongest replacement.** In two runs the experimental implementation was faster for every wide response and removed the augmented output matrix. It still plans unused term pairs and requires host integration. No production changes were made in this investigation.

## What the guards buy

[plan_pairs](../../../../c/src/plan.c#L450) forms XᵀWX and XᵀWY together. It requires p² ≤ n and accepts responses in graph order until their total width r reaches p. These rules compare the extra Gram copy with one input column, and the response square with XᵀWY. The [structured kernel](../../../../c/src/structured.c#L1648) actually returns the full (p+r)² product. [R](../../../../r/R/graph_plan.R#L177) extracts blocks and [Python](../../../../python/src/XtX/_plan.py#L190) copies blocks. Even an unrequested YᵀWY is computed. Repeated operands can consume multiple slots before the host unifies their identities. Accumulating several responses can entail a separate n × r concatenation.

The [disposable build](patch.py) compares four routes for a single response matrix with no requested response Gram.

* **off** disables the augmented step. Other optimizations remain available.
* **on** drops both guards. Assembly and copies remain unchanged.
* **direct** also writes the requested Gram and cross-product straight to independent output matrices via the usual term contractions. It skips mirroring the rectangle and assembling the response square. BLAS still forms its moments.
* **trim** also ends the dense accumulator at the last design row. With q dense columns of X, the working matrix shrinks from (q+r)² to q(q+r). Unweighted diagonal tiles use SYRK on their square and GEMM for any remaining columns. Weighted tiles use GEMM. The reference worker rule sees the reduced dense work and may choose a different team.

## Results

[First sweep](results.csv) · [Repeat](repeat.csv) · [Scoring](score.py)

The entries are sums of median elapsed milliseconds for the two passes. The base column replays the observed planner choice using the off or on time for each case. A probe confirmed the resulting step on every input. The aggregate weights each case once. Each sweep includes numeric, indicator and mixed integer, continuous, logical and factor designs with and without weights, one and two requested workers, 1,024–65,536 rows, widths 8–512, and response widths 1–128. Workers ran on two hardware threads sharing a physical core. Do not infer parallel scaling from these timings.

| Cases | Base | Off | On | Direct | Trim |
|---|---:|---:|---:|---:|---:|
| All 156 | 1086 / 1089 | 1183 / 1198 | 1057 / 1046 | 1056 / 1051 | 758 / 762 |
| 36 blocked by p² > n | 195 / 191 | 195 / 191 | 161 / 166 | 158 / 172 | 157 / 167 |
| 36 blocked by r > p | 468 / 483 | 468 / 483 | 474 / 465 | 472 / 462 | 197 / 195 |
| 84 already eligible | 422 / 414 | 520 / 524 | 422 / 414 | 426 / 417 | 403 / 400 |

The trimmed prototype won 127 of 156 comparisons on each pass, including 36 of 36 wide cases. Its worst loss was 2.07 ms. For a 32,768 × 8 numeric design with 128 weighted responses, one worker, the second pass took 20.35 ms separately, 35.46 augmented, 33.89 direct and 10.06 trimmed. The major saving comes from skipping unrequested products. Every timed route was checked on its first repetition against separate evaluation at tolerance 1e−9. Maximum absolute error divided by max(1, maximum reference magnitude) was below 3.54e−15. [Extra checks](stress.R) cover both weight modes, signed weights, no intercept, interactions, dense contrasts and a 514-column design crossing the tile boundary.

## Storage and remaining work

[Allocation probes](memory.csv) use Rprofmem with warmed indicator designs. They sum reported allocations, including returned values, within one call. They do not measure peak resident memory. At n = p = 1,024 and r = 1, cumulative allocations were 8.56 MB separately, 17.03 MB augmented and 8.61 MB trimmed. At n = 4,096, p = 8 and r = 512 they were 8.59, 15.25 and 10.98 MB respectively. The prototype still allocates more than separate evaluation on that wide example. The extra_bytes column of the sweep gives the size of the full augmented output eliminated in the prototypes, excluding scratch.

Before removing the gates, avoid the remaining quadratic metadata. gram_plan still enumerates the triangle of all terms, including response pairs, and calculates its size in int. Adding unbounded response columns without changing this can overflow the term count arithmetic. Bound packed columns across workers. Reuse a single assembly implementation for all outputs. Extend both host interfaces to accept separate response blocks and return only the requested blocks, including explicitly requested YᵀWY. Test multiple responses, repeated operands, aliases, vector shapes, exceptional inputs and interrupt handling. The prototype only supports the tested workloads and intentionally duplicates the assembly function to isolate the experiment. It is unsuitable for installation as a normal package.

## Reproduction

Run at repository root with R, XtX dependencies, microbenchmark, R memory profiling support and Linux taskset, adjusting CPU affinity for local topology.

```sh
p=notes/optimization-audit/next/fusion
d=$(mktemp -d)
taskset -c 5,13 sh "$p/build.sh" "$d"
export R_LIBS="$d/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for run in results repeat; do
    taskset -c 5,13 Rscript "$p/bench.R" >"$d/$run.csv"
    python3 "$p/score.py" "$d/$run.csv"
done
taskset -c 5,13 Rscript "$p/stress.R"
taskset -c 5,13 Rscript "$p/memory.R" >"$d/memory.csv"
```

Each [sweep](bench.R) randomizes the four routes within three rounds per case. The [memory probes](memory.R) run independently. All timings are local and may reflect concurrent activity.
