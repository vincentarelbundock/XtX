# Independent response squares through the full graph

The [earlier probe](../../prototypes/response/README.md) forced individual execution steps. These trials construct and run complete in-memory design_fuse graphs, including preparation of the response matrices, graph capture, planning, any retries, computation and output collection. Both builds already include projected diagonal reuse and shared pair planning. The baseline precedes the integrated response square changes. These measurements do not compare against main.

## Findings

All **38 [Python](python.csv) and 38 [R](r.csv) cases** matched the dense references on both builds. The integrated step received exactly the requested squares, including both late weighted squares in Python. The previous Python schedule missed that opportunity when the deferred weight wrapper had been dropped and a second plan had to recompute it.

| Median integrated / baseline elapsed time | One worker | Four workers |
|---|---:|---:|
| R, 24 non-tiny ready cases requesting squares | 0.910 | 0.932 |
| Python, same cases | 0.838 | 0.671 |
| R, four no-square controls | 1.010 | 0.999 |
| Python, same controls | 0.997 | 1.052 |

The late weighted Python graph took 3.46 ms before and 2.26 ms after with four workers. In R with one worker, the 64-column weighted response fell from 12.12 to 8.52 ms while the corresponding unweighted response rose from 7.50 to 8.39 ms. The largest absolute change on a no-square control was 0.15 ms. The largest Python decline penalty was 0.16 ms (0.64 to 0.80 ms with four workers). The new plan eliminates the augmented square and unrelated cross-products, but elapsed time can still increase.

**Do not generalize the Python ratios.** The first 12 Python rows in the main sweep had more minor page faults on the baseline, sometimes thousands more per call. An [earlier run](opposite.csv) on CPUs 12–15 with seven batches during concurrent work had the opposite imbalance. One ratio reached 1.94 there. The same case had a ratio of 0.44 in the main sweep. A [fresh process pair](split.csv) on CPUs 8–11 had zero median faults in both builds. Its partial-square ratios were 0.51–0.74 and the full 1 + 31 ratios were 0.96–1.02. In a separate [allocator sensitivity check](retained.csv) with heap trimming and mmap disabled for both processes, partial-square ratios were 0.84–0.91 but full 1 + 31 reached 1.31. The measurements cannot attribute timing differences to minor faults alone. The evidence is strongest for partial requests. No runtime allocator settings or thresholds are proposed.

## Coverage

[Python](graph.py) and [R](graph.R) generate a continuous predictor, a categorical predictor and their interaction. The responses are products of that design with one or two coefficient matrices. In each runtime a temporary observer around the Gram executor counts actual steps, attached response squares and declines for a correctness call. The timing loop runs without the observer. The `*_own` columns count requested Y′WY blocks passed to the executor, even for declined calls. They do not count columns.

- Ready cases call `block.compute` or `design_compute` **inside the timed graph** before recording the cross-products. The check asserts that exactly the requested response squares reach the integrated step. The 20,003 × 32 design includes widths 1 + 31 with either just the first square, both squares or neither, 16 + 16 with both, and single responses of width 32 or 64. Width 64 exercises the old width guard. At 1,000 × 128 with a 128-column response the former aspect guard applies.
- Late cases leave the two response products deferred until final execution. The language expressions differ. R uses `crossprod(w * D, y)` and `crossprod(y, w * y)`. Python multiplies the deferred response by a column of weights and reuses that operand. The dispatch counts reveal when a graph bypasses the paired step.
- Both worker settings exercise a small 150 × 8 case and an extreme final weight of 10^110. The latter must decline the attempted Gram and still return the separate products.
- Each observed result must match a dense reference computed outside the graph to absolute tolerance 2 × 10⁻⁹ plus relative tolerance 10⁻¹⁰. R checks dimensions and dimnames, Python checks shapes. The two hosts generate independent data. These checks do not assert bitwise agreement.

## Method

[run.py](run.py) alternates the baseline and integrated build in persistent separate processes pinned to the same four logical CPUs. Timings are medians of nine batches of two calls in Python or three in R. One BLAS worker, one or four requested XtX workers and passive OpenMP waiting. The main sweep ran on CPUs 0–3 after both package test suites had finished. Python uses perf_counter_ns and R uses Sys.time. Python also records median minor page faults per call across batches. Scheduling, allocator state and garbage collection can affect individual comparisons.

## Replay

Run from the repository root with the pre-integration source snapshot in BASELINE and both installed R library directories in R_BASE_LIB and R_NEW_LIB. The baseline used here was a local snapshot of the working tree just before this round of integration, not a tagged release. Use identical standalone Python import modes to avoid an editable installation redirecting both processes to the same build.

~~~bash
export PATH="$PWD/python/.venv/bin:$PATH"
work=$(mktemp -d)
for build in base new; do
    tree="$PWD/python"
    if [ "$build" = base ]; then tree="$BASELINE/python"; fi
    mkdir "$work/$build"
    cp -R "$tree"/{src,tests,meson.build,meson.options} "$work/$build/"
    meson setup "$work/obj-$build" "$work/$build"
    meson compile -C "$work/obj-$build" -j4
    cp "$work/obj-$build"/_core*.so "$work/$build/src/XtX/"
done
trial=notes/query-planner/trials/response
args=("$work/base" "$work/new" "$R_BASE_LIB" "$R_NEW_LIB")
taskset -c 0-3 python "$trial/run.py" "${args[@]}" "$work/results"
python "$trial/stats.py" "$work"/results/*.csv
HOSTS=python SPLIT=1 taskset -c 8-11 python "$trial/run.py" "${args[@]}" "$work/split"
HOSTS=python SPLIT=1 MALLOC_TRIM_THRESHOLD_=-1 MALLOC_MMAP_MAX_=0 \
    taskset -c 8-11 python "$trial/run.py" "${args[@]}" "$work/retained"
~~~
