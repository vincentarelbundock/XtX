# R planner audit · 4xve

## Broad screen

[186 comparisons](audit-r.csv) cover one and four workers, 503 × 8, 100003 × 16 and 30003 × 64. The dimensions describe the dense reference fixture. The factor-interaction design has 96 columns, and R gives the Boolean formula an extra contrast column. Each run has seven timing batches, a separate five-call recording and planning probe, and sampled process RSS. Peak includes the interpreter and data. Rise measures additional resident memory during a call after allocator trimming. The 250 µs sampler can miss transient peaks. See the [guard protocol](guard/README.md) for fixture and instrumentation details.

The reference is the pre-epic closed4 build. The broad screen used demand1 for four workers and demand2 for one, then demand3 for fresh focused comparisons. A concurrent package test run distorted the initial serial measurements, so I repeated the full serial stratum on CPU 6. The four-worker screen used CPUs 0–3 with heap resets and the opposite build order. Compare each build with its matched control within a stratum. The host was shared throughout. Output lengths, NA counts and sums agreed in the broad screen.

| Larger workloads | Median time change | Median planning change (µs) |
|---|---:|---:|
| Outside design_fuse | −16.2% | 0.0 |
| Unsupported | −26.4% | −7.6 |
| Partial | −17.1% | −5.5 |
| Existing optimized | −18.7% | −5.6 |
| Dense column + cell | −83.5% | −13.0 |
| Returned row registers | −68.7% | −14.0 |

The shifts in outside controls are large enough to obscure modest effects. There is no basis to attribute the common speedup across controls to the planner. The small partial graphs cost a median 0.28 ms extra. Small complex graphs with dozens of nodes cost 2.09 ms extra. Recheck these under isolated load before treating them as repeatable overhead. At 30003 × 64, sampled rise for dense selection fell from approximately 15 to 0.4 MiB. Returning fitted probabilities with score, weighted Gram and loss reduced rise from 31 to 0.6 MiB.

## Why selection changed

The first implementation projected a mixed column through the generic row kernel. At 100003 rows that took 8.13 ms against 2.02 ms for a full specialized Gram. A [randomized kernel comparison](audit-r-selection.csv) tried an alternative. Extracting the selected column as a response retained the specialized design traversal. The response approach can allocate a dense n × k intermediate for k selected columns. Test multiple axes separately before generalizing a one-column win.

## Focused rerun after the fixes

[32 selection comparisons](audit-r-repeat.csv) checked separately written Grams, single and multiple axes, and explicitly returned matrices. The final candidate combined separate selections into one step and used the original full result when requested. The test verified individual values against the materialized Gram. Mixed timings still looked unfavorable in the separate serial processes, including a 2.14× slowdown even for a full request using the original steps. Other package tests were running during parts of this comparison.

The [same-process check](audit-r-paired.csv) uses logical indices to force the ordinary full path. It verifies the difference in plan and compares all values before interleaving 16 pairs per case in randomized order. At one worker the selected mixed column was faster in 15 of 16 pairs at 30003 rows and 16 of 16 at 100003. Selecting two axes took a median 98% and 94% of full time, respectively. The latter results are close enough that workload and machine could change the ranking. Dense selections took 21% to 43% of full time. This supports keeping the response kernel within its scratch budget. A [quiet repeat](audit-r-idle.csv) after both package suites finished found dense ratios of 0.176–0.412 and mixed one-axis ratios of 0.671–0.801 at one and four workers. Mixed two-axis ratios ranged from 0.929 to 1.032. At 100003 rows and four workers two-axis selection cost 0.951 ms versus 0.924 ms for the full control.

[16 prediction comparisons](audit-r-prediction.csv) cover a private or returned left product, a dense or mixed design, two shapes, and one or four workers. All eight larger cases used a single planned contraction after the left product. They all finished faster than the reference. At 2048 rows the dense case with 32 predictors went from about 66 MiB to 2 MiB in sampled additional RSS. The mixed 96-column case went from 74–76 to 6.4 MiB. Two small serial mixed runs were slower by 0.67 and 1.42 ms. Their four-worker counterparts were faster. Concurrent load and garbage collection preclude an accurate speedup estimate.

## Reproduction

From the repository root, use two installed R library directories containing XtX, plus a fresh work directory. The first two commands rerun the broad fixtures and summarize them. The others compare the alternative kernels and check the latest implementation. Use CPU sets available on your machine. More rounds permit reversing process order. Hold off other CPU-intensive tests while measuring.

```sh
d=$(mktemp -d)
dir=notes/query-planner
RESET_HEAP=1 ROUNDS="1 2" bash "$dir/audit-r.sh" "$before" "$after" "$d"
Rscript "$dir/audit-r-summary.R" "$d/audit-r.csv"
bash "$dir/audit-r-extra.sh" "$d"
bash "$dir/audit-r-current.sh" "$d" "$after"
for t in 1 4; do
  R_LIBS="$d/updated/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=$t taskset -c 0-3 \
    Rscript "$dir/audit-r-paired.R" "$d" updated "$t" "$d/paired-$t.csv"
done
```
