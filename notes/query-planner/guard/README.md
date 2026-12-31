# In-memory fusion regression checks

## Decision

No broad slowdown emerged on the expensive controls. There are real costs on retries and additional scratch in some successful panels. The results support the changes for the measured cases. This experiment cannot establish zero cost across hardware and BLAS versions.

The following table includes both worker settings and both larger shapes. Entries are median percentage changes in end-to-end time, with positive values indicating a slowdown. The 82 controls in each language exclude the 16 eligible cases. Original observations stay in the table even when a focused repeat was better.

| Workloads | Cases per host | R | Python |
|---|---:|---:|---:|
| Outside the block | 8 | +1.4% | −5.6% |
| Unsupported | 16 | +3.3% | −0.5% |
| Partially supported | 20 | −0.5% | −5.8% |
| Existing optimizations | 24 | +1.1% | −0.6% |
| Long graphs | 6 | +1.5% | +3.2% |
| Bad or extreme final input | 8 | +0.5% | −1.7% |
| All large controls | 82 | +1.1% | −0.9% |
| Eligible combinations | 16 | −68.9% | −37.9% |

* On the small controls excluding the three long graphs, median added time was 3 µs in R and 1 µs in Python. The largest observed increases were 147 µs and 33 µs.
* Median additional planning time on the large controls was 1.0 µs in R and 0.7 µs in Python. Median recording differences were 1.8 µs and 0.7 µs. Retrying bad direct responses cost an extra planning pass and about 19 µs in R and 4 µs in Python. The maximum increase in sampled memory above the pre-call level on large controls was 0.07 MiB in R and 0.14 MiB in Python. Eligible panels could add about 2 MiB of scratch at four workers.
* All 32 larger eligible combinations ran faster. The largest repeatable concerns in the R parallel sweep were a mixed matrix-response case (+16.1%) and 80 transformed predictions (+8.2%). In [four additional alternating pairs](repeat.csv) on the wide design these were +0.2% and +1.0%. The latter was slightly slower in each pair. Some other cases remain variable, including long Python graphs and exceptional values produced inside expressions. Preserve the negative controls when evaluating future changes.

## Scope

The reference is bcdb4323, before the generalized planner. The candidate is the working tree in this repository. Both hosts ran the same classes of workload with 1 and 4 requested workers and matching OpenMP limits. OpenBLAS and MKL were requested to use one thread. Application workers may be capped by the package. The machine has eight physical cores. R was pinned to CPUs 0–3 and Python to 4–7. Runs can overlap on different cores and share memory bandwidth. No SQL workload was exercised.

The [paired results](results.csv) contain 150 comparisons per language across 503 × 8, 100,003 × 16 and 30,003 × 64 designs. The number of columns in the factor cases follows the formula rather than the dense width. The three long graphs use only the smallest and widest shapes. The two hosts use different random generators. Interpret comparisons within a host. The matrix of workloads includes ordinary eager calls, unsupported graphs, mixed eligibility, independent designs, multiple coefficient vectors, requested residuals, matrix responses, grouped summaries, quadratic forms, weighted and unweighted Gram pairs, factor interactions with integer and Boolean columns, 80 transformed predictions, 48 responses, and exceptional values at the last row.

## What changed during the investigation

* The [initial sweep](initial.csv) showed that packing independent dense projections and transpose products more than doubled serial Python time for the two-design example. They already have BLAS-ready columns. The planner now leaves independent dense matrix-vector products alone when there is no shared preparation or row arithmetic. A shared golden plan checks that decision. This supersedes the earlier two-raw-response dense panel timing in the production trial.
* A nonfinite or out-of-range response could waste a whole pass before retry. The executor now validates raw multipliers first. A [follow-up](extra.csv) found that the R host could still convert the entire integer design before this check. The [repeat](retest.csv) moves validation ahead of those conversions. With 30,003 × 64 integers at one worker the additional sampled working memory fell from 14.68 MiB to 0.016 MiB. Invalid values produced by arithmetic can still require a partial pass and retry.
* The pre-existing scalar row sum slowed down despite an unchanged plan. In the local optimized Python build the compiler spilled the extended-precision accumulator on each row after the interpreter gained multiple outputs. The short accumulation loop now lives outside the interpreter and preserves operand order. Inspection of this build showed the accumulator remained in a register. Weighted diagonal sums use independent partials like the existing block dot product, with possible rounding differences.

## How to read the data

Each timed cell is a median of seven warmed batches in a process, with more repetitions per batch for cheap calls. Builds alternate order. There are two pairs in R and four in Python. Each CSV row gives the median over processes for each build, the ratio of those medians, and the minimum and maximum paired ratios. A ratio above one is slower. Plan and recording times are measured in separate, instrumented calls, summed over the entire request and then summarized over five calls. Plan includes host serialization, the C planner and decoding. Recording times instrument graph additions. These timings include wrapper overhead. They should not be subtracted from wall times.

Peak is sampled whole-process resident memory in MiB, including the interpreter and data. Rise is the increase from the sampled pre-call value after garbage collection and allocator trimming. The Linux sampler polls every 250 microseconds plus scheduling latency and samples both endpoints. Short peaks can escape it. Cached memory, garbage collection and the previous workload affect both measures. These are sampled peaks rather than exact allocator high-water marks.

[sweep.csv](sweep.csv) retains the original measurements after the main fixes. Parallel R timings were contaminated by competing tests. The entire four-worker R stratum was replaced in results.csv by [isolated.csv](isolated.csv), with the final early input check. Serial R and Python timings predate moving that check across the binding boundary. The final targeted repeat covers R integer conversion. Earlier screens and the extra stress cases should be considered exploratory. R's heap is reset before timing in the final sweep. In particular an apparent slowdown for full Gram plus diagonal in the initial sweep did not reproduce under [isolated full Gram checks](full.R). The two builds' median times were 5.18 and 5.03 ms at 16 columns and 7.69 and 7.62 ms at 64 columns.

The comparison script checks sizes, missing counts and output sums between builds. These checks are useful for identifying accidentally different workloads. Detailed numerical behavior is covered separately by the package tests. There is no new runtime timing or fitted size threshold.

## Replay

From the repository root, with the project's Python virtual environment and R dependencies available, use a new directory. The benchmark requires Linux, glibc, taskset and a C compiler. Adapt the CPU sets in run.sh to the machine. Run each host separately to reduce interference.

```sh
d=$(mktemp -d)
g=notes/query-planner/guard
gcc -O2 -shared -fPIC -pthread "$g/rss.c" -o "$d/rss.so"
bash "$g/build.sh" "$d" base
bash "$g/build.sh" "$d" final
ROUNDS="1 2 3 4" bash "$g/run.sh" "$d" py final fresh
RESET_HEAP=1 bash "$g/run.sh" "$d" r final fresh
python3 "$g/compare.py" "$d" fresh "$d/fresh.csv"
bash "$g/extra.sh" "$d"
python3 "$g/compare.py" "$d" extra "$d/extra.csv"
```

[summary.py](summary.py) combines the archived sweeps and summarizes each family. It uses the median of the individual new-to-baseline ratios. Long graphs are separated even on small matrices.
