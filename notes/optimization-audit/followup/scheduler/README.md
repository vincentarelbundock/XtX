# Worker selection for row reductions

[Temporary build](build.sh) · [Sweep](run.R) · [Repeated calls](loops.R) · [Per-case results](scores.csv) · [Loop timings](loops.csv)

The existing [scheduler](../../../../c/include/xtx_core.h) reduces the requested team until three tests pass. Per-worker work must reach 8,192, the extra accumulator entries must fit one worker's share of work, and the extra accumulators must fit 256 MiB. That last test excludes auxiliary arrays. The experiment varies only worker selection. It leaves merge partitioning, interrupt frequency, crosstabs, the summation interval, and their test setter alone.

## What is actually counted

The [selected product](../../../../c/src/rows.c) first drops unneeded terms when alignment permits. Ordinary unused scalar columns therefore do not affect the scan estimate. Retained multi-column terms can still cost their entire width. The direct numeric rectangular loop instead visits the selected pointers and updates a × b outputs. Repeated selectors can make the number of updates much larger than the number of terms. Even for distinct columns, the original scheduler charges for one term scan per row while a direct symmetric product charges for two arithmetic operations per upper-triangle entry.

The diagnostic build records the actual C scheduling decision. Each case tests six policies, plus a one-worker reference. All keep both merge and memory tests.

| CSV policy | Change from base |
|---|---|
| no_floor | Remove the 8,192 scheduling test alone. |
| products | Charge 2ab for direct numeric rectangles and keep the 32 fixed units. Symmetric direct work stays at a(a+1) + 32. |
| no_fixed | Remove the 32 units from scan-based estimates. Leave direct symmetric estimates alone. |
| both | Count direct products and remove fixed units from both direct and scan estimates. |
| all | Apply both changes and remove the floor. |

The 32 also supplies the work denominator in Jacobian partial summation and contributes to interrupt accounting. Changing it in all three places would confound numerical differences with scheduling. See the [summation study](../sums/README.md).

## Method

Run `bash notes/optimization-audit/followup/scheduler/replay.sh "$(mktemp -d)"` from the repository root on Linux. Adjust CPU masks to local topology. The raw data for [two](2.csv), [four](4.csv) and [eight](8.csv) requested workers include all six choices. Each distinct selected team was timed once per randomized round. Identical schedules share a measured time. Times include the R call into the compiled entry point, Jacobian construction and allocation. Differences in short calls are especially noisy. Every policy was checked against serial at tolerance 1e−9. The worker count records the choice in C, without independently measuring the team OpenMP supplied.

The sweep covers eight heights from 32 to 131,072, continuous numeric selections, mixed continuous, logical, integer and categorical predictors with interactions, one and four responses, grouped and ungrouped reductions. Gram names give left width, right width (zero means symmetric), then a flag for weighted 16-group work. The final nine cases use 16 × 32 weighted rectangles with 64, 512 or 2,048 groups to stress output replication. Seven rounds use adaptive repetition within each round. The separate fixed-loop experiment runs 10,000 calls five times per policy.

## Results

All 151 cases passed at each worker limit. Maximum absolute deviation from serial in the main runs was 8.74e−11 or less. These finite inputs do not test extreme cancellation. The first 142 cases yielded the following numbers of changed worker counts, with faster medians among changed cases in parentheses.

| Change | 2 requested | 4 requested | 8 requested | [8 repeated](repeat8.csv) |
|---|---:|---:|---:|---:|
| Remove the floor | 24 (5) | 35 (13) | 43 (17) | 43 (19) |
| Count direct products | 9 (3) | 21 (11) | 31 (13) | 31 (11) |
| Remove the fixed scan cost | 26 (15) | 30 (13) | 44 (26) | 44 (28) |

**8,192.** The largest increase from removing the floor alone among these cases was 74 µs or less. No large-output holdout changed. In contrast, removing the check slowed all eight fixed-loop medians in both runs. For 2,048 rows and eight requested workers the grouped vector sum went from 27.5 to 59.7 ms for 10,000 calls, then 27.5 to 55.8 ms [on repeat](loops2.csv). The second run used 29 versus 410 ms of process CPU time. OpenMP waiting threads can contribute to process CPU even during serial regions. The extra latency is only about 3 µs per call. Deletion removes one comparison and keeps the constant in other uses. Keep the common floor without further tuning.

**32.** Removing the fixed scan charge alone moved the 32,768-row, 2,048-group holdout from two workers to one at all requested limits. That lost 7.79 ms with eight requested on the first pass but only 0.49 ms on repeat. Other workloads gained from smaller teams. The direct arithmetic is known, while sparse row enumeration costs range widely. Avoid a new fitted constant. Preserve the summation denominator independently.

**Direct rectangles.** At eight requested workers, charging for products raised the 131,072-row, 2,048-group holdout from three to eight workers. Time fell from 30.18 to 22.36 ms and from 32.08 to 22.73 ms on repeat. Each accumulator is 8 MiB, so this consumed 40 MiB more in additional worker outputs. For 4,096 rows and 512 groups, raising the worker count from one to four cost 1.47 and 0.52 ms. The 2ab estimate compares arithmetic to the number of extra doubles while omitting initialization and combine traffic. Do not simply substitute it everywhere. Account for the eventual packed loop's panels and actual reduction volume.

The repeated sweep used the same commands as eight workers and loops in replay.sh. Score it with `python3 score.py repeat8.csv`. The main runs overlapped other activity on the machine. The repeated sweep followed the other kernel timings. Prefer the direction of robust differences over the exact times.
