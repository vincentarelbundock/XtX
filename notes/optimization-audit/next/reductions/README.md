# Parallel grouping of raw matrix columns

**Keep the current split.** Eliminating the one-column choice by always splitting rows used up to 16 MiB more scratch and sometimes doubled execution time. A general two-dimensional grid improved throughput for tall narrow inputs but failed the existing bitwise test. A separate strategy preserved order and improved typical narrow cases at the cost of extra synchronization and severe alignment-sensitive regressions. No production files changed.

## What each alternative does

The [shared C function](../../../../c/src/groups.c#L94) sums an n × k matrix into G × k groups. The experiment runs the same input and reduction loops under five policies.

* **base** partitions one column into row chunks, combining in worker order. With multiple columns, each worker owns whole columns and writes directly into the result.
* **rows** uses row chunks for all widths. Every additional partition needs a G × k output. A second layer of partial sums can require additional storage.
* **axis** computes both worker counts using the existing work, scratch and merge guards. Rows win only when they enable a larger team.
* **grid** partitions columns first and uses remaining capacity to split rows. With four requested workers, two columns can each split in two. Three columns still use three workers. Worker batches use one flat parallel loop. Each extra row partition needs another G × k output.
* **ordered** adds a [prototype](ordered.c) for multiple columns with spare workers. It runs consecutive intervals of the existing two-level summation in parallel and folds partial results in serial order. Every wave joins the team. The test provides a callback. A production version would need null-hook handling and bounded interrupt gaps for large intervals. For a given team the maximum extra table space beyond the first is (row partitions − 1) × G × k doubles.

## Elapsed time and memory

[Main sweep](results.csv) includes both layouts, one to eight columns, one, two and four requested workers, 4,099 to 4,000,001 rows, and random, clustered and skewed groups. Counts below include only cases where the team partition changed. The time is the sum of one median per such case. Extra bytes include all tracked C scratch, excluding caller inputs, outputs and OpenMP runtime allocation. The compared cases differ by policy, so read each row separately.

| Policy | Changed / 118 | Faster | Base → candidate, ms | Peak extra scratch |
|---|---:|---:|---:|---:|
| Rows | 72 | 37 | 251.36 → 290.69 | 16 MiB |
| Axis | 30 | 26 | 72.75 → 47.40 | 4 MiB |
| Grid | 18 | 17 | 41.18 → 29.31 | 2 MiB |

For 1,000,003 rows, eight row-major columns and 131,072 random groups, splitting rows used three workers instead of four and took 29.51 instead of 12.82 ms. In the [additional group-count sweep](extra.csv) the grid won 16 of 28 changed schedules and the axis choice won 28 of 40. Four requested workers here span two physical cores and their SMT siblings. Repeated timings on more physical cores would be necessary before optimizing a particular team size.

## Numerical behavior

The [existing Python test](../../../../python/tests/test_group_kernels.py#L30) requires multi-column sums to match the independent serial sums bit for bit. On [its seed-42 inputs](fixture.csv), two columns, 40,003 rows and 17 groups, the row and axis policies changed 32 of 34 doubles and the grid changed 30 in each layout. The ordered prototype matched all 34. This is about the order of summation, even for ordinary Gaussian values.

[Accuracy checks](accuracy.csv) compare 48 cases against a binary128 reference and the baseline. Row and axis splits changed bits in 46 cases, grid in 24, ordered in none. Maximum absolute deviations from binary128 under ordinary signed inputs were 1.22e−12 for base and 2.84e−12 for axis. Under cancellation with unit values between 2⁵⁴ and −2⁵⁴, the worst errors were 2,047 and 2,049. The ordered prototype preserves the current errors.

## Why the ordered prototype remains experimental

In the [targeted narrow sweep](ordered.csv) ordered won all 26 cases where the team assignment changed. Their summed time fell from 187.59 to 129.71 ms. For 1,000,003 row-major rows, two columns and 17 groups, the median fell from 2.53 to 1.28 ms. However, the [small group stress test](small.csv) and [repeat](repeat.csv) showed worst losses of 9.50 and 12.33 ms. The affected inputs had four million rows. Rankings changed across runs.

[Controlled alignment](alignment.csv) explains some variability. With four groups and two columns, each output column occupies 32 bytes. Starting the output at a 64-byte boundary puts both columns in one cache line. Moving it 32 bytes separates them. For 1,000,003 column-major rows the base median fell from 4.80 to 1.02 ms after this move, consistent with false sharing. The ordered variant still took 7.05 ms with that offset. A general improvement would need to avoid both cache-line contention and repeated barriers while retaining the serial sequence. No machine-specific padding rule is supported by these results.

## Reproduce

Run in this directory with GCC, OpenMP and Python. The fixture also needs NumPy. Choose CPU IDs suited to the host. [run.py](run.py) compiles the policies in a temporary directory. [study.c](study.c) rotates the starting policy in each round, times the raw C entry point including code validation and allocation, checks every timed result against exact integer-valued sums and emits medians after one warmup. Layout 0 means random groups, 1 means clustered and 2 means skewed. Accuracy patterns 0, 1 and 2 correspond to signed values, constant 0.1 and cancellation.

```sh
out=$(mktemp -d)
taskset -c 2,3,10,11 python3 run.py 7 > "$out/results.csv"
taskset -c 2,3,10,11 python3 run.py 11 extra > "$out/extra.csv"
taskset -c 2,3,10,11 python3 run.py 7 extra ordered > "$out/ordered.csv"
taskset -c 2,3,10,11 python3 run.py 5 extra ordered small > "$out/small.csv"
taskset -c 2,3,10,11 python3 run.py 9 extra ordered small > "$out/repeat.csv"
taskset -c 2,3,10,11 python3 run.py accuracy > "$out/accuracy.csv"
taskset -c 2,3,10,11 python3 run.py alignment > "$out/alignment.csv"
taskset -c 2,3,10,11 python3 run.py fixture > "$out/fixture.csv"
python3 score.py "$out/results.csv"
```

Timing differences for identical schedules are noise or layout effects. Other studies ran concurrently on separate CPU masks on this machine. OpenMP startup, cache activity and system load all affect the measured values.
