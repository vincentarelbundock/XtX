# Grouping with the same accuracy checks for every local sum

**Both languages met the numeric-key target.** For one million rows and
100,000 shuffled groups at one thread, passing keys directly took 0.98
times as long in R and 1.00 times as long in Python as building a grouping
and summing in the same call (14.85 and 13.03 ms). The target was at
most 1.5. Reusing the grouping saves the cost of coding, but the checked
arithmetic itself can cost more than on main.

[Two rounds](results/checked-groups.tsv) compare main (`4f94fb5e`) with
`b70041bd` on the same host. Each entry below averages two medians of
five warm calls, in milliseconds. The second round reversed build order.
See [method and limits](PROFILING.md). The three numeric columns have
exactly representable small values. These times exclude difficult
cancellation. [Random continuous inputs](SCHEDULE.md) also exercise the
scheduler, and [separate checks](PROBES.md) cover catastrophic cancellation.

## Coding and execution

Each pair reads **main → current**. Raw includes coding the numeric keys.
Coded sum, mean and weighted mean start from a live grouping.

| Language | Threads | Key order | Raw sum | Coded sum | Mean | Weighted mean |
|---|---:|---|---:|---:|---:|---:|
| R | 1 | Sorted | 23.43 → 15.33 | 2.30 → 9.74 | 4.53 → 10.30 | 11.99 → 16.63 |
| R | 1 | Shuffled | 32.95 → 14.49 | 3.06 → 5.24 | 5.56 → 5.80 | 10.18 → 10.22 |
| R | 4 | Sorted | 23.25 → 11.13 | 1.93 → 4.84 | 3.80 → 5.39 | 11.96 → 9.78 |
| R | 4 | Shuffled | 33.47 → 12.95 | 1.99 → 3.38 | 4.48 → 4.09 | 10.43 → 6.95 |
| Python | 1 | Sorted | 29.15 → 9.29 | 24.55 → 4.85 | 26.65 → 5.22 | 27.30 → 13.54 |
| Python | 1 | Shuffled | 35.19 → 13.01 | 26.01 → 4.01 | 28.20 → 4.33 | 29.92 → 8.19 |
| Python | 4 | Sorted | 29.15 → 7.11 | 24.34 → 2.55 | 26.28 → 2.84 | 27.13 → 6.70 |
| Python | 4 | Shuffled | 34.89 → 11.76 | 26.21 → 2.01 | 27.53 → 2.60 | 30.26 → 5.43 |

- The R coded sum lost speed in every row. The largest loss was 4.23×
  for sorted groups on one thread. The [earlier descriptive sum](GROUPS.md)
  could drop the 1 in `2^60, 1, -2^60`. Both local interfaces now return 1.
- On main the cost of a Python indicator product depended heavily on
  whether its input was an array or a design. For shuffled numeric keys
  at one thread, the array took 1.90 ms and the design 26.86 ms. The
  checked implementation took 4.00 and 3.97 ms, respectively. Comparing
  only to main's slower route would hide the slowdown on the array route.
- At one thread, shuffled factor keys passed directly to an R sum went
  from 90.77 to 10.97 ms and strings from 263.90 to 29.09 ms. Python
  took 5.69 ms for factors and 122.97 ms for strings, down from 28.12
  and 144.80 ms.
- The threefold speed target for standard deviations remains unmet in
  general. On shuffled numeric keys at one thread, R went from 30.29
  to 30.82 ms and Python from 99.07 to 26.41 ms. Sorted keys gave 21.19
  to 17.13 and 17.95 to 14.34 ms. The [one-pass experiment](variance/README.md)
  failed its accuracy check without extensive replay.

## Sharing membership

At one thread, binding a compiled score to an owned matrix took 10.17 ms in R and
8.87 ms in Python with shuffled numeric keys, versus 0.120 and 0.006 ms
with the existing grouping. Each grouping retained about 5.2 MB.
With the grouping kept alive, the additional binding retained 0.80 MB in
R and 1.1 kB in Python. With raw keys the binding retained about 4.8 MB
in each. These host measurements exclude untracked native storage.
Creating the owner once cost 5.59 and 1.54 ms and retained 24 MB.
Running the prepared score took 7.31 and 6.16 ms at one thread and
3.83 and 3.31 ms at four.

## Narrowing the input

[Separate runs](results/group-width.tsv) selected columns 256, 3, 256
and 2 in that order from 100,000 rows with 20,000 groups. Each result
has 80,000 entries. Computing the full result first would produce 5.12
million entries. The tests built the independent four-column reference
after sampling memory.

| Language | Threads | Dense | Treatment contrasts | Sum contrasts |
|---|---:|---:|---:|---:|
| R | 1 | 22.77 → 2.79 | 25.45 → 4.50 | 30.32 → 5.29 |
| R | 4 | 11.84 → 2.52 | 25.44 → 3.57 | 30.52 → 4.24 |
| Python | 1 | 15.02 → 2.46 | 17.18 → 3.78 | 23.63 → 4.48 |
| Python | 4 | 7.16 → 1.89 | 16.96 → 2.22 | 24.10 → 3.23 |

The arrows compare `6119ca2d` → `b70041bd`, one process per case
and build, median of five calls after warmup. The two builds were timed
at different points in the study. At one thread the process high-water
mark rose during the treatment case by 78.5 → 9.8 MiB in R and 79.1 →
2.6 MiB in Python. At four threads the current increases were 29.2 and
6.9 MiB. Construction can set a high initial peak. A zero increase does
not imply zero allocations. Use [group_width.R](group_width.R) and
[group_width.py](group_width.py) with arguments for threads, repetitions
and layout (`dense`, `treatment`, `sum`) and the same environment as
[the grouped comparison](PROFILING.md).
