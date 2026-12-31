# Reduction scheduling and default workers

Investigated g63c, 5c6j and kbft against 59d5eb00 on one Linux host. **Keep the existing policies for now.** These trials give evidence for a minimum amount of work per worker, but do not establish that 8,192 or 32 is optimal. No new cutoff or hardware detection is recommended. The [earlier worker study](../../optimization-audit/thresholds/threads/README.md) covers larger CPU allocations.

## What controls what

* In [xtx_core.h](../../../c/include/xtx_core.h), xtx_reduce_threads caps T by independent units. It then requires work/T ≥ 8,192, (T−1) × accumulator length ≤ work/T, and at most 256 MiB for additional double accumulators. The last two guards remain active in every experiment. The first threshold also controls slices of the final merge, but these slices were left unchanged. [groups.c](../../../c/src/groups.c) uses the same scale to schedule a crosstab. [rows.c](../../../c/src/rows.c) multiplies it by 1,024 for interruption batches. Changing the public test setter would conflate those four effects.
* The Jacobian estimate adds 32 per scan to existing term work. A term already records one visit plus factor count and numeric widths, including columns read on all-zero rows. Restriction to needed terms recomputes the sum. Cross-products, diagonals, Gram actions, selected blocks and scattered pairs consult variants of this estimate. Some direct numeric pair requests already use two entries per pair. Before a scan there is no exact count of nonzero entries. During a scan the kernels can charge actual emitted entries, selected pairs and products against interrupt budgets. A separate use of 32 controls the number of rows between partial-sum flushes via xtx_sums_new.
* R [design_threads](../../../r/R/threads.R) and Python [n_threads](../../../python/src/XtX/_options.py) use the shared xtx_threads. Missing requests start from half the available OpenMP limit rounded up. An unset OMP_NUM_THREADS also allows the Linux CPU quota to cap this default. Explicit zero means all, fractions round up, positive counts clamp to the maximum. OpenMP availability, OMP_NUM_THREADS and OMP_THREAD_LIMIT matter. In a fork both bindings fall back to one. Neither host counts reliable physical cores dynamically.

## g63c and 5c6j

[Fixed grouping](fixed.c) uses exactly four contiguous chunks and the same serial merge even when only one worker executes them. An eight-bin sum fits in one polling interval. Every timed result was bitwise identical. With a passive OpenMP pool and 128 rows the median cost rose from 0.28 to 14.73 µs when four workers could start. At 8,192 rows it rose from 5.76 to 16.59 µs. See [fixed.csv](fixed.csv). This synthetic control isolates team overhead. Once real kernels choose a different T, partition boundaries can change.

[Diagnostic builds](diagnostic.py) hold merge slicing, crosstab scheduling, interrupt accounting and within-partition summation policy fixed for modes 0–3. Mode 0 is current. Bit 1 removes only the minimum share check. Bit 2 removes the fixed 32 from the scheduling proxy, keeping the existing scans, response counts, storage and merge costs. No input rescan is introduced. The selector logs its last choice. The modes are experimental and never shipped.

| Host and change | T changed | Faster among changes | Sum of median wall changes, µs | Sum of estimated CPU changes, µs | Largest height affected |
|---|---:|---:|---:|---:|---:|
| R, remove floor | 21/70 | 2 | +84 | +386 | 16,384 |
| R, remove 32 | 17/70 | 6 | +50 | −303 | 8,192 |
| R, both | 20/70 | 1 | +104 | +299 | 16,384 |
| Python, remove floor | 11/42 | 0 | +107 | +134 | 512 |
| Python, remove 32 | 12/42 | 6 | −19 | −78 | 8,192 |
| Python, both | 8/42 | 0 | +80 | +110 | 512 |

These are sums of one observation per affected shape and operation, not predictions about workload mix. Small single-call losses were common and the repeated-call tests show how they accumulate. The 32-free selector tended to buy CPU time by sacrificing latency. There was no consistent long-workload benefit. No policy changed the team for 65,536 or 262,144 rows. An unchanged schedule has no expected speedup.

The [R trials](r.csv) and [Python trials](python.csv) used 128–262,144 rows and one or four workers. [R](profile.R) covers direct grouped sums, numeric, factor interaction, integer and Boolean terms, a combination of two designs, grouped matrix responses, repeated columns, sampled rows and cross-design selected Grams. [Python](python_profile.py) covers the common row reductions and a full row Gram. The harness compares each result with one worker, then checks bitwise repeatability at a fixed setting. Timings are medians across five shuffled batches. CPU time per call is accumulated across repeated calls and particularly coarse for R. [RSS sampling](../guard/rss.c) includes both host and native memory. Largest observed within-call increases by mode 0/1/2/3 were 4.09/4.09/4.10/4.09 MiB in R and about 0.09 MiB in Python. A warm heap and 250 µs sampling interval can conceal short allocations. The CSV files also retain whole-process peaks.

### Numerical grouping and interruption

On 1,048,576 rows the independent bit 4 removes 32 only from interrupt charging. Bit 8 substitutes actual accumulator length as the work argument in the partial-sum formula. That makes the interval one 2,048-row block regardless of width. Mode 14 combines those two experiments with the scan-only scheduler. The adversarial response is 1e16, then ones, then −1e16. The exact sum is 1,048,574. The wide case sends every observation to the first of 65,536 possible groups.

| Wide case, one worker | Median ms | Absolute error | Polls | Largest observed gap ms |
|---|---:|---:|---:|---:|
| Current | 6.95 | 262,142 | 7 | 2.88 |
| Remove poll allowance | 7.67 | 262,142 | 3 | 3.31 |
| Flush every block | 16.86 | 2,046 | 511 | 0.86 |

A narrow single accumulator already flushed every block. Its absolute error was 2,046. The wide example highlights a genuine numerical weakness in infrequently flushed sparse accumulators. Increasing the flush rate visits thousands of unused entries. At four workers the wide case's sampled RSS increase doubled from about 2 to 4 MiB. This deserves a separate numerical investigation before touching arithmetic grouping.

[Signal checks](guards.py) sent a timer signal three milliseconds into a 4,194,304-row grouped reduction. All 20 calls unwound successfully. [Median delivery delays](interrupts.csv) were 47.2 ms under the current policy and 49.0 ms without the fixed poll allowance. Python throttles host signal checks to 50 ms in _core.c. R's measured gaps include both call boundaries and the master thread's interrupt checkpoints. They estimate opportunities for cancellation rather than actual signal delivery.

## kbft

[Python](default.csv) and [R](default_r.csv) measured 25 ridge fits per configuration using a 262,144-row continuous, integer, Boolean and factor-interaction design. Fits were checked against the explicit dense system before timing. These are whole-fit timings including the solve. The two-session runs synchronized separate host processes before each policy. The physical-core request used distinct package/core pairs from Linux topology within the mask. CPU IDs 8 and 9 share cores with 0 and 1. Each process had access to the entire indicated mask.

| One session, BLAS requested 1 | Serial ms | Current ms | All ms | Physical ms |
|---|---:|---:|---:|---:|
| R, four physical | 5.05 | 4.32 | 4.45 | 5.04 |
| R, two physical with SMT | 5.08 | 4.53 | 3.96 | 4.49 |
| R, two physical | 8.20 | 7.55 | 7.60 | 7.57 |
| Python, four physical | 5.07 | 3.71 | 4.27 | 4.54 |
| Python, two physical with SMT | 3.57 | 1.81 | 2.57 | 2.70 |
| Python, two physical | 2.79 | 2.70 | 2.83 | 2.85 |

In restricted sets several policies deliberately request identical teams. Their variation reveals substantial noise. The two-session SMT Python run achieved 597 fits/s at the default and 545 with all logical workers. All requested eight total workers for four logical CPUs. In R the same comparison gave about 178 and 172 fits/s based on the slower session. Per-session CPU time was about 9.84 and 9.60 ms respectively. On four physical cores the concurrent Python run instead favored all by 430 to 400 fits/s. No policy consistently dominated.

The scripts also requested two BLAS threads, recorded CPU and process peak memory, and verified the fork limit. Python checks the exposed BLAS setting before and after each batch. This does not count internal BLAS teams. The R OpenMP BLAS does not expose the package's pthread OpenBLAS control. OPENBLAS_NUM_THREADS alone is insufficient to guarantee one thread on this host. The tests retain each user's explicit controls unchanged. The dedicated fork check loads only the Python native module while the parent has a single thread. The full Python process skips fork when helper libraries have already started threads. Other operating systems, CPU quotas and other BLAS implementations remain untested.

## Replay

Run `bash notes/query-planner/scheduling/run.sh "$(mktemp -d)"` from the repository root. The scripts need the local R and Python build dependencies, Linux procfs, CPU masks as above, and an OpenMP toolchain. Adapt CPU masks and physical topology labels before using another host. The build uses a git archive and diagnostic changes only inside the scratch directory. The harness rewrites the CSVs in this directory.
