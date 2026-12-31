# Selected numeric products at the BLAS panel limit

**Retain the guard for now.** Relaxing it slowed 40 of 41 affected k × 1 cases. At the boundary the reduction dimension in BLAS is just one row. Packing no longer amortizes its own cost. This finding supports a scratch limit but gives no evidence for a particular cache size.

[xtx_rows_gram_sel](../../../c/src/rows.c) computes the required width as na + nb, except when an unweighted symmetric output can share one panel. A k × 1 output therefore crosses the 65,536-value target between k = 65,535 and k = 65,536. Eligible numeric columns resolve to source pointers once. The packed path copies those columns in request order, checks their range, applies any weights to the left, then calls DGEMM with leading dimensions nblock, nblock and na. The ordered numeric path reads the source pointers directly into one left row and loops over right values. Both retain the selection and fallback scratch. Neither path borrows an original contiguous array as a complete BLAS matrix.

The [temporary build](selected-build.sh) compares three modes on 59d5eb00. Mode 0 is current. Mode 1 lifts the workspace limit but keeps the int width guard needed by dense_block_rows. All other checks, including interrupt work and grouped or indexed rows, stay fixed. Mode 2 bypasses packing entirely. The experiments exercise the native host bindings directly, outside graph planning.

| Selected product, one worker | Current ms | Without cap ms | Ordered ms |
|---|---:|---:|---:|
| R, 8 rows × 65,535 | 2.09 | 2.16 | 1.18 |
| R, 8 rows × 65,536 | 1.11 | 2.19 | 1.08 |
| R, 32 rows × 65,536 | 14.02 | 22.08 | 14.98 |
| Python, 8 rows × 65,536 | 1.34 | 2.80 | 1.51 |
| Python, 64 rows × 65,535 | 46.70 | 49.34 | 28.37 |
| Python, 64 rows × 65,536 | 23.01 | 39.79 | 21.26 |

[56 R cases](selected-r.csv) and [47 Python cases](selected-python.csv) compare widths from 4,095 to 65,537 in R and up to 131,071 in Python. They include repeated columns from eight sources, distinct numeric columns, signed weights and requests for one or two workers. R uses 65,537 source columns in its distinct cases. Python uses exactly k. Each time is the median of five shuffled repetitions after warmup on CPUs 14 and 15. Among the cases where lifting the cap changed the route, 19/20 in R and 21/21 in Python were slower. The median uncapped/current ratios were 1.63 and 1.57 respectively. Identical routes can still exhibit substantial timing variation.

[Native R traces](selected-r-trace.csv) and [Python traces](selected-python-trace.csv) align row by row with each timing file and record actual chosen workers, block rows and allocated panel bytes outside timing. Repeated-column cases can remain serial. With k = 65,536, mode 1 adds 524,296 bytes of panel per worker. With k = 131,071, two workers add 2 MiB. At a minimum block size of one the allocation grows directly with width. The largest sampled within-call RSS increases across affected cases were 3.59 versus 3.59 MiB for R and 6.53 versus 6.53 MiB for Python. Warm allocator reuse and the 250 µs sampling interval make RSS insensitive to some of these additional allocations. The native byte counts describe the extra panel alone.

All products agreed with their dense reference to tolerance 1e−10. The maximum absolute differences between modes and current were 1.43e−14 or less in R and 2.49e−14 or less in Python. R checked identical repeat results. Python checked repeatability of the maximum deviation from current. The numerical tests do not claim bitwise equivalence across routes.

## Could we remove one-row BLAS altogether?

For k × 1, unconditional ordered execution improved 31/36 R and 21/26 Python cases where it changed execution. The [direction sweep](selected-directions.csv) tests both orientations and narrow widths 1, 2, 8 and 32, at combined widths 65,536 and 65,537. In all sixteen width-one comparisons ordered execution beat uncapped packing. However, when the right operand had 32 columns, ordered execution lost six of eight, with median ordered/packed time 1.22. Blanket suppression of one-row panels has a real downside. An additional shape cutoff would move the decision elsewhere. A future alternative worth testing is a direct strided product on contiguous selections, avoiding packing by construction.

## Replay

Run `bash notes/query-planner/panels/selected-run.sh "$(mktemp -d)"` from the repository root on Linux with the project's build dependencies. Change the CPU mask for another host. The [R](selected.R), [Python](selected.py), [orientation](selected-directions.py) and [summary](selected-summary.py) scripts regenerate the CSVs. The build only modifies the temporary export.
