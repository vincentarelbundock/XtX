# R planner cleanup (a79j)

The largest waste was a search for response labels. For a shared expression such as `h <- h + h`, the numerical planner reuses the previous value. The label search followed both paths back to that value. Repeating the update twelve times produced 4096 paths to a single initial prediction. With ordinary arrays the panel code then discarded the label it had searched for.

## Decision inventory

| Candidate | Decision and evidence |
|---|---|
| Plain panel response labels | Remove the recursive lookup. This path already restores both axes from the original matrix and ordinary right operand, and has its own guard for labels on deferred inputs. The isolated change took the 12-update case from 25.84 to 0.77 ms. |
| Structured response labels | Visit each deferred node once per lookup in the existing left-to-right order. A repeated visit can only follow an unsuccessful search since the first label ends the search. Keep the visited set local so later materialization can supply fresh labels. The isolated change took the wrapped case from 26.04 to 1.03 ms. |
| Repeated output traversal | Pass the root IDs already collected by the runner into plan construction for explain and compression. The default argument still supports standalone inspection. Force the roots before sizing state because an unevaluated result may add nodes. An initial attempt without this ordering failed a contraction test. |
| Single-use row destination wrapper | Inline the destination filtering at the call site. Keep the mask that drops absent destinations. The isolated change was within 2% on the two row-program sizes. |
| Ordinary terminal recording | Keep the [deferred record path](../speed/deferred/README.md). It avoids scheduling an isolated host expression and still permits later graph extension. |
| Plain and design axis restoration | Retain the distinct naming contracts. An unlabeled base product can have NULL dimnames while a design result can carry two empty axes. A two-argument self-product can also have different BLAS rounding from a one-argument Gram. |
| Tile opt-out and refusals | Retain the option used by dispatch tests to compare ordinary execution, and the per-step refusal paths. A failed selection can still share a diagonal pass while invalid indices need ordinary R semantics. A failed stream can still contract a materialized left operand. |
| Internal diagonal and prediction operations | Retain the internal numerical operations used by the operator preconditioner, design methods and factor-based prediction. They are absent from the public R exports. Removing these consumers would change storage or evaluation order. |
| Thresholds | No numerical cutoff is required for these edits. Cache entry count and expression-size limits bound retained R code. The selection scratch limit caps materialization. Neither is a redundant graph scheduling path. |

The [patch](r.patch) changes 20 production lines in and 16 out, a net increase of four. It removes one helper, one redundant root traversal per explain or compressed request and the plain-panel label search. It adds one visited-node branch to prevent repeated traversal in the paths that need labels. Fifteen regression-test lines cover ordinary and wrapped matrices with vector and labeled matrix coefficients. The isolated package passed 1534 focused checks covering graph, block, tile, fuse, explain and plan behavior. All four new comparisons also passed.

## Coupled results

Medians in microseconds, with one worker. The first two rows are deliberately adversarial shared graphs. The explain case returns a plan for 500 references to one result. The remaining cases include capture, planning, execution and result restoration.

| Workload | Baseline | Combined |
|---|---:|---:|
| Plain shared graph, 32 × 8 | 25841 | 946 |
| Wrapped shared graph, 32 × 8 | 26039 | 777 |
| Explain, 32 × 8 | 1998 | 1180 |
| Plain panel, 32768 × 32 | 1038 | 1022 |
| Wrapped panel, 32768 × 32 | 1043 | 1055 |
| Factor interaction panel, 32768 rows | 506 | 512 |
| Ordinary Gram, 32768 × 32 | 1151 | 1156 |
| Weighted rows, 32768 × 32 | 2787 | 2756 |

The larger ordinary controls were within 3% in both [one-worker](r-1.csv) and [four-worker](r-4.csv) runs. The [peak RSS probe](r-memory.csv) on the 32768 × 32 shared graph recorded 236152 KiB before and 199132 KiB after, including R, loaded packages and a warmed short graph. This single process-level high-water measurement is sensitive to R garbage collection.

## Replay

Use separate installed R libraries from immediately before and after [r.patch](r.patch). From this directory, run `bash r.sh /path/to/base/library /path/to/new/library`. The script uses Linux taskset, procfs and the R package microbenchmark. It confines all execution to CPU 2. With one and four requested XtX workers, OpenMP and BLAS environment defaults stay at one. These are dispatch checks under fixed CPU affinity, not parallel scaling measurements.

[r.R](r.R) swaps the affected functions in an isolated R process with the same inputs and numerical library, checks output equality and randomizes order within each of 17 rounds, or five rounds for the shared graphs. Isolated columns show the single relevant change for each targeted case. Other rows compare the combined implementation only. [r-memory.R](r-memory.R) runs each package in a fresh process.
