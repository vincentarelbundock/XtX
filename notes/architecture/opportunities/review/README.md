# PR 41 deletion review

**Keep the structural changes. Drop the new runtime FMA dispatch, four-column grouped traversal and fixed-block quadratic schedule.** Keep the QR screen under its [numerical assumptions](../qr.md). Several complete Python workloads still regress. This is not evidence of a general speedup.

## What the revisions mean

- Main is 4f94fb5e. Before is 65af0524 on PR 41. The later profiling documentation at 2af5623d leaves production identical.
- After in the raw files means the frozen initial implementation, including both SIMD experiments. Final (trimmed in the inventory) is the reviewed worktree. [candidate.patch](candidate.patch) reconstructs the original production candidate from final before synchronizing the host copies.
- The [first inventory](inventory.md) reviews the initial changes file by file. The [expanded counts](inventory.tsv) include the final decisions. These are physical lines including inline documentation, lexical conditional and loop counts, and repeated lines in qualifying exact five-line windows. They exclude synchronized core copies and all experiments. A zero clone delta cannot exclude semantic duplication.

| Production | Lines | Conditions | Loops | Short circuits | Numeric literals excluding 0–2 | Repeated lines |
|---|---:|---:|---:|---:|---:|---:|
| Main | 60,284 | 9,558 | 2,667 | 4,702 | 1,199 | 246 |
| Before | 57,428 | 9,233 | 2,371 | 4,540 | 1,076 | 122 |
| Initial candidate | 57,648 | 9,296 | 2,394 | 4,610 | 1,084 | 122 |
| Reviewed | 57,685 | 9,303 | 2,392 | 4,618 | 1,077 | 122 |
| Reviewed minus before | +257 | +70 | +21 | +78 | +1 | 0 |

The review removed 30 net lines from the reducer. The quadratic change added 15 lines. Validation of remote keys and the R layout changes together added 52. The reviewed tree is larger than the initial candidate. Relative to before, the QR factors 12, 32 and 8 bound accumulated arithmetic error. Other literal changes reflect adapter field counts and opcodes. The single R capacity guard reuses the native limit. No new timing cutoff survives.

## Generalization and correctness

- Ordinary products share row views and one checked reducer retry. Select columns before converting data so discarded columns cannot fail a narrow operation. Sparse structural zeros need a full-entry retry on nonfinite operands. Prepared calls retain their own strict contract. References to XTX_ROW_DECLINED fell from 22 to 20. Exceptional replay is still present.
- Independent factor axes describe the intended combinations explicitly. A missing combination is never evidence of nesting. Flat legacy positions and per-axis positions have different meanings. Both normalize to the existing term representation. Ordered row evaluation remains necessary for general contrast products.
- The same remote components now drive assembly, selected columns and prediction. Selectors can query individual factors. Coefficient products may still require the combined level domain. R omits scalar numeric slots already multiplied in SQL and checks capacity once before selecting the bounded grid fallback. Invalid or aliased explicit numeric keys could duplicate predictions or turn a finite result into NULL. The hosts now check key compatibility. Only offline validation and synthetic layout checks were run following this fix.
- The [profiling report](../../verification/results/threading/costs.md) justifies documenting BLAS thread contention. Keep the numerical checks and leave process-wide allocator and BLAS settings to callers.

## Performance decisions

| Candidate | Decision and evidence |
|---|---|
| Decode crossed indicators in row panels | Keep. Disabling just this eligibility in the initial candidate raises weighted Gram from 0.453 to 2.205 ms and grouped scores from 0.423 to 1.615 ms. A general contrast still uses the ordered reader. |
| Reuse mapped reductions for diagonals | Keep. The [isolated comparison](retry-diag.tsv) shows 1.71–1.83× gains on larger crossings and more on indicators and signed contrasts. Exceptional weights still need the general replay. |
| Preserve completed response batches | Keep. The existing batch loop returns its completed count. A decline in response 129 saves 3.51× on scores and 5.20× on projection. Finite controls are close. Early failure offers little gain. |
| Tile unweighted symmetric products | Keep. Sharing the checked rectangular schedule reduces rounding depth. At 128 columns turning off tiling raises 15.79 to 41.24 ms. At eight columns the gain is small. A whole-product BLAS call remains when a tile would exceed the workspace budget or cover all rows. |
| [QR screen](qr.md) | Keep. A complete 20 × 384 additive fit fell from 9.31 to 2.70 ms. Aliased and nearly dependent fits were flat. All 37 controlled and eight complete cases matched bitwise. There were no false accepts in 291 small gate comparisons. A decline runs the unchanged split. The proof assumes ordinary binary64 error bounds and gradual underflow. |
| [Four-column grouped traversal](simd-group.tsv) | Remove. Weighted 20,000 × 128 with 500 groups took 0.676× scalar time, but singleton groups took 2.30× unweighted and 1.49× weighted time with four times the scratch. No cache cutoff was added. |
| [Additional CPU dispatch](simd-fma.tsv) | Remove. Some dense predictions improved. The two-factor prediction rose from 0.101 to 0.126 ms with dispatch alone. One-factor logistic improved from 2.10 to 1.96 ms. The mixed gains do not justify another platform-specific implementation. The previous GCC/glibc clones remain. |
| [Sparse quadratics](quad.md) | Amend 3559a188. Reuse the existing checked reader only for a single unscaled, ungathered, unselected view. The original fixed block cost 2.61× on a four-thread 2,048 × 97 contrast. Limiting a block to the rows per worker reduced that ratio to 0.93. One-thread mixed and interaction cases took 0.55× and 0.66× baseline time. The 512-row result is inconclusive. |

## Complete workloads

Median milliseconds on one Linux x86-64 host. The Python rerun interleaved four fresh processes per revision with seven measured calls each, pinned to CPU 0 with one XtX and one BLAS thread. R used seven measured calls after three warmups on CPU 5. Setup is separate. Fits include repeated products and coefficient solves. Python uses Newton convergence and R uses five steps checked against glm.fit. WLS includes the solve. Prepared fits reuse one binding across steps. The [summary](summary.tsv) includes every workload, ablations and process memory changes.

| Workload | Main | Before | Reviewed |
|---|---:|---:|---:|
| Python 40k one factor, build | 1.046 | 1.099 | 1.229 |
| One-factor logistic | 1.408 | 1.983 | 2.128 |
| Two-factor logistic | 1.948 | 3.573 | 3.682 |
| Two-factor WLS | 0.210 | 0.435 | 0.473 |
| Two-factor prediction | 0.065 | 0.105 | 0.106 |
| Two-factor diagonal | 0.098 | 1.204 | 0.163 |
| Crossed weighted Gram | 0.099 | 2.154 | 0.468 |
| Crossed grouped scores | 0.378 | 1.608 | 0.402 |
| Dense Gram, 128 columns | 14.224 | 41.127 | 16.000 |
| Two-factor preparation | — | 0.210 | 0.209 |
| Two-factor prepared logistic | — | 3.846 | 4.011 |
| R 20k ordinary logistic | 4.849 | 6.060 | 6.033 |
| R ordinary grouped Gram | 1.505 | 0.651 | 0.622 |
| R prepared logistic | — | 2.831 | 2.859 |
| R prepared crossed Gram | — | 1.059 | 0.215 |

**Remaining regressions.** Python one-factor construction and fitting rose 12% and 7% against before. Two-factor WLS rose 9%. The prepared Python fit also regressed. These complete calls exercise several paths. No single ablation establishes a cause for the residual gap. Several improvements still trail main substantially. R prepared fitting has a different cost profile. Avoid extrapolating these results across platforms or thread counts.

[Remote timings](remote.tsv) cover main, before and the initial candidate on small local DuckDB data. Wide mapped prediction fetch took 41.07, 48.76 and 40.17 ms. Earlier revisions did not support native sum contrasts. Against equivalent CASE columns on the candidate, native weighted Gram took 4.28 versus 9.81 ms, while materialization took 208 versus 137 ms. The shared representation is justified by coverage. All supported outputs matched their references. These measurements predate the last validation and layout edits. No external database was used.

**Memory.** Reset Linux VmHWM before the first call of each phase. [Python](paired.tsv), [R](r-memory.tsv) and remote rows record initial RSS, peak RSS and growth in KiB. The one-factor Python build grew by 2,474 / 3,584 / 3,638 KiB and execution by 1,052 / 802 / 834 KiB. R construction grew by 25,164 / 23,160 / 23,144 KiB and logistic execution by 1,316 / 972 / 940 KiB. Process peaks include the interpreter, input and earlier retained pages. Zero growth can reflect reuse. R memory was collected separately from timings.

**Attempts to break the changes.** [stress.py](stress.py) passed 1,488 comparisons including reordered, shared and empty partitions, exact cancellation, nonfinite sources and weights, repeated selective evaluation, a 50,000 × 50,000 logical grid with five outputs and highly unbalanced groups. [saturated.py](saturated.py) checks 227 observations, 221 columns, three absent cells and exact cancellation. The QR probes include near-collinearity, rank loss and borderline acceptance. [layout.R](layout.R) checks malformed levels and component alignment offline.

See [reproduction instructions](reproduce.md) for the run order, raw data and controls.
