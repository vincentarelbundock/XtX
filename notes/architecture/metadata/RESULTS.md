# Design storage and grouping results

**Keep the checked arithmetic.** The clearest improvements came from
doing less work on the same calculation. Reuse membership and validation,
keep only reachable cells, and narrow columns before evaluating them.
The [contracts](../CONTRACTS.md) allow a different addition order while
retaining accuracy, repeatability at fixed settings and stable common
outputs when more answers are requested.

The [storage specification](../SPEC-design_matrix_metadata.md#status-against-the-storage-proposal)
tracks the seven acceptance criteria. Main here means `4f94fb5e`.
The current measurements use `b70041bd` in both bindings. Measurements
of individual changes below each identify their own revisions. This is
one Linux host and simulated data. A lower time on these fixtures
does not establish a general speedup.

## What changed for callers

| Question | Result | Evidence |
|---|---|---|
| Can a sum reuse a grouping? | Yes. Reusing the grouping on one million rows reduced one-thread binding from 10.17 to 0.12 ms in R and 8.87 to 0.006 ms in Python. These are bindings to an already owned matrix. | [Grouping, memory and execution](CHECKED.md) |
| Can callers pass keys directly? | Yes. The cost with shuffled numeric keys was 0.98× in R and 1.00× in Python relative to constructing a grouping and then summing. Both met the 1.5× target. | [Coding protocol](PROFILING.md) |
| Did sums with existing groupings retain their speed? | Partly. The R sum with sorted numeric keys took 9.74 ms versus 2.30 ms on main with one thread. Both the descriptive sum and the indicator product now return 1 for a group containing `2^60, 1, -2^60`. | [Checked sums](CHECKED.md) |
| Are standard deviations three times faster? | Only on shuffled numeric keys in Python among the one-thread numeric cases. Keep two passes. The one-pass candidate failed 49 SD checks out of 172, and a guard replayed 43,082 of 45,210 rows. | [Variance experiment](variance/README.md) |
| Do narrow summaries need a full result? | Selecting four of 256 columns with repetition took 2.79 ms in R and 2.46 ms in Python on one thread, down from 22.77 and 15.02 ms at `6119ca2d`. The full result would have 64 times as many entries. | [Column selection](CHECKED.md#narrowing-the-input) |
| Do complete fits benefit? | For three 128-column designs, prepared fits had lower medians in 9 of 12 comparisons at four threads and 4 of 12 at one thread. Standalone Xᵀu was slower in all 12 pooled comparisons. | [Time, error and allocations](OPERATIONS.md) |
| What about larger factors? | At five million rows, main won all eight weighted comparisons. Four-thread R with one factor took 534 ms prepared versus 475 ms on main. In Python the same comparison took 945 versus 684 ms. | [Factor study](FITS.md) |

The largest relative loss for a standalone operation was the
one-thread dense Python score, at 3.605 ms versus 0.413 ms on main.
In Python's four-thread dense fit from zero the peak extra heap on the
calling thread rose from 2.77 to 21.30 MiB. Neither comparison isolates
the cost of arithmetic from other implementation changes.

## Why keep these changes?

- **Share proofs with a limited lifetime.** On 40,000 rows, three
  [simultaneous scores](PROBES.md#checking-shared-group-codes) checked
  40,000 group codes instead of 120,000. A second call checked them
  again. With an owned design, compatible bindings can share private
  buffers. [Earlier ownership measurements](OWNERSHIP.md) show the cost
  of first capturing a borrowed matrix and of binding repeatedly.
- **Share structure only with evidence.** In [instrumented products](PROBES.md),
  aligning treatment and sum contrasts on a shared factor reduced 4,353
  worker cells to 257. Grouping by a known factor needed 896 cells per worker for
  the score and Gram versus 20,480 after shuffling the group membership.
  The two groupings had the same sizes. [Construction plus one operation](GROUPS.md#f-and-h-sharing-partitions)
  can still cost more than on main.
- **Keep workspace bounded.** [Whole-column scheduling](SCHEDULE.md)
  reduced four-thread times by 76–81% at 100,000 groups compared with
  splitting checked sums by rows. It uses the same accumulator and replay.
  [Tiled rectangles](WIDTH.md) also reduce the rounding depth used to
  decide which cells need more work.
- **Avoid speculative packing.** Copying existing group codes into
  [narrower buffers](NARROW.md) cost more than it saved for one use in
  all 12 estimates based on separately timed medians. Codes stay 32-bit. Ordinary products retain no
  table of column pairs.
- **Remove redundant machinery.** The [source inventory](../audit/DELETION.md)
  at `b70041bd` counts 1,605 fewer maintained lines than main, but 1,749
  more than at the metadata starting point. Direct construction, owned
  storage and grouping still require substantial binding code.

## Verification at `b70041bd`

- The full R tier returned 32,954 results across 186 files with zero
  failures. `R CMD check --no-manual` returned OK. The Python suite
  reported 5,097 passed, 344 skipped and 85 warnings.
  The [address and undefined behavior sanitizer run](../study/sanitize.sh)
  covered the Python native subset, with 349 passed, 2 skipped and 8
  deselected. It does not cover R or establish leak freedom.
- At one and four threads the [independent matrix references](REFERENCES.md)
  passed in R and Python locally and with DuckDB. The [signed contrast
  check](signed_check.py) compared 432 dense cases and 24 cancellation
  cases per thread setting. The [variance check](variance/compare.py)
  found maximum relative errors of 2.12 × 10⁻¹⁶ for variance and
  2.22 × 10⁻¹⁶ for SD with the retained kernel.
- [R](partition_check.R) and [Python](partition_check.py) used one
  grouping on two designs and an ordinary matrix. They checked row
  alignment, order, empty groups, broadcast and rebinding. At four
  threads the selected sum used 849,176 measured bytes in R and
  100,568 traced peak bytes in Python. The parent result would require
  16,777,216 bytes. Python tracing excludes some native memory.
- The remote QR cases from main ran after integrating its shift fix.
  R's remote file was unchanged. The R centering tests now inspect the
  revised representation. Three Python examples formerly wrapped in
  `design_fuse()` now request the same QR and product directly.

### After the help edits

The later R and Python help edits left the executable code unchanged.
The rebuilt Python extension and R's native code section matched the
measured build. A focused rerun on this package passed 2,176 R checks
and 140 Python tests, including grouping, ownership, sparse or selected
columns and remote QR. This rerun complements the full suites above.

## Limits

The [per-cell accuracy target](../ARITHMETIC.md) is conditional on
floating-point and BLAS behavior. QR, variance, callbacks and SQL have
their own contracts. Database aggregation can lose a small residual
that the checked local sum recovers. [Issue #43](https://github.com/vincentarelbundock/XtX/issues/43)
tracks wider verification. Matching this test set cannot establish
accuracy across platforms.

A different level order or unused-level policy can require new codes.
Python named keys can refer to mutable data, even when their labels
match a design factor. For reliable sharing, reuse the grouping itself
on aligned inputs. General presentation maps, arbitrary joint factor
blocks and a general translator for remote contrasts remain outside
this implementation.
