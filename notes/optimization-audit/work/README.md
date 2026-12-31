# Eliminating work in the in-memory C core

The [65-entry inventory](inventory.md) traces repeated scans, temporary arrays, redundant initialization, unused outputs, reconstructed information and the algorithms these costs motivate. Its anchors refer to the sources before this pass. The studies below extend that inventory into the planner, QR, quadratic forms, grouped sums and reweighting. The [master register](../core.html) records the updated dispositions for the original 275 decision families.

## Adopted changes and costs

| Area | Work removed | Evidence and limitations |
|---|---|---|
| [Fusion](fusion/README.md) | No response square or Gram extraction for ordinary paired products. Only non-BLAS pairs receive moment ids. | Across 156 cases, summed medians dropped 29% and 36% in paired runs. Explicit squares still have two guards. Wide panels can increase allocation. |
| [Quadratic forms](quadratic/README.md) | No full symmetric input copy or second dense triangle. Index-map contrasts gather directly. | Forced table times fell from 393 to 239 ms across 210 cases. This measures one kernel. The 128-column dispatch remains because of severe cancellation and mixed performance. |
| [Grouped sums](grouped/README.md) | Read weights in place. Gather unit selections and skip empty moments with finite contrasts. Charge all live raw tables together. | Dense custom contraction fell from 494 to 35 ms at 76,800 groups. Mixed contraction rose from 12.7 to 14.7 ms. The raw tables are still materialized. |
| [Changing weights](weights/README.md) | One validation per factor and one slot buffer across all coordinates in each row panel. | Median speedup of 1.25× over 38 pair cases. Two-factor mixed cases slowed around 10%. Full cells still win some update-heavy workloads. |
| [QR centering](qr/README.md) | Derive shifts from matching lower-order terms. Delay an optional Gram and reuse scratch. | At width 256 an interaction took 0.38 versus 46.88 ms to center. This measures transform construction alone. Mismatched contrasts need the prototype. Both routes still require quadratic storage. |
| [Shared primitives](inventory.md) | Finalize sums into their destination and reuse selector, sparse-fill and grouping offsets. | Byte comparisons passed. A direct first-key shortcut regressed up to 24% and was withdrawn. |

The canonical C edits in this pass add 506 lines and remove 290. Most growth is in contraction and QR. The new logic reduces intermediate work but increases code size. No fitted timing threshold was introduced. The 256 MiB resource allowance is reused for different allocations and does not cap total process memory. Performance results are local to one machine and cannot be added across studies.

## Verification and replay

The final synchronized builds passed 27,158 R results across 155 files and 3,137 Python tests, with 462 skipped and 16 warnings. The in-memory differential check found zero differences across 1,900 results using seeds 0–49. The shared plan fixture now groups three responses together. Five million randomized graphs completed under ASan and UBSan. Interrupt tests covered R and Python recovery. No database environment was used for performance or integration validation. Shared contraction also serves previously computed moments from remote callers.

[Source hashes](core.sha256) identify the final C tree. The [C and R patch](core-r.patch) isolates this pass against the preceding working tree with its earlier changes. For an R comparison, copy c/ and r/ to a disposable directory, reverse that patch there with `patch -R -p1`, and copy c/include/*.h and c/src/*.c into r/src/core/. Install each R tree with `R CMD INSTALL --preclean -l "$LIB" r` using separate empty libraries. This patch covers runtime sources only. The Python bindings, tests and fixtures are in the working tree.

The next general opportunities are sharing immutable design layouts across workers, proving when consecutive moments can be borrowed directly, and avoiding raw group tables where uncontracted moments never escape a call. The [inventory](inventory.md) identifies the safety and measurement requirements for each.
