# Twelve remaining decisions in the in-memory C core

The [subsequent planner change](planner/adoption/README.md) includes the measured results from the revised production planner. Use the pre-change source for the original experiments below.

**Start with how the planner chooses a representation, then how numeric selections reach BLAS.** Both experiments found large avoidable costs on substantial workloads. Moving a width or area cutoff would leave those problems in place.

This investigation tested alternatives in disposable builds. The production source and SQL behavior are unchanged. The [source hashes](core.sha256) identify the shared core including local changes on top of 52fa9a86. Run `sha256sum -c notes/optimization-audit/followup/core.sha256` at the repository root. The linked studies include measured data and replay instructions.

## High-value changes

1. **Compare eligible representations before committing to cells.** The [cell planner](planner/README.md) selects cells as soon as the distinct count fits its work formula. At 120,000 rows with two additive factors, setup and 100 applications took 117.86 ms automatically and 7.24 ms with pairwise moments. The latter also reduced retained plan and number storage from 2.31 to 1.32 MiB. For crossed factors just over their own limit, automatic row evaluation took 737 ms versus 203 ms with cells. These are [timed loops](planner/reuse.csv), including preparation. Preserve a bounded search, estimate setup separately from repeated work and use known counts to compare eligible representations. Include changes of weights and multiple right-hand sides in acceptance tests.
2. **Pack selected columns for numeric products.** In [350 route comparisons](selection/README.md), deleting the 16× rule in either direction lost time overall. In a separate 150-case numeric experiment, packed BLAS beat the current choice in 148 cases. The sum of medians fell from 2,326 to 725 ms. Both losses were below 0.08 ms. Before adoption, share the existing bounded BLAS machinery, account for panel storage across workers and preserve extreme weights, missing values, subset order and interrupt handling. Keep the generic route for unsupported inputs.
3. **Replace the 2× grouped-sum allowance with an estimate across simultaneous groupings.** Two individually feasible tables grew resident memory by [760 MiB versus 372 MiB](planner/rss.csv) on the row route. At fixed width a dense contrast favored structured work at 64 groups and rows at 262,144 groups. Include contrast contraction work as well as bytes. Simply capping every table separately still misses the combined footprint.
4. **Resolve quadratic cancellation before changing the 128-column gate.** On the [paired C sweep](quadratic/README.md), dropping the floor raised the first sum of medians from 635 to 747 ms with fresh bounded grouping. Using grouping availability or comparing p² with n gave 345 ms. All three policies keep the support check. The proposed switch also exposed an existing discrepancy between routes. For a positive semidefinite input with exact answer 1, tables gave 0 and rows gave 1. Switching at n = 400 versus 399 would change the same observation when subsetting. Preserve stable selection across subsets and test the arithmetic independently. Never use a speed result to waive this check.

## Scheduling, numerical stability and interrupt checks

| Decision | Finding and disposition |
|---|---|
| [Direct rectangle work](scheduler/README.md) | The scan undercounts multiplication. Charging 2ab can help tall rectangles but also replicates large grouped outputs. Revisit once the packed implementation determines actual work and scratch. |
| [32 fixed units](scheduler/README.md) | This value serves scheduling, interrupt checks and merge frequency. Dropping only the scheduling charge has mixed results. Keep the three purposes separate in further tests. |
| [8,192 work units](scheduler/README.md) | Small absolute per-call effects compound over 10,000 repetitions. Removing the comparison keeps the same shared constant elsewhere and saves little code. Retain one common floor. |
| [512 BLAS tile](structured/README.md) | Removing tiling increased one weighted 1,024-column Gram from 150 to 209 ms and extended interrupt gaps. Off-diagonal tiles avoid unnecessary lower-triangle arithmetic. |
| [16,777,216 scalar work budget](structured/README.md) | A large factor interaction went from 12 to 115 ms between check opportunities when unsplit. Retain bounded checks. |
| [4,194,304 fill entries](structured/README.md) | Unsplit fills had no intermediate callback. Subdivision changes responsiveness and repeated scans, with essentially no change to allocated memory. |
| [128 merge multiplier](sums/README.md) | Removing merges can lose a cancellation residual entirely. Lowering to 16 reduced worst scaled positive error from 101 to 8.8 but required additional tables in 36 of 38 cases instead of 18. Preserve two-level summation and set an explicit accuracy target before changing the multiplier. |
| [32 QR batch columns](qr/README.md) | Bounds host temporaries and permits early exit. Larger batches helped exact aliases and hurt near dependence. Keep batching. |
| [2,000-column centering limit](qr/README.md) | Two prototype matrices alone reach 256 MB. Simulated additive prototypes covered all levels in zero of 1,000 trials at width 2,000. Derive the transformation from term structure where possible. Defer shifted Gram allocation until a successful shift to avoid a second unused square array. |

The rectangle estimate is listed separately from the fixed 32 because they were varied independently. The table plus the four studies above covers the twelve original decisions and this related scheduling inconsistency.

## Interpretation

These are local measurements on a Ryzen AI 7 PRO 450. Studies used separate processes and CPU masks. Some measurements overlapped on sibling hardware threads or shared memory bandwidth. Timings within a comparison use the same workload. Small differences and machine-specific winners remain uncertain. Sums of medians weight the selected cases equally and have no application frequency model. Use the errors, memory bounds, counterexamples and broad effects to prioritize work. Confirm production changes on another machine and BLAS implementation. The experiments do not establish any of the exact constants as universal.
