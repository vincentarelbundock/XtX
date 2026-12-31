# Shared C planner cleanup for a79j

The [candidate](core.patch) reduces the C planner by 16 lines, seven if statements and two for loops. It keeps the numerical kernels, emitted steps, scratch allocations and host interfaces intact. The comparison starts from the 18xk planner with row-scale and rank handling, before this cleanup. [Source counts and timings](core-audit.txt) exclude comments when counting control statements. [Raw timings](core.csv) are in microseconds.

## Decision inventory

| Path | Decision | Evidence |
|---|---|---|
| Finding related sums | Use one reachability traversal for both row programs and panels. A row program consumes the first eligible sum. Panels continue after each hit and stop at the last sum. | The old panel code repeated the relationship test and visited unrelated operations beyond the last sum. The shared pass uses the same temporary array, initialized from zero for a panel and from the first register for a row program. |
| Input views | Compile the operand once for identity, column and vector views. Keep directional rank validation. | A vector and a column can broadcast into a square array. Merging rank checks unconditionally would change numerical work and output shape. |
| Reader eligibility | Drop two redundant sign checks and repeated panel and selection operand checks. | readable already excludes negative IDs. The panel list contains positive-arity nodes from stage zero or one keyed by their design, and the selection list is keyed by its first input. Keep pending, arity, decline, stage and visibility tests where these facts can still change. |
| Retry scheduling | Fold the separate dropped-input scan into stage assignment. | Both scans consider exactly the surviving unfinished nodes after projection. A dropped input still triggers the plain plan. Keep the no-progress retry for plans that request another pass without producing values. |
| Accumulation | Keep the separate full Gram, panel, selected and stream kernels. | [Previous comparison](../simplification.md) documents distinct output shapes and reduction rules. A paired request expanded as a rectangle can turn linear storage into quadratic storage. [Independent product trials](../backward-next/README.md) also show cancellation differences from changing summation order. |
| Capacity and thresholds | Keep expression capacity, packed-response and square scratch bounds. The initial output capacity 256 is an allocation policy, with growth on demand. | The 128-register limit protects fixed-size program arrays. Removing memory bounds can force additional full-response copies and per-worker squares. No new machine-specific threshold is proposed. Worker floors and tile constants are still engineering choices, with earlier evidence under [thresholds](../../optimization-audit/thresholds/README.md). |
| Publicly named C helpers | No deletion from name counts alone. | [Lexical scan](core-audit.py) identified 181 xtx-prefixed definitions in the in-memory source. None appeared only once or twice across the core, headers and host bindings. This check cannot rule out a dead cluster or an unused code path. |

## Verification

The same flattened records ran through both planners. Three million generated graphs including retries matched every stage and emitted integer, with both host recycling modes exercised. The run included 68,252 row programs, 33,108 panels, 80,975 selections, 3,048 contractions, 25 streams and 26,580 replan steps. This gives direct evidence for unchanged numerical dispatch and allocation requests. The comparison does not measure host peak RSS or elapsed numerical execution. Those belong to the integrated package comparison.

The timing harness used twelve graph families, six lengths from 4 to 4,096 nodes and seven alternating timing rounds per case, pinned to CPUs 0–1. The median candidate/control ratios by length were 0.980, 0.996, 0.987, 1.000, 1.000 and 1.004. At 4,096 nodes individual ratios ranged from 0.969 to 1.064. This supports a maintenance change. No systematic planning speedup is claimed.

## Replay

Run from the repository root. Use the pre-cleanup source as the optional argument. After applying the patch, reconstruct it in a temporary directory as shown below. The initial source SHA-256 was 3b015eade82c8ed1560e7c6f8a89ca104c1347e98875e5b7c0d62a11ae98199e.

```sh
d=notes/query-planner/cleanup
work=$(mktemp -d)
cp c/src/plan.c "$work/base.c"
patch -s -R "$work/base.c" < "$d/core.patch"
taskset -c 0-1 sh "$d/core.sh" "$work/base.c" >"$work/compare.csv"
```
