# Do cached norms pay for repeated dense scores?

**Defer a score-specific cache.** For each score the sum of absolute
products is bounded by the product of the two Euclidean norms. Caching
design norms removes a whole matrix pass relative to recomputing norms,
but a fused absolute-product sum needs no extra pass or persistent
state, and its bound is tighter.

## Local probe

The [probe](cache.c) uses one core, 131,072 rows and 24 dense columns.
It rotates methods across 15 measured calls after warmup. Times below
are [medians in milliseconds](cache.tsv). Each score is checked against
an independent integer sum. Columns repeat by pairs. Signal adds the
first column to random responses. Independent uses fresh random responses.
Near-zero cancels every pair and perturbs the first response by one.

| Response | Checked | Fused | Cached | Rebuild | Accepted fused / cached, out of 24 |
|---|---:|---:|---:|---:|---:|
| Signal | 4.018 | 1.401 | 1.854 | 2.410 | 20 / 17 |
| Independent | 4.011 | 2.271 | 2.286 | 2.937 | 15 / 15 |
| Near-zero | 4.011 | 4.788 | 4.725 | 5.449 | 0 / 0 |

Checked uses the existing four-lane compensated pair update over whole
columns. The other methods screen eight-lane sums and run the checked
loop for declined cells. Cached measures a fresh response norm on each
call. Rebuild also includes refreshing all design norms. The implied
setup cost is about 0.56–0.72 ms for a separate pass, plus 192 bytes
of stored norms. Setup can be amortized on repeat calls versus rebuilding.
Even excluding setup, the cached method showed no convincing advantage
over fused. Near convergence, small gradients can eliminate all gains.

This is a kernel probe on small integer magnitudes that make every
product, sum and sum of squares exactly representable. It measures
the screening policy, not the host bindings or arbitrary input accuracy.
The screen models two times the binary64 epsilon times the longest
arithmetic path times the estimated magnitude, plus a tiny allowance.
A general implementation requires an upward-safe norm bound including
rounding, overflow and subnormal handling, verified reduction depth across
workers, and existing exact and exceptional replay. A zero computed norm
cannot establish structural zeros after underflow. Dynamic weights can
invalidate an unweighted estimate. A computed response in the row
program may also require staging or recomputation on replay.

## Lifetime at 4f8a233b

- Python `_OwnedRows` in `python/src/XtX/_prepared.py` and R
  `xtx_snapshot_rows` in `r/R/prepared.R` already isolate active local
  inputs. Reusable owners can share validated storage. The existing
  `moment_layout` cache in `c/src/reduce.c` stores structural offsets at
  compiled-plan scope. Rebinding the same layout to new numerical values
  makes it unsafe to store norms there.
- If another operation already needs the information, attach immutable
  facts to the retained snapshot for its exact completed column and row
  order. Construct once during validation where possible. Rebuild on new
  storage or changed selection, scale or membership. Never trust pointer
  identity on borrowed buffers. Dynamic rows need fresh checks. Do not
  read dormant inputs or alter result bits based on cache warmth.
- `column_norms` currently serves dense Gram repairs. `DENSE_SCORE`
  uses `xtx_dot_block` in the ungrouped case. Reusing native metadata
  would require explicit plumbing to that route.

From the repository root, with `probe` set to the path of `cache.c`:

```sh
cc -O3 -march=native -ffp-contract=off -DXTX_NO_CONTRACTION=1 -fopenmp-simd \
    -Ic/include "$probe" -lm -o /tmp/xtx-cache-test
taskset -c 6 /tmp/xtx-cache-test
```
