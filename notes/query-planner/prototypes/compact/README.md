# Compact tables for quadratic forms

**Recommend the compact layout for mapped contrasts. Keep the sparse dispatch question open.** The [C prototype](compact.patch) changes the table algorithm only. Both language bindings use it in isolated builds of c882c760. These results measure forced kernels. A symmetric input may already take the sparse row path in production.

## Design

For a term A and a term B, start with the combined level of A. Append only levels of variables in B that A lacks. The prototype reuses the Gram kernel's xtx_core_extra_factors. At construction, recover B's complete level from the shared digits of A's level and the extra digits. Fill the same symmetric coefficients as the existing table using only reachable level combinations. This avoids a search over rows and preserves all numeric products and their accumulation order.

- If B has no extra variables, the row lookup only reads A's level. For the two terms f and x:f in a model with a slope per group and 512 levels, this table shrinks from 262,144 to 512 doubles (2 MiB to 4 KiB). The full input V remains dense.
- If both terms share some factors and each has others, a lookup maps B's original combined level to its extra digits. This adds one integer per B level. Independent pairs retain Cartesian lookup. The pair metadata grows from two integers to three integers and a pointer.
- Use compression only for index maps sharing the same factor identity, code storage, level count and code adjustment. Keep dense contrast products and the current conservative admission cap intact. This preserves the existing feasibility agreement between explicit and implicit contrast representations. An otherwise compressible design can still exceed the old cap and decline.

## Evidence

Median milliseconds in [Python](python.csv), each path called directly in randomized order over 18 repetitions, one BLAS thread. The worker count is a request. The controls include the existing sparse row kernel without row grouping. A [second run](python-repeat.csv) repeated the large gains for the slope design. Other work ran concurrently, so small differences and exact ratios are uncertain.

| Design | Rows × columns | Workers | Original table | Compact | Rows |
|---|---:|---:|---:|---:|---:|
| Slope | 4,096 × 1,024 | 1 | 1.339 | 0.066 | 0.912 |
| Slope | 4,096 × 1,024 | 4 | 1.292 | 0.088 | 0.939 |
| Slope | 70,003 × 1,024 | 1 | 2.239 | 1.062 | 5.844 |
| Slope | 400,000 × 1,024 | 1 | 7.344 | 5.830 | 30.367 |
| Slope | 400,000 × 1,024 | 4 | 5.722 | 4.386 | 20.257 |
| Two factors with slope | 70,003 × 384 | 1 | 4.058 | 3.732 | 16.857 |
| Overlapping interactions | 70,003 × 324 | 1 | 1.898 | 1.783 | 0.875 |
| Numeric control | 70,003 × 3 | 4 | 0.930 | 0.953 | 2.282 |

The overlapping interaction still favored rows in both runs. Removing the width rule in favor of unconditional tables would regress this case. The rule also routed every measured slope example to rows even when compact tables were faster. Another experiment should compare structural table work with active entries, including repeated-row groups and the costs of eligibility checks. The [earlier audit](../../sparse-gate.md) explains the rounding implications of a dispatch change.

R allocation totals from Rprofmem for a 4,096 × 1,024 slope with one worker fell from 2,332,904 bytes to 239,848 bytes. The largest single allocation fell from 2,097,208 to 32,824 bytes. The measured total saving of 2,093,056 bytes equals the removed pair entries. This measures allocations within a warmed kernel call, excluding V and design construction. The [baseline](r0.csv) and [candidate](r1.csv) R processes ran sequentially with no grouping. R timing used the median of seven short batches. It is too noisy to interpret marginal changes. Even unchanged dense contrast controls varied substantially.

The [Python checks](measure.py) compared 128 combinations of formula, row count, worker count, coefficient presence and V symmetry. Outputs matched the original byte for byte and agreed with explicit dense arithmetic within tolerance. Another 160 comparisons exercised randomized term orderings with multiple numeric columns. Each timed case checked agreement with the baseline and row kernel. [R checks](check.R) matched the baseline exactly in 14 settings for symmetric and asymmetric inputs, with optional predictions. They also verified admission at the original cap and rejection one unit below for the slope design. These are targeted checks. Full host regression suites and default dispatch measurements remain necessary before adoption.

## Replay

From the repository root on Linux with the project's Python environment, Meson, Ninja, R dependencies and patch installed, run the following command. Omit CPUS on machines without these CPU numbers. The script extracts the pinned source into a temporary directory, prints its location, applies the prototype there and writes fresh CSVs there. The patch has zero context and targets c882c760 only.

~~~sh
CPUS=8-11 bash notes/query-planner/prototypes/compact/replay.sh
~~~
