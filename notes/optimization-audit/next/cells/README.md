# Can the Gram planner drop the one-pass charge?

**Keep the current comparison for now.** Removing the charge makes repeated applications cheaper and changing weights substantially more expensive. The conflict occurs even on a single large design. The experiments leave the production [C planner](../../../../c/src/cells.c#L741) unchanged.

## What we removed experimentally

When a joint map fits, multiplying through its m cells costs an estimated m(2k + q²) coefficient and moment visits, with k active terms and q numeric basis columns. The planner reserves n visits, one per row, before comparing the remaining budget to the sparse triangle's diagonal and off-diagonal visits. This is a lower-bound estimate of extra preparation. [The pair builder](../../../../c/src/cells.c#L499) can construct one grouping per factor pair. [Recomputing weighted moments](../../../../c/src/cells.c#L645) then scans the data for every active block. Each cell build instead uses one pass to update joint moments. Once the operator exists, the multiply reads only the representation.

The [diagnostic build](build.sh) holds every eligibility, storage and numerical check constant, including the cap on pair storage relative to feasible cells. Only the work reserved before comparing a successful cell plan against pairs varies. The policies are zero (none), n (one, production), n times the number of factor pairs (maps), and n times the number of factor pairs plus individual factors (sums). The last two estimate map construction and additional weight-update passes respectively. All assume a single use when making that comparison.

## Direct measurements

[First run](loops.csv) · [Repeat](repeat.csv) · [Loop harness](loops.R)

Ten large cases that switched from cells to pairs when the charge was deleted were selected from the sweep. Times are sums of the ten elapsed medians in ms, five trials each, with randomized policy order within each trial. Each measurement starts with a fresh plan. Reweighting reuses the plan across ten different weight vectors. The solver includes the final residual check and preconditioning. All tasks use ridge 1.

| Workload | Current, first / repeat | Zero charge, first / repeat | Zero charge faster, first / repeat |
|---|---:|---:|---:|
| Build once, apply 100 times | 300.5 / 299.1 | 104.3 / 98.1 | 10 / 10 |
| Ten weight builds, apply once each | 167.3 / 164.2 | 522.5 / 525.7 | 1 / 1 |
| Preconditioned conjugate gradients | 78.0 / 77.0 | 94.3 / 84.8 | 4 / 5 |

**Example 102** has 500,000 rows, six factors with seven levels apiece, 95% shared codes and 22,501 distinct tuples. Removing the charge reduced retained plan and number arrays from 3,352,200 to 14,056 bytes. On repeat it shortened 100 multiplies including setup from 63.4 to 31.4 ms. Ten weight builds rose from 34.9 to 197.2 ms. A complete solve took 14.2 versus 30.6 ms with 13 iterations either way. With six factors there are up to 15 pair maps and 22 block sums to prepare. Faster multiplication cannot recover this preparation cost in a short solve.

Changing representation can also change the preconditioner. In case 88 the solver needed seven iterations with pairs versus five with cells. All final relative residuals were below 1e−7. Even the user-visible cell count can change. On the 6,000-row additive design with 5 and 3 levels in [the R checks](../../../../r/inst/tinytest/test_gram_cells.R), the current operator reports 15 cells and the no-charge operator reports NULL because it uses pairs.

## Wider sweep

[Raw phases](results.csv) · [Sweep](sweep.R) · [Analysis](score.py)

There are 102 additive designs with 12,000, 120,000 or 500,000 rows, two through six factors (2, 3, 4, 6), independent or partly shared codes, with and without integer and continuous predictors and varying slopes. The largest cases are additive factor-only. Correlated cases share the first 90% or 95% of code positions. This stresses runs of related combinations, not arbitrary correlation structures. All four policies produced compact plans. Every representation was checked for five weight vectors and four simultaneous right-hand sides against the direct row action. Maximum absolute discrepancy divided by max(1, maximum reference magnitude) was 2.03e−14 or less.

Each row below includes **only the cases whose representation changes** for that alternative. Columns compare production → alternative in ms. These are projections from phase medians using one plan, the indicated weight builds, and one or more products per build. Identical plans reuse the same build and apply measurements. The timings include calls from R and allocation. They measure one worker on this machine. The compact C build and multiply routines do not partition their work by worker count.

| Reservation | Changed / 102 | One build and one product | One build and 100 products | Ten builds and one product each |
|---|---:|---:|---:|---:|
| None | 30 | 46 → 132 | 417 → 142 | 253 → 796 |
| Pair map passes | 41 | 214 → 146 | 222 → 1,713 | 1,262 → 661 |
| Extra sum passes | 57 | 307 → 239 | 335 → 2,953 | 1,653 → 1,085 |

For ten applications per build with the charge removed, the same 30 changed designs went from 80 to 133 ms with one right-hand side and 190 to 135 ms with four. Timing differences on individual small calls are noisy. No single pass count resolves reuse or response width. The next algorithmic opportunity is to avoid repeated scans for every pair when updating weights. Any such change should preserve the summation and interrupt contracts and include solver convergence tests.

## Reproduce

Run `sh notes/optimization-audit/next/cells/run.sh "$(mktemp -d)"` from the repository root. Adjust CPU masks to the host. Planning, weight updates and applications run on CPU 6 with one BLAS and one OpenMP thread. The disposable compilation used CPUs 6 and 14. Other experiments could share memory bandwidth. No SQL workloads were involved.
