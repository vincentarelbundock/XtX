# Remaining in-memory planner decisions

## Change adopted

The R fallback kernels decide whether to search for identical rows before quadratic forms, products and cross-products. Their search has a monotone eligibility predicate. The old helper bisected a continuous log interval for 30 iterations, even for designs with only a handful of rows. The caller only asks if an integer pattern count is strictly below the boundary.

[The new helper](../../r/R/algebra.R) searches the integer interval from 1 through n and returns the first ineligible count, or zero when one pattern would already fail. Ties stay out. A finite number of integer counts determines termination. For n = 4,000 it needs at most 12 midpoint probes. For n = 100,000 it needs at most 17. The old search could miss a feasible integer right next to the transition, especially for very large n. The new [boundary tests](../../r/inst/tinytest/test_dedup.R) check both sides, exact ties, zero and infinite costs and the largest int-sized input.

This change removes the fixed iteration count. It leaves the 256-row sample and eight-point empirical cost curve in place. Their estimates still depend on a particular machine and workload. They are only used when the fallback R row kernels consider an uncached search. The new factor solve uses the structural partition rule and existing compatible maps by default.

## Replacing the cost curve

The [probe](threshold-followup.R) compares four cold-call policies on 72 cases, using the installed shared C kernels. Each case combines a design, operation, row count and requested worker count. Inputs include continuous numbers, repeated floating-point numbers, integer by factor interactions, Booleans and crossed categorical inputs. Columns for each policy in the [measurements](threshold-followup.csv) report the median elapsed milliseconds of five calls in randomized order and the number of cached patterns, with zero meaning no map. Each call starts with a fresh design outside the timer. The timer includes planning, search, any rowsum or expansion, and the requested kernel. The probe disables structured dispatch so it specifically measures R fallback decisions. This is a local comparison, with other tasks using the machine. It does not estimate whole-package savings.

| Policy | Sum of 72 medians, ms |
|---|---:|
| Old fitted rule | 86.30 |
| Integer boundary, same rule | 85.86 |
| Never search | 77.21 |
| Search whenever the distinct-value product proves repeats | 126.70 |

The old and new decisions produced exactly the same pattern counts in all 72 cases. All four policies agreed numerically with direct execution at the tested tolerance. Aggregate differences between the two fitted rules were small enough to be noise. The structural alternatives show substantial tradeoffs at 100,000 rows.

| Case | Workers | Direct ms | Prove repeats then group ms |
|---|---:|---:|---:|
| Two factors, quadratic form | 1 | 6.69 | 1.13 |
| Integer by factor plus Boolean, quadratic form | 1 | 5.18 | 2.40 |
| Repeated continuous by factor, cross-product | 4 | 2.37 | 15.67 |
| Continuous, multiplication | 4 | 0.22 | 1.65 |

The first case needs only 1,984 representative rows. The third case still needs 50,491 representatives and pays to aggregate the response. In the last case no map was created, but establishing that fact required counting distinct inputs. Dropping the curve unconditionally in favor of either alternative would therefore harm some expensive workloads. Next, separate observations of known partitions from discovery and avoid charging a fresh hash when a direct factor-code index suffices. Keep weighted reductions and grouped cross-products separate from pointwise output expansion because regrouping changes floating-point order.

## C planner and kernels

* The [planner](../../c/src/plan.c) initial 256 integers are a growable allocation. Changing them alters allocation overhead but cannot eliminate a traversal. Its program limit of 128 comes from the shared expression representation, with fixed-size operands, slots and stack arrays in [tiles](../../c/src/tiles.c). Removing just one guard can overrun these arrays. A dynamic representation needs a separate memory and unsupported-graph study.
* Multi-response fusion checks the 256 MiB scratch allowance only once a second response would force host concatenation. Eliminating the copy by consuming the operand list directly is a plausible way to remove this choice. The cap still protects actual allocations in the existing implementation.
* The [128-column sparse quadratic gate](../optimization-audit/thresholds/quadratic/README.md) remains a performance heuristic. The earlier controlled study found the winning route reversed when repeated rows were cached at the same width. This probe independently confirms that the cost of cold discovery varies heavily by input. Keep the gate pending a whole-operation comparison that includes preparation.
* Thread budgets and summation boundaries are distinct decisions. The [prior controls](../optimization-audit/thresholds/README.md) found numerical changes with different merge boundaries and different throughput effects on shared machines. No new cutoff follows from these experiments.

## Reproduction

Use an installed in-memory R build from the same source revision. The probe copies the installed search function into separate environments to compare the old and checkout-local limit helpers in one process. It leaves the package namespace unchanged.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE Rscript notes/query-planner/threshold-followup.R > notes/query-planner/threshold-followup.csv
~~~
