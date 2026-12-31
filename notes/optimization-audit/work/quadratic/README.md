# Quadratic tables and the 128-column rule

Keep the sparse-row decision for now. There is useful work to eliminate on both sides of 128, regardless of which route a host selects.

## What changed

* The table builder used to allocate a symmetric copy of all p² entries of V and then copy individual blocks. It now reads both directions at the point of use. A pair of terms needs one cross block. A nonsymmetric input still contributes both directions.
* The dense part used to allocate a square block and copy it into a second aligned triangular matrix. It now fills the aligned upper triangle directly with the diagonal and off-diagonal pair sums. The low-level C contract for `xtx_core_struct_predict` changed accordingly. The high-level operation and its sole internal caller stay in sync.
* With index maps throughout, each contrast row selects one column or a dropped level. Products of these rows are also selections. For each combined level and numeric product we compute the global column once. Dense–factor, same-term and pair tables then read V directly. This eliminates materialized Kronecker products, transposes and BLAS products with indicators. A single factor with L levels and one numeric product now needs L self entries, down from a dense product costing O(L³). Pair tables can still grow quadratically.
* If a factor term uses dense contrasts the design retains general contraction. The first factor's transpose is skipped when no dense term uses it and no earlier factor pairs with it. The table cap remains conservative for maps to preserve the same fallback as their explicit representations. No new empirical cutoff was added.

## Measurements

[Paired data](paired.csv) come from the [shared C study](../../followup/quadratic/study.c), pinned to CPUs 0 and 8 with one or two requested workers, GCC -O2, contraction off and LP64 OpenBLAS 0.3.33 on one BLAS thread. Each total sums one median per configuration in milliseconds. The first sweep and repeat each cover 210 configurations. The wide and nine-column extensions add 80 and 30. Inputs use index maps. The measurements exclude host validation, planning and binding overhead. The variants ran separately, with other work on this host, so small differences are inconclusive.

| Sweep | Forced tables before | Forced tables now | Current dispatch replay | Categorical rows only |
|---|---:|---:|---:|---:|
| First | 393.0 | 238.7 | 369.3 | 179.1 |
| Repeat | 407.0 | 229.9 | 363.0 | 184.4 |
| Wider and taller | 1355.6 | 313.1 | 643.6 | 323.0 |
| Factor plus nine numeric columns | 913.6 | 96.7 | 285.2 | 96.7 |

Replay uses the new table timings. Rows use fresh grouping when bounded and plain rows otherwise. Current dispatch uses the recorded sparse recommendation. The last column sends factor, crossed and additive cases to rows, and all cases with varying numeric predictors to tables. This alternative can lose badly on additive factors without grouping. For that family alone in the wide sweep, it costs 136.9 ms versus 63.0 ms for tables. Dense contrasts also lack the map speedup.

At a million rows, 1,024 columns, one factor plus two numeric columns and one worker, table scratch fell from 41,820,536 to 237,960 requested bytes. Table time fell from 61.07 to 7.61 ms. The symmetric case still takes plain rows at about 32 ms. Below 128 columns the first two sweeps took 92.0 and 96.9 ms before, 100.5 and 96.6 ms after. The biggest measured wins are for wider forced tables, including the route available for nonsymmetric inputs. Ordinary finite symmetric draws had at most 1.78e−15 absolute disagreement with rows.

## Why the dispatch still matters

The [first cancellation fixture](cancellation.csv) still yields 0 from tables and 1 from rows for an exact value of 1. Dropping the last row changes the first row if a planner switches algorithms at p² > n. Preserving subset-stable dispatch avoids introducing this switch. It leaves the accuracy issue open.

Two temporary variants kept low bits across the block's dense, mixed and factor contributions. Long double and [TwoSum](two-sum.patch) both recovered 1 on the first fixture. With the initial block-gather change and before direct map gathers, the two below-128 sweeps took 292.7 and 229.1 ms for long double, 164.7 and 163.0 ms for TwoSum. Long double precision is platform dependent.

A [second fixture](dense-probe.patch) exposes the bigger obstacle. For three dense coordinates, the positive semidefinite form A(i−k)² + 2j(i−k) + j² with A = 10³² equals 1 at i = j = k = 1. The triangular product loses the −2 contribution before the final sum. Tables give 0, TwoSum gives 3 and rows give 1 here. Neither compensation nor a faster table kernel justifies changing the arithmetic path according to the current subset. Sparse rows can also lose precision in their inner products. A general fix needs to account for those products.

## Reproduction

From [the original study directory](../../followup/quadratic), run `taskset -c 0,8 sh run.sh "$scratch" "$blas"` with a fresh scratch directory and LP64 OpenBLAS shared object. The executable accepts `cancel` for the numerical fixture. To try the dense counterexample or compensation, apply the corresponding patch from this directory in an isolated copy at the repository root and rebuild. The new R checks in `test_quadratic_eval.R` force implicit and explicit tables on nonsymmetric inputs, multiple numeric columns, interactions and repeated subsets. An isolated build passed 799 checks across quadratic_eval, implicit_contrasts, contract and struct_quad.
