# Gram operator planning and grouped sums

The [subsequent planner change](adoption/README.md) includes the measured results from the revised production planner. Use the pre-change source for the original experiments below.

Two decisions in the shared C core deserve replacement experiments. The largest losses came from choosing a representation before checking whether a cheaper representation was available. Neither decision can safely become unconditional on this evidence.

## Cell count limit

[The planner](../../../../c/src/cells.c#L722) stops searching for distinct factor combinations after

```
B = floor(n (2k − nf) / (2k + q²))
```

Here k counts active basis entries before dropping reference levels, nf counts factors, q counts numeric basis columns including the intercept and n counts rows. The planner compares two passes over k entries per row against a factor scan plus one gather, dense multiply and scatter per observed combination. A successful search selects CELLS immediately. Only after failure can eligible additive designs try PAIRS, which stores individual and pairwise moments. Otherwise ROWS evaluates from the original design.

This formula has a rationale. It caps a search that can otherwise retain an n-element map, k indices and q² doubles per observed cell. It charges a one-time mapping cost against one multiply, misses the cost of recomputing weighted moments and treats row and cell operations as equally expensive. It gives no credit for reusing a plan or applying it to several right-hand sides. At fixed n and q, changing the number of observed cells by one can reverse which representation wins.

### Boundary experiment

[568 records](cells.csv) cover four designs, 12,000 and 120,000 rows, one and two requested workers, one and four right-hand sides, and five observed counts including B−1, B and B+1. All diagonals and products agreed with the row reference within 1e−9 relative to max(1, max absolute reference). The largest product discrepancy was 2.54e−14 or less.

Selected cases at 120,000 weighted rows, one worker and one right-hand side follow. Times in milliseconds are **projections** from the median of five measurements per phase, adding one plan, one build with diagonal preconditioning, and 100 multiplies. The automatic route includes the normal search. Forcing a route changes setup costs, including whether direct addressing or hashing is used.

| Design and observed count | Automatic | Forced cells | Forced pairs | Forced rows |
|---|---:|---:|---:|---:|
| f + g at B = 68,571 | 139.3 cells | 141.4 | 9.7 | 105.1 |
| f + g at B+1 | 11.5 pairs | 129.2 | 9.0 | 103.6 |
| f × g at B = 80,000 | 172.0 cells | 163.6 | unavailable | 450.2 |
| f × g at B+1 | 528.5 rows | 169.2 | unavailable | 459.0 |
| f + g + x + z at B = 50,526 | 118.4 cells | 116.7 | 5.6 | 100.8 |
| (f + g) × x with 110,400 cells | 160.5 rows | 233.1 | unavailable | 162.8 |

At the additive numeric boundary, cells retained 5.29 MiB versus 0.99 MiB for pairs, measuring plan and numbers only. At the crossed boundary, cells took 4.12 MiB versus 1.83 MiB for rows. The forced cells experiment must stay bounded. Increasing q can make the q² storage cost prohibitive.

Across the 80 large cases the forced winner for one multiply was ROWS 36 times, CELLS 27 and PAIRS 17. For 100 multiplies it was ROWS 7, CELLS 29 and PAIRS 44. Three of the five tested counts cluster at the boundary. These frequencies describe a stress test. They cannot estimate application-wide savings.

### Measured reuse

[124 loop timings](reuse.csv) include a fresh plan, build with default block preconditioning enabled and the actual number of requested products. Each median covers three independent trials with the design metadata already available, 120,000 rows, one worker and one right-hand side. Changing weights reuses only the plan. All ten weight vectors per design and route passed the product check, with maximum scaled error below 2.1e−14.

| Design | Auto | One build, 100 products, auto → alternative ms | Ten builds, one product each, auto → alternative ms |
|---|---|---:|---:|
| f + g, 68,571 cells | cells | 117.86 → 7.24 pairs | 32.66 → 14.55 pairs |
| f + g + x + z, 50,526 cells | cells | 117.02 → 6.77 pairs | 55.34 → 20.88 pairs |
| f × g, 80,001 cells | rows | 737.42 → 203.00 cells | 144.32 → 57.01 cells |
| Three additive factors, six levels each | cells | 1.51 → 1.83 pairs | 6.12 → 18.98 pairs |
| Four additive factors, twelve levels each | cells | 45.89 → 3.32 pairs | 15.57 → 21.84 pairs |
| Four factors, 99% matching levels | cells | 5.21 → 4.06 pairs | 9.68 → 24.94 pairs |
| Three factors with numeric slopes | cells | 6.65 → 2.87 pairs | 10.78 → 30.83 pairs |

On four twelve-level factors, the preferred algorithm switches with reuse. Short jobs where the plan is already cached and frequent weight updates favor cells here. The crossed case at B+1 also pays for an unsuccessful search before falling back to rows. Results include calls across the R interface to the shared C kernels and exclude convergence testing.

### Recommendation

Separate **feasibility**, **setup** and **application**. Keep the bounded search. Compare eligible pair and cell representations before committing to cells. For additive designs with exactly two factors the observed cross-factor pair count is already known after grouping. For more factors, an upper bound on each pair count is the minimum of the observed full cell count and the pair grid size. Use these bounds with existing coefficient counts to estimate triangle entries and retained bytes without a new row scan. Reuse an existing map when possible. For a repeated application, charge the actual number of coefficient and moment visits. Check how the tradeoff changes with frequent weight changes.

A blanket preference for pairs could discard a useful cell preconditioner and fusion of the initial transpose with moment construction. The plan also changes the visible compact and cells fields. Require convergence, solver-iteration and transpose checks before changing this route. The public R operator applies directly from rows until its state is requested. These measurements explicitly request a built state.

## Grouped sums

[The eligibility check](../../../../c/src/gsum.c#L150) accepts any Q ≤ 2(p+1) table, otherwise each 8QG table must fit 256 MiB. Here Q includes a weight slot and all uncontracted level moments, p is the result width, and G is the number of groups. The 2× allowance lets tables scale with large unavoidable outputs. The absolute test only sees one grouping at a time. All tables coexist in [the grouped accumulation](../../../../c/src/gsum.c#L181), and in R they stay live while [the contraction](../../../../c/src/contract.c#L431) creates final outputs. Extra workers and partial totals can add more storage.

[Forced comparisons](groups.csv) use 127 factor levels, Q = 128, positive random weights and fully populated groups. Truncated identity and dense random contrast matrices give identical widths but different numbers of nonzeros. With 61 contrast columns p = 62 and the absolute bound applies. With 62 columns p = 63 and the exemption applies. Times include allocation, contraction and the row route's transpose. Each is the median of three runs after an untimed comparison.

| 300,000 rows, one worker | G | Structured ms | Row ms | Automatic |
|---|---:|---:|---:|---|
| Treatment | 262,145 | 335 | 671 | structured |
| 61 sparse columns | 262,145 | 247 | 209 | rows |
| 62 sparse columns | 262,145 | 320 | 221 | structured |
| 61 dense columns | 64 | 1.52 | 60.60 | structured |
| 61 dense columns | 262,144 | 2,113 | 358 | structured |
| 61 dense columns | 262,145 | 2,241 | 400 | rows |
| 62 dense columns | 262,144 | 1,611 | 280 | structured |

The small-group and large-group dense cases reverse the preferred algorithm at the same width. A dense contrast requires roughly G × 127 × 61 visits in the contraction, versus about n × 61 active contrast entries evaluated in the row loop. The ratio changes from 0.027 to 111. This ratio measures work. Timing depends on the cost of each visit. Sparse indicator maps and custom sparse matrices can have different enumeration costs.

**Recommendation.** Replace the independent 2× and per-table checks experimentally with an aggregate estimate of incremental storage. Include all tables, worker buffers, partial totals and the incremental memory of the alternative. Keep final output separate from scratch. Compare group contraction work with the row work using available contrast support information. Avoid an extra full input scan solely for dispatch. A fixed absolute cap alone would have sent the large treatment case to a route taking twice as long. Grouping batches may help when individual tables fit and the joint set does not.

At 2.4 million rows and 262,145 groups the same 61 sparse columns now favored structured work, 253 versus 302 ms with one requested worker and 252 versus 391 ms with two requested workers. The scheduler may cap actual workers. The largest scaled discrepancy in the 29 forced comparisons was below 2.7e−16.

### Memory check

[Eight fresh processes](rss.csv) recorded Linux VmHWM after the operation less VmRSS immediately before it. For one worker, 300,000 rows, G = 262,144 per grouping, the automatic policy admits all cases. The sparse 61-column case grew by 380 MiB structured versus 248 MiB via rows for one grouping and 760 versus 372 MiB for two. Two treatment groupings grew by 1,020 versus 762 MiB. These figures include returned results and R allocations. They do not describe a universal memory limit. In the sparse two-group case 512 MiB of tables and 248 MiB of output coexist. A single-table limit admits both.

## Reproduction

On this AMD Ryzen AI 7 PRO 450, Linux, R 4.5.3, the tests used CPUs 10 and 11. The 2-worker runs request OpenMP parallelism from eligible kernels. The shared cells and pairs multiply here is serial. R duplicated-row filtering was disabled for the comparisons. Other work on the machine and separate process memory probes could contend for bandwidth. Treat small differences cautiously. The scripts require the package build toolchain, microbenchmark, Python 3 and a few GiB of available memory.

Run from the repository root. The temporary installation adds only a planner override. Cells raises the search ceiling to n−1, Pairs skips the cell search but retains pair eligibility checks, Rows uses the existing zero-moments argument, and auto uses unchanged planning. The measurements used the initial character of each unique override name. The reproduction script matches whole names. The run replaces the CSVs in this folder.

```sh
d=$(mktemp -d)
taskset -c 10,11 sh notes/optimization-audit/followup/planner/build.sh "$d"
R_LIBS="$d/lib" taskset -c 10,11 sh notes/optimization-audit/followup/planner/run.sh
```

The [boundary sweep](cells.R), [repeated applications](reuse.R), [grouped sums](groups.R), [memory probes](rss.R) and [projection summary](summarize.py) are independent of SQL.
