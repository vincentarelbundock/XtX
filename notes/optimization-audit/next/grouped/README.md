# Grouped Gram and rectangular cross-products

**Replace the individual grid veto with one aggregate table budget. Keep the grouped partition test provisionally.** The [scores](scores.csv) replay choices on paired timings from 454 cases. Each row below sums one median per case in milliseconds. Smaller is faster.

## Rectangular products

[xtx_core_cross](../../../../c/src/structured.c) used to abandon structured evaluation as soon as a single term pair had more factor combinations than observations on a design using only index maps. That made a sparse pair decide the fate of many dense columns. The general capacity check already totals all moment slots, including numeric widths.

For each side let E be the sum of term numeric widths, including the intercept. With index maps each term contributes at most one contrast entry per numeric coordinate. Thus n × E_left × E_right bounds scalar updates to the output by a row kernel. Use this as a second ceiling on the **existing total** slot budget, removing the per-pair choice. A full contrast can have several active entries and still uses the original capacity alone. Shared moments can make the slot estimate conservative. Output, worker replication and other allocations are outside the slot cap.

| Sample | Workers | Cases | Earlier | All rows | All structured | Aggregate |
|---|---:|---:|---:|---:|---:|---:|
| Main | 1 | 111 | 2156 | 3168 | 494 | 503 |
| Main | 2 | 111 | 1943 | 2818 | 494 | 502 |
| Larger grids | 1 | 18 | 585 | 585 | 228 | 214 |
| Larger grids | 2 | 18 | 551 | 551 | 269 | 249 |

Of 130 changed choices, 124 were faster. At 262,144 observations, with 48 continuous predictors plus a factor on either side, changing one factor from 512 to 513 levels previously sent the product to rows. One worker took 447 ms via rows and 54 ms via structured computation. Removing the guard entirely also admits enormous sparsely occupied grids. On 4,096 observations with two 2,048-level factors, structured work took 21.3 ms vs 12.4 ms through rows. The aggregate rule retains rows there.

The largest regression was also short and wide. Adding 48 continuous predictors to each of those two factors yielded 18.2 ms via rows vs 32.5 ms via structured work with two requested workers. The new rule admits that grid, so it can also increase live memory. The original caller cap of 8,388,608 doubles still applies. These results estimate route performance rather than a precise machine-independent speedup.

## Grouped Gram

[xtx_gram_large_groups](../../../../c/src/rows.c) requires an average of at least one 2,048-row processing block per group. It repeats the test after filtering the rows. This pays for partitioning, host subsetting and a separate structured call per nonempty group.

| Sample | Workers | Cases | Earlier | All rows | All structured |
|---|---:|---:|---:|---:|---:|
| Main | 1 | 88 | 994 | 2787 | 838 |
| Main | 2 | 88 | 1067 | 2540 | 951 |
| Many groups | 1 | 10 | 188 | 188 | 763 |
| Many groups | 2 | 10 | 171 | 171 | 758 |

At 2,047 rows per group and eight groups, 96 continuous columns took 92 ms on one worker via rows and 18 ms via structured products. Four columns took 0.39 and 0.80 ms respectively. With 1,024 groups and 32 rows in each, partitioning a 32-column design cost 215 ms vs 43 ms through rows. Neither unconditional choice is safe. A shared C implementation that consumes group offsets and reuses the same layout would remove the repeated host setup which the cutoff tries to amortize. The measurements give no specific reason to retune 2,048.

## Reproduction

From the repository root with an R development environment, microbenchmark and Python 3, adjust affinity for the machine.

```sh
p=notes/optimization-audit/next/grouped
d=$(mktemp -d)
sh "$p/build.sh" "$d"
sh "$p/run.sh" "$d"
# With the revised uninstrumented package installed
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 Rscript "$p/check.R"
```

The [diagnostic build](build.sh) restores the earlier decision and forces either route without changing safety or capacity checks. [Trials](bench.R) include host dispatch, temporary construction and result allocation on prebuilt designs with duplicate search disabled. Five calls per route alternate order after warmup. One and two OpenMP workers were requested on CPUs 4 and 12 (siblings), with BLAS requested serial. Other experiments on the host can affect timings. The [replay](score.py) derives total slots and support from the synthetic formulas. Forced outputs matched within 1.73e−14 relative to the larger of one and the maximum absolute row result. The automatic route matched its expected forced output exactly. [Independent checks](check.R) on the revised build passed 60 fresh cases with dense references, explicit capacity boundaries and custom-contrast controls.

Raw timings cover grouped products with [one](groups1.csv) and [two](groups2.csv) workers and rectangular products with [one](rect1.csv) and [two](rect2.csv) workers. The [one-worker](tails1.csv) and [two-worker](tails2.csv) stress sets cover high group counts and large factor grids. Skew redirects a random 95% of rows to group one. Main cases span continuous, integer, logical, factor, mixed and factor-by-continuous designs.
