# Sparse quadratic forms and the width gate

Keep the current dispatch for now. The value 128 has weak support, but neither dropping it nor choosing by repeated rows alone protects expensive cases. A more promising experiment would shrink the table algorithm by reusing the Gram kernel's existing representation of shared factors.

## Replay of competing choices

I replayed the [paired R timings](../optimization-audit/thresholds/quadratic/results.csv) measured with [the original harness](../optimization-audit/thresholds/quadratic/measure.R). All 198 default cases have symmetric inputs and satisfy the remaining support test in [xtx_core_quad_sparse_rows](../../c/src/contract.c#L385). They cover one and two requested workers, five design families, 4,096 through 400,000 rows and 20 through 512 columns. Each cell below sums warm per-case medians in milliseconds. The last column covers 14 additional tall crossed-factor controls. These are historical timings with no charge for finding the better route. They do not measure current end-to-end execution or Python.

| Choose rows when | Automatic grouping | Largest single increase over current, ms | Grouping disabled |
|---|---:|---:|---:|
| Current width and support rule | 748.02 | 0 | 142.01 |
| Support test passes, removing width | 908.68 | 25.85 | 188.95 |
| Never, when tables are feasible | 778.79 | 23.76 | 94.02 |
| All non-intercept inputs are categorical | 655.77 | 18.19 | 188.95 |
| Row kernel visits fewer than n rows | 626.42 | 18.19 | 94.02 |
| Faster measured route, for reference | 488.22 | 0 | 93.14 |

The two structural alternatives both sent the 400,000 × 512 factor with slope to tables at one worker, increasing time from 25.58 to 43.77 ms. The aggregate improvement for the categorical rule came mostly from the factor plus nine numeric columns. Eliminating width alone sent the 400,000 × 127 design with nine numeric columns from 13.09 to 38.94 ms at one worker.

The visits rule uses information from the completed row run. [R](../../r/R/primitives.R#L1189) currently finds row groups *after* the table decision. [Python](../../python/src/XtX/_rows.py#L26) passes no such map in this fallback. Moving grouping earlier could add a full search to cases that only need a fast table pass. All 198 default pairs had some nonzero absolute output difference. Changing arithmetic when the cache fills or a subset changes risks breaking [exact subset](../../r/inst/tinytest/test_wide_designs.R#L83) and [grouping](../../r/inst/tinytest/test_dedup.R#L136) guarantees. The [R recommendation](../../r/R/structured.R#L108) can be cached across subsets.

Replay from the repository root with Python 3.

~~~python
import csv
with open("notes/optimization-audit/thresholds/quadratic/results.csv") as f:
    data = list(csv.DictReader(f))
for auto in (True, False):
    selected = [[] for _ in range(6)]
    for d in data:
        if (d["dedup"] == "auto") != auto:
            continue
        t, r = float(d["table_ms"]), float(d["row_ms"])
        for v, rows in zip(selected, (
            d["stock"] == "rows", True, False,
            d["type"] in ("factor", "cross"),
            d["rows_evaluated"] != d["n"], r < t
        )):
            v.append(r if rows else t)
    for v in selected:
        print(round(sum(v), 2), round(max(x-y for x,y in zip(v, selected[0])), 2))
~~~

## Eliminate impossible table entries

[Table preparation](../../c/src/contract.c#L338) constructs every pair of levels across factor terms. [Evaluation](../../c/src/structured.c#L2645) reads only the level pairs that occur together in a row. For `~ f*x` with a numeric x and L levels of f, terms f and f:x always use the same level. Only L of the L² pair entries can ever be read. At 512 levels this is 512 of 262,144 doubles, reducing that one table from 2 MiB to 4 KiB. V itself remains dense.

The [Gram kernel's union_cell](../../c/src/structured.c#L1298) already represents shared factor identities once. The general rule would index a pair by the union of factor variables across both terms. Independent factors keep their existing Cartesian table. Shared factors avoid impossible combinations without hashing observations or changing the chosen arithmetic across subsets. For mapped contrasts the existing symmetric entry lookup can fill exactly those cells. For dense contrasts a compact fill needs separate numerical validation because replacing matrix multiplications may change rounding. Preserve the feasibility contract between equivalent explicit and implicit contrasts and the nonsymmetric cancellation safeguards. Benchmark index construction and per-row access before changing dispatch.

I verified the current feasibility boundary using the R build from this branch. The cap counts 2L(L−1+3)+L² units here, including a conservative allowance for explicit contrasts. This cap is not measured memory. At 64, 256 and 512 levels the table route declined one unit below 12,544, 197,632 and 788,480 respectively and succeeded at those values. The two routes differed in 1,869, 1,894 and 1,986 of 4,096 outputs, with maximum absolute error 3.56 × 10⁻¹⁵ or less. This probe verifies the current algorithm. The compact table is a proposal.

~~~r
library(XtX)
options(xtx.threads=1L, xtx.dedup="auto")
set.seed(845)
for (L in c(64, 256, 512)) {
    d <- data.frame(f=factor(rep_len(seq_len(L), 4096)), x=rnorm(4096))
    D <- design_matrix(~f*x, d)
    V <- crossprod(matrix(rnorm(4*L*L), 2*L))/(2*L)
    J <- XtX:::as_jac(D)
    s <- XtX:::xtx_struct_single(J)$design
    q <- function(cap) XtX:::xtx_struct_quad(s, V, cap)
    A <- 2*L*((L-1)+3)+L*L
    ref <- q(A)
    row <- .Call(XtX:::C_xtx_jac_predict, J, NULL, NULL, V, NULL, 1L)$diag_xvxt
    stopifnot(is.null(q(A-1)), !is.null(ref))
    print(c(L=L, cap=A, diff=sum(ref!=row), delta=max(abs(ref-row))))
}
~~~
