#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Fixed effects])
#metadata((title: "Fixed effects")) <website-metadata>

#import "/benchmarks/bench.typ": bench-code
#import "/benchmarks/fixed_effects/structure.typ": dgp-figure

#calepin.setup(echo: false, eval: true, results: "verbatim", warning: false, message: false)

// Building this page never runs the benchmark: the chunks read
// results/fixed_effects.csv and results/fixed_effects_scale.csv (if
// present), written by `Rscript website/benchmarks/run.R fixed_effects`.
// Older results files lack the reference, kill_s and ref_kill_s columns:
// the chunks fall back to the run's thresholds.
#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
library(ggplot2)
res <- read.csv("../benchmarks/results/fixed_effects.csv")
machine <- readLines("../benchmarks/results/fixed_effects_machine.txt")
# The data generating processes, by their codes in the scripts (dgp.R)
processes <- c(balanced = "Balanced panel", random = "Random matching",
               round_robin = "Round robin", low_mobility = "Low mobility")
process <- function(x) factor(processes[x$dgp], processes)
res$process <- process(res)
res <- res[res$k == max(res$k), ]
pkgs <- c("lm_xtx" = "#18756d", "lm_xtx (DuckDB)" = "#7fbfb3",
          "feols" = "#ad481e", "dbreg (DuckDB)" = "#c79a2c")
# (lfe::felm() was dropped from the benchmark: older result files list it)
res <- res[res$package %in% names(pkgs), ]
res$package <- factor(res$package, names(pkgs))
# A placeholder instead of an empty plot, when no fit finished
no_data <- function(what) {
    ggplot() + annotate("text", x = 0, y = 0, label = what, size = 5) + theme_void()
}
# Lines by number of observations: one panel per process (two by two), one
# line per package (dashed: the data stay in DuckDB); log-log
panel_plot <- function(x, y, ylab) {
    x$value <- x[[y]]
    dashed <- ifelse(grepl("DuckDB", names(pkgs)), "22", "solid")
    ggplot(x, aes(n, value, colour = package, linetype = package)) +
        geom_line(linewidth = 0.9) + geom_point(size = 2.2) +
        facet_wrap(~ process, ncol = 2) +
        scale_x_log10(labels = scales::label_number(scale_cut = scales::cut_short_scale())) +
        scale_y_log10(labels = scales::label_number(drop0trailing = TRUE, big.mark = ",")) +
        scale_colour_manual(values = pkgs, drop = FALSE) +
        scale_linetype_manual(values = setNames(dashed, names(pkgs)), drop = FALSE) +
        labs(x = "Observations", y = ylab, colour = NULL, linetype = NULL) +
        theme_minimal(base_size = 13) +
        theme(legend.position = "top", legend.justification = "left",
              legend.key.width = unit(2.2, "lines"),
              panel.grid.minor = element_blank(),
              panel.spacing = unit(1.3, "lines"),
              strip.text = element_text(face = "bold", hjust = 0),
              axis.title = element_text(colour = "grey35"))
}
provisional <- any(res$provisional)
# The thresholds of the run, saved with the results (older results files
# predate that line and used the defaults, 120 s and 1800 s)
limits <- regmatches(machine, regexec("^Limits: .*after ([0-9.e+]+) s .*after ([0-9.e+]+) s", machine))
limits <- Filter(length, limits)
limit <- if (length(limits)) as.numeric(limits[[1]][2]) else 120
kill <- if (length(limits)) as.numeric(limits[[1]][3]) else 1800
duration <- function(s) {
    if (s >= 60 && s %% 60 == 0) {
        m <- s / 60
        if (m >= 60 && m %% 60 == 0) paste(m / 60, if (m == 60) "hour" else "hours")
        else paste(m, if (m == 1) "minute" else "minutes")
    } else paste(format(s), "seconds")
}
durations <- function(s) vapply(s, duration, "")
# Results saved before the cached data and separate references (no kill_s
# column) were measured with the previous protocol, and every cell was
# stopped after `kill` seconds, references included
old_protocol <- is.null(res$kill_s)
if (old_protocol) res$kill_s <- kill
if (is.null(res$ref_kill_s)) res$ref_kill_s <- kill
# Cells stopped sooner than the others (known not to converge)
short <- unique(res[res$kill_s < kill, c("package", "process", "kill_s")])
fmt_n <- function(n) format(n, big.mark = ",", scientific = FALSE, trim = TRUE)
# The at-scale grid, saved in its own file once it has run
scale_file <- "../benchmarks/results/fixed_effects_scale.csv"
sc <- if (file.exists(scale_file)) read.csv(scale_file)
if (!is.null(sc)) {
    sc$process <- droplevels(process(sc))
    sc$package <- factor(sc$package, names(pkgs))
}
scale_machine <- if (file.exists("../benchmarks/results/fixed_effects_scale_machine.txt")) readLines("../benchmarks/results/fixed_effects_scale_machine.txt")
```
]

#title()

= Usage

Fixed effects go after a `|` in the formula, as in `fixest`. The same model, fitted with both packages on a dataset that comes with `fixest`:

#calepin.chunk(echo: true)[
```r
library(fixest)
library(xtx.fit)
data(trade)

fit1 <- feols(log(Euros) ~ log(dist_km) | Origin + Destination + Year, trade)
fit2 <- lm_xtx(log(Euros) ~ log(dist_km) | Origin + Destination + Year, trade)

coef(fit1)
coef(fit2)
all.equal(c(vcov(fit1)), c(vcov(fit2)))
```
]

See #link("../reference-fit/lm_xtx.html")[`lm_xtx()`] for the options (clustered standard errors, predictions, the values of the fixed effects) and #link("glm_xtx.html")[`glm_xtx()`], which takes the same formulas, for generalized linear models.

= Benchmark

How fast is `lm_xtx()` with fixed effects, compared with the other R packages that fit linear models with high-dimensional fixed effects? This page replicates the fixed-effects OLS benchmark of #link("https://github.com/py-econometrics/pyfixest")[pyfixest], itself adapted from Kyle Butts' #link("https://github.com/kylebutts/fixest_benchmarks")[fixest_benchmarks], for R packages only.

#calepin.chunk(echo: false, results: "typst")[
```r
if (provisional) cat("*Provisional results.* These numbers come from a reduced grid (", paste(fmt_n(sort(unique(res$n))), collapse = ", "), " observations), run while validating the scripts. The full grid, up to 1 million observations, will replace them.", if (old_protocol) " They were also measured with an earlier version of the protocol below: each process simulated its own data, the DuckDB fits read an in-database table instead of the Parquet file, and the reference fit ran in the `feols()` process, after the timed fits.", "\n", sep = "")
```
]

= Data generating processes

Every dataset is simulated from the same model:
$ y = sum_(j=1)^k x_j beta_j + alpha_"indiv" + delta_"year" + gamma_"group" + epsilon. $

The balanced panel has no group effect. The processes differ in how individuals are matched with years and groups.

== Balanced panel

States observed every year. Each state has one row per year, without gaps: every state appears in every year.

#figure(
  dgp-figure("balanced"),
  caption: [A balanced panel of states and years: every state is observed in every year.],
)

- States or countries observed every year.
- Stores with sales recorded every week.
- The subjects of an experiment, measured in every round.

#calepin.chunk(echo: true, eval: false)[
```r
n_indiv <- 10000; n_year <- 10       # indiv_id: the state
d <- data.frame(indiv_id = rep(1:n_indiv, each = n_year), year = rep(1:n_year, n_indiv))
d$x1 <- rnorm(nrow(d))
d$y <- d$x1 + rnorm(n_indiv)[d$indiv_id] + rnorm(n_year)[d$year] + rnorm(nrow(d))
lm_xtx(y ~ x1 | indiv_id + year, d)
```
]

== Random matching

Shoppers and the products they buy. Every week, each shopper buys one product, picked at random among all the products, whatever they bought the week before. Over time, a shopper goes through many different products.

#figure(
  dgp-figure("random"),
  caption: [Random matching of shoppers and products: each shopper buys a product picked at random every week, without any pattern.],
)

- Shoppers and the products they buy, or viewers and the films they rate.
- Freelancers or temporary workers and the many clients they work for.
- Callers and the call-centre agents who answer them.

#calepin.chunk(echo: true, eval: false)[
```r
n_indiv <- 10000; n_year <- 10; n_group <- 435   # indiv_id: the shopper, year: the week, group_id: the product
d <- data.frame(indiv_id = rep(1:n_indiv, each = n_year), year = rep(1:n_year, n_indiv))
d$group_id <- sample(n_group, nrow(d), replace = TRUE)
d$x1 <- rnorm(nrow(d))
d$y <- d$x1 + rnorm(n_indiv)[d$indiv_id] + rnorm(n_year)[d$year] + rnorm(n_group)[d$group_id] + rnorm(nrow(d))
lm_xtx(y ~ x1 | indiv_id + year + group_id, d)
```
]

== Round robin

Students and their teachers. Every year, each student moves up to the next teacher in line, as a class moves up to the teacher of the grade above. Over time, a student has a run of consecutive teachers. Students who start with different teachers follow the same line, a few teachers ahead or behind. In the simulated data the line closes into a loop: after the last teacher comes the first.

#figure(
  dgp-figure("round-robin"),
  caption: [Round robin of students and teachers: each student (row) has a run of consecutive teachers, one a year, and starts a few teachers after the student above. The last student goes on with the first teachers.],
)

- Students passed from the teachers of one grade to those of the next.
- Medical residents rotating through wards, or staff on a fixed rota.
- Surveys that rotate overlapping cohorts.

#calepin.chunk(echo: true, eval: false)[
```r
n_indiv <- 10000; n_year <- 10; n_group <- 435   # indiv_id: the student, group_id: the teacher
d <- data.frame(indiv_id = rep(1:n_indiv, each = n_year), year = rep(1:n_year, n_indiv))
d$group_id <- rep_len(1:n_group, nrow(d))
d$x1 <- rnorm(nrow(d))
d$y <- d$x1 + rnorm(n_indiv)[d$indiv_id] + rnorm(n_year)[d$year] + rnorm(n_group)[d$group_id] + rnorm(nrow(d))
lm_xtx(y ~ x1 | indiv_id + year + group_id, d)
```
]

== Low mobility

Workers and their firms. Workers stay at the same firm from one year to the next and change only now and then: each year, a worker leaves for another firm, picked at random, with a small probability.

#figure(
  dgp-figure("low-mobility"),
  caption: [Low mobility of workers between firms: workers spend most of their years at one firm (dark cells) and change only now and then.],
)

- Workers and firms in matched employer-employee data.
- Patients and their physicians.
- Students and their schools.

#calepin.chunk(echo: true, eval: false)[
```r
n_indiv <- 10000; n_year <- 10; n_group <- 435   # indiv_id: the worker, group_id: the firm
d <- data.frame(indiv_id = rep(1:n_indiv, each = n_year), year = rep(1:n_year, n_indiv))
# a new spell in a worker's first year, and when they move (8% of years)
spell <- cumsum(d$year == 1 | runif(nrow(d)) < 0.08)
d$group_id <- sample(n_group, max(spell), replace = TRUE)[spell]
d$x1 <- rnorm(nrow(d))
d$y <- d$x1 + rnorm(n_indiv)[d$indiv_id] + rnorm(n_year)[d$year] + rnorm(n_group)[d$group_id] + rnorm(nrow(d))
lm_xtx(y ~ x1 | indiv_id + year + group_id, d)
```
]

= Packages

In memory:

- `xtx.fit::lm_xtx()`
- `fixest::feols()`

In database (DuckDB):

- `xtx.fit::lm_xtx()`
- `dbreg::dbreg()`

= Algorithms

- `fixest` and `pyfixest` demean the data by alternating projections: they subtract the means of each fixed effect in turn from the outcome and from every regressor, sweeping over the rows until nothing changes, then run least squares on the demeaned data. The number of sweeps depends on how individuals are matched with groups: one on a balanced panel, a few with random matching, many with round robin.
- `xtx.fit` never demeans. A fixed number of passes over the rows computes sums (cross-products of the regressors, their sums within each level, and counts of the levels that occur together), then a linear system over the levels of the fixed effects is solved: the largest fixed effect is eliminated exactly, the others by a direct factorization (few levels) or by conjugate gradients, whichever costs less. `options(xtx.fe_precond = "jacobi")` or `"ichol"` forces a preconditioner, and `xtx.fe_form_max` sets when the reduced system is formed (`0` never, `Inf` always).

The time of the first grows with the number of sweeps, so with the data generating process; the time of the second depends on it much less.

== Solver

`lm_xtx(y ~ x | f1 + f2)` absorbs the fixed effects without demeaning (`R/absorb.R`, `R/absorb_db.R` for remote data and `src/fe_solver.c` of `xtx.fit`, on the grouped sums and crosstabs of `xtx`, `src/fe.c`; the fit in `R/fe.R`). Write the model $y = X b + F a + e$, with $F$ the dummies of the $K$ fixed effects and $W$ the weights. With

$ S = F' W X, quad s = F' W y, quad K = F' W F, $

the Frisch-Waugh-Lovell moments are

$ X' M X = X' W X - S' K^(-) S, quad X' M y = X' W y - S' K^(-) s. $

Every input is a sum over rows: $X' W X$ and $X' W y$ are products with the design, $S$ and $s$ are grouped sums, and $K$ has the level counts on its diagonal blocks and the crosstabs of pairs of fixed effects off the diagonal. The remaining work is the solve with $K$, whose size is the number of levels and not the number of rows:

- the largest fixed effect is eliminated analytically, since its block of $K$ is diagonal;
- the Schur complement over the other fixed effects is a sparse, symmetric, singular system whose diagonal blocks are weighted graph Laplacians. One level per connected component is set to zero;
- it is solved by the cheapest of three methods, chosen from their costs before anything is formed. One pass over the crosstab $N$ of the largest fixed effect with the others gives the diagonal of the system and $P$, the operations of forming it. With the bound $B$ = `xtx.fe_form_max` (25) times the nonzeros of $N$: when $P + m^3 \/ 30$ is within $B$ ($m$ levels; a dense operation costs about a tenth of a sparse one), the system is formed and factored by a pivoted dense Cholesky, which also gives the rank; otherwise, when $P$ and the cost of an incomplete factor are within $B$ and the formed system has no more nonzeros than $N$, conjugate gradients run on the formed matrix with an incomplete Cholesky preconditioner (low mobility between levels); otherwise they run without forming it, with a diagonal preconditioner (high mobility, or many levels of the other fixed effects per level of the largest, as in long panels). The factor 25 is where formed and matrix-free conjugate gradients take the same time, cost of forming included;
- a level whose diagonal in the system is at rounding level relative to its weight (below $10^(-11)$) is redundant and set to zero before the solve. With three or more fixed effects the system can stay singular after the references are removed: the dense factorization sets the levels of its negligible pivots to zero, and conjugate gradients, when a search direction has no curvature, remove the part of the residual outside the range of the system and continue, which gives a valid solution without growing along the null space.

The same solve gives the values of the fixed effects. The coefficients are then refined from residuals computed row by row, which corrects the rounding of the one-pass sums: one step, whose residuals are computed again only when the correction is not negligible. Cluster-robust scores are also sums: grouped column sums of $w e X$, minus a correction from the crosstab of clusters and fixed effects.

For a GLM with fixed effects, the weighted least squares step of each IRLS iteration is this estimator, with the working weights (`R/fe_glm.R`). The reduced system is formed and solved again at each iteration, with the new weights.

Remotely (`R/absorb_db.R`), the rows are selected in the database, singletons included, and the largest fixed effect stays there: the sums within its levels and its crosstab with the other fixed effects are temporary tables, and what it adds to the moments and to the right-hand sides of the reduced system are aggregates of these tables. R reads the sums within the levels of the other fixed effects and the crosstab, and forms the reduced system or not by the rule of the fit in memory. The values of the largest fixed effect are a table too, joined to the rows for the residuals. At the end, the values of a fixed effect are read when it has at most `getOption("xtx.fe_levels_max", 5e6)` levels; beyond, they stay in the database, where `fitted()`, `residuals()` and `predict()` look them up. A GLM keeps them there during its iterations. Memory in R grows with the number of coefficients, of levels of the other fixed effects and of non-empty cells of that crosstab (at least one per level of the largest fixed effect), and not with the number of rows.

The two diagrams follow a fit from the call down, with the conditions that the code tests. In the first, the rows are prepared once; one weighted least squares step then computes the sums, eliminates the largest fixed effect, solves the reduced system and refines the solution, and a GLM repeats that step with new working weights until its deviance converges. FE stands for fixed effect and $z$ for the response of the step. An option named in a node forces that branch or moves its threshold.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-alt-text: "Flowchart of a fit with fixed effects, from the call to the fit. A first decision separates data in memory from data in a database. On each side: the rows and the removal of singletons, the sums over rows (in memory by a structured kernel that treats continuous and categorical terms differently, or by row kernels; in the database by SQL aggregates, the largest fixed effect staying there), then the elimination of the largest fixed effect, with a direct solution when there is one fixed effect. Both sides meet at the reduced system, solved in R, followed by the pivoted Cholesky factorization of the moments, one refinement step, and for a GLM a loop back to the sums with new working weights until the deviance converges. At the end, cluster scores, and the values of the fixed effects read into R or left in the database.",
)[
```mermaid
%%{init: {"htmlLabels": false, "theme": "neutral", "themeVariables": {"lineColor": "#808080", "fontSize": "14px"}, "flowchart": {"wrappingWidth": 400, "nodeSpacing": 14, "rankSpacing": 26, "padding": 8}}}%%
flowchart TD
  call["lm_xtx(y ~ x | f1 + f2), glm_xtx()"] --> src{"data: DBI connection<br/>or Parquet paths?"}
  src -- "no: in memory" --> mrow
  src -- "yes: database" --> drow

  subgraph ROWM["Rows, in memory"]
    mrow["Model frame and design; rows<br/>with a missing value dropped"] --> mrm{"fixef.rm<br/>= 'none'?"}
    mrm -- no --> msing["Code each FE, count the rows<br/>per level, drop singletons<br/>(GLM: also levels with a<br/>response all 0 or all 1);<br/>repeat until none is dropped"]
  end

  subgraph ROWD["Rows, in the database"]
    drow["Remote frame, the design as SQL;<br/>rows with a missing value filtered"] --> drm{"fixef.rm<br/>= 'none'?"}
    drm -- no --> dsing["Table of the levels to drop<br/>per FE (GROUP BY, HAVING<br/>COUNT(*) = 1), their rows<br/>filtered out; repeat until<br/>no row is dropped"]
  end

  mrm -- yes --> ctr
  msing --> ctr
  drm -- yes --> ctr
  dsing --> ctr
  ctr{"xtx.fe_center, a numeric<br/>variable with |mean| > sd,<br/>and an exact shift?"}
  ctr -- "yes: variables shifted,<br/>coefficients mapped<br/>back at the end" --> wls
  ctr -- no --> wls
  wls(["Least squares of z on X and the FE, weights w<br/>(GLM: working response and weights)"])
  wls -- "rows in memory" --> mxx
  wls -- "rows in the database" --> dxx

  subgraph SUMM["Sums, in memory: C kernels"]
    mxx["X'WX, X'Wz: products<br/>with the design"] --> mst{"structured<br/>kernel applies?"}
    mst -- "yes: one pass,<br/>all FE" --> mterm{"term has<br/>a factor?"}
    mterm -- "no:<br/>continuous" --> mnum["Sums of<br/>w x per<br/>FE level"]
    mterm -- "yes:<br/>categorical" --> mfac["Sums of w x<br/>per (FE level,<br/>factor cell),<br/>contracted with<br/>the contrasts"]
    mst -- no --> mrowk["Row<br/>kernels:<br/>one pass<br/>per FE"]
    mnum --> mct["Crosstabs (sparse) of the largest FE<br/>with the others, and of the others"]
    mfac --> mct
    mrowk --> mct
  end

  subgraph SUMD["Sums, in the database: SQL"]
    dxx["X'WX, X'Wz in one scan: sums of<br/>products (continuous terms), grouped<br/>by factor cell and contracted with<br/>the contrasts in R (categorical)"] --> dview["View of the rows: one expression<br/>per column of the design, z, w,<br/>the FE keys"]
    dview --> dbig["COUNT(DISTINCT) per FE: the<br/>largest stays in the database"]
    dbig --> dlv["Largest FE: table<br/>of the sums of<br/>w and w [X z]<br/>per level"]
    dbig --> doth["Other FE:<br/>the same sums,<br/>read into R"]
  end

  mct --> mone
  dlv --> done
  doth --> done

  subgraph ELIMM["Elimination, in memory"]
    mone{"one FE?"}
    mone -- no --> melim["Largest FE (most<br/>levels) eliminated;<br/>one reference level<br/>per connected<br/>component of its<br/>graph with each<br/>other FE"]
    mone -- yes --> mdir["Direct: sums<br/>divided by<br/>the level<br/>weights"]
  end

  subgraph ELIMD["Elimination, in the database"]
    done{"one FE?"}
    done -- no --> dct["Crosstab of the largest<br/>FE with the others: a<br/>table; its products with<br/>the sums: aggregates;<br/>read into R (sparse)<br/>for the system"]
    dct --> dref["Largest FE eliminated;<br/>one reference level per<br/>connected component"]
    done -- yes --> ddir["Direct:<br/>aggregates<br/>of the table<br/>of sums"]
  end

  melim --> red
  dref --> red
  red[["Reduced system over the levels of the<br/>other FE, solved in R: second diagram"]]
  red --> coef
  mdir --> coef
  ddir --> coef
  coef["X'MX = X'WX − S'K⁻S: pivoted Cholesky,<br/>collinear columns dropped"]
  coef --> refine["Refinement, one step (xtx.fe_refine):<br/>residuals from the rows, then a correction<br/>(database: one scan, the values of<br/>the largest FE in a table)"]
  refine --> fin{"lm, and the correction<br/>lowers rss by more<br/>than 1e-20 rss?"}
  fin -- "yes: residuals computed<br/>again, one more pass" --> glm
  fin -- no --> glm
  glm{"GLM?"}
  glm -- yes --> dev["Linear predictor and deviance (database:<br/>lookups in the tables of FE values)"]
  dev --> bad{"deviance not finite,<br/>or means not valid?"}
  bad -- "yes: step halving<br/>(database: tables averaged)" --> conv
  bad -- no --> conv
  conv{"|Δdev| / (0.1 + |dev|)<br/>< epsilon?"}
  conv -- "no: new<br/>weights" --> wls
  conv -- yes --> fit
  glm -- no --> fit
  fit(["Fit"])
  fit --> cl{"vcov =<br/>~cluster?"}
  cl -- yes --> score["Scores: sums of w e X within<br/>clusters, less a correction for<br/>the FE not nested in them<br/>(database: computed there)"]
  fit --> big{"database, and an FE<br/>with more levels than<br/>xtx.fe_levels_max (5e6)?"}
  big -- yes --> left["Its values stay<br/>in a table of<br/>the database"]
  big -- no --> read["FE values<br/>in R:<br/>fit$fixef"]
```
]

Three conditions are abridged in the diagram. Centering shifts the numeric variables whose mean is larger than their standard deviation, when the shifted design is an exact linear transform of the design; if a collinear column prevents mapping the coefficients back, the design is fitted as it is. The structured kernel computes the sums of every term from its factor codes and numeric variables, without the columns of the design; it applies to a design with finite values, when its sums within the levels of each fixed effect hold at most $max(2^25, 2 (p + 1) G)$ numbers, for $p$ columns and $G$ levels (`options(xtx.structured = FALSE)` turns it off). With `xtx.fe_refine` set to a count, that many refinement steps are taken and a linear model always computes its residuals again.

The second diagram is the solver of the reduced system $R = A - N' D^(-1) N$, with $N$ the crosstab of the largest fixed effect with the others, $D$ the weights of its levels and $m$ the levels of the other fixed effects, less the references. Nonzeros (nnz) are counted in the lower triangle of $R$, and the cost of IC(0) is the sum of its squared column counts.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "70%",
  fig-alt-text: "Flowchart of the solver of the reduced system. Levels at rounding level are set to zero. One pass over the crosstab N gives the diagonal and P, the cost of forming the system. The dense pivoted Cholesky is chosen when it is forced or when P plus m cubed over 30 is within 25 times the nonzeros of N; otherwise the system is formed for conjugate gradients with an incomplete Cholesky preconditioner when P and the cost of the incomplete factor are within that bound and the system has no more nonzeros than N, or when that preconditioner is forced; otherwise it is applied without being formed, with the Jacobi preconditioner. Jacobi also replaces the incomplete factor when it is forced or when the factorization breaks down. When a search direction has no curvature, the part of the residual outside the range of the system is removed and the iterations continue.",
)[
```mermaid
%%{init: {"htmlLabels": false, "theme": "neutral", "themeVariables": {"lineColor": "#808080", "fontSize": "14px"}, "flowchart": {"wrappingWidth": 400, "nodeSpacing": 20, "rankSpacing": 26, "padding": 10}}}%%
flowchart TD
  sys["Reduced system R = A − N' D⁻¹ N over the m levels<br/>of the other FE, less the references"] --> scan["One pass over N: the diagonal of R and<br/>P, the operations of forming R"]
  scan --> null["Levels whose diagonal is below 1e-11 times<br/>their weight: redundant, set to zero"]
  null --> dense{"xtx.fe_solver = 'dense', or 'auto' and<br/>P + m³/30 ≤ B?<br/>(B = xtx.fe_form_max × nnz(N), 25)"}
  dense -- yes --> chol["R formed; dense pivoted Cholesky, factored once:<br/>gives the rank; levels of pivots<br/>at rounding level set to zero"]
  chol --> sol
  dense -- no --> forced{"xtx.fe_precond = 'ichol'?"}
  forced -- "yes: always formed" --> formed
  forced -- no --> caps{"P ≤ B, IC(0) cost ≤ B<br/>and nnz(R) ≤ nnz(N)?"}
  caps -- yes --> formed["R formed: sparse,<br/>lower triangle"]
  caps -- "no: give up (at once when P > B)" --> free["R not formed:<br/>R v = A v − N' D⁻¹ (N v),<br/>two passes over N"]
  formed --> pre{"xtx.fe_precond<br/>= 'jacobi'?"}
  pre -- no --> ic["IC(0) of R (two FE) or of its<br/>block diagonal (three or more)"]
  ic --> icok{"non-positive<br/>pivot?"}
  icok -- yes --> jac
  icok -- no --> pcg
  pre -- yes --> jac["Jacobi: the<br/>diagonal of R"]
  free --> jac
  jac --> pcg["Conjugate gradients, the columns in blocks<br/>of four (one cache line per level),<br/>until the backward error is at most 1e-12"]
  pcg --> brk{"search direction p with no curvature<br/>(p'Rp ≤ 1e-11 p'Dp: R singular)?"}
  brk -- yes --> defl["Part of the residual outside the range of R<br/>removed; the solution loses its part along p"]
  defl --> pcg
  brk -- "no: converged" --> sol(["Values of the other FE; those of<br/>the largest FE by substitution"])
```
]

= Time

Median time of one fit with ten regressors, in seconds, by number of observations. Each panel is a data generating process, each line a package (dashed when the data stay in DuckDB). Both axes are on log scales. A line that stops early means that the fit did not finish at the next size (see Protocol).

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 8.5,
  fig-alt-text: "Median fitting time with ten regressors by number of observations, log-log scale, for lm_xtx and feols in memory and lm_xtx and dbreg on DuckDB, one panel per data generating process: balanced panel, random matching, round robin, low mobility.",
)[
```r
x <- res[!is.na(res$seconds), ]
if (nrow(x) == 0) no_data("No timed fits.") else panel_plot(x, "seconds", "Median seconds")
```
]

= Memory

Extra peak memory of one fit with ten regressors, in MB, by number of observations, with the same panels and lines.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 8.5,
  fig-alt-text: "Extra peak resident memory of one fit with ten regressors by number of observations, log-log scale, for lm_xtx and feols in memory and lm_xtx and dbreg on DuckDB, one panel per data generating process.",
)[
```r
x <- res[!is.na(res$mem_mb), ]
x$mem <- pmax(x$mem_mb, 0.1)
if (nrow(x) == 0) no_data("No memory measurements.") else panel_plot(x, "mem", "Extra peak memory, MB")
```
]

= At scale

The balanced panel and random matching with ten regressors, at 10 and 50 million observations, for three fits only: `lm_xtx()` in memory, `lm_xtx()` on DuckDB reading the Parquet file, and `feols()`. The protocol is the same, with a time limit of its own, and without reference coefficients.

#calepin.chunk(echo: false, results: "typst")[
```r
if (is.null(sc)) {
    cat("_Not run yet._ These results will come with the full run of the benchmark.\n")
} else {
    if (any(sc$provisional)) cat("*Provisional results* (reduced grid: ", paste(fmt_n(sort(unique(sc$n))), collapse = ", "), " observations).\n\n", sep = "")
    m <- sc[sc$status %in% c("skipped", "killed", "error"), ]
    if (nrow(m) > 0) {
        cat("Missing points: ", paste(sprintf("%s, %s, %s rows: %s", m$package, tolower(m$process), fmt_n(m$n),
            ifelse(m$status == "killed", paste("stopped after", durations(m$kill_s)),
                   ifelse(m$status == "skipped", "not run (too slow at a smaller size)", "failed"))), collapse = "; "),
            ".\n", sep = "")
    }
}
```
]

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 6,
  fig-alt-text: "Median fitting time and extra peak memory at 10 and 50 million observations, log scales, for lm_xtx in memory, lm_xtx on DuckDB and feols, on the balanced panel and with random matching (columns).",
)[
```r
# No figure until the at-scale grid has run
if (!is.null(sc)) {
    x <- sc[!is.na(sc$seconds), ]
    long <- if (nrow(x) > 0) rbind(
        data.frame(x[c("package", "n", "process")], what = "Median seconds", value = x$seconds),
        data.frame(x[c("package", "n", "process")], what = "Extra peak memory, MB", value = pmax(x$mem_mb, 0.1)))
    if (!is.null(long)) long$what <- factor(long$what, c("Median seconds", "Extra peak memory, MB"))
    print(if (nrow(x) == 0) no_data("No fit finished at scale.") else
    ggplot(long, aes(n, value, colour = package)) +
        geom_line(linewidth = 0.8) + geom_point(size = 2) +
        facet_grid(what ~ process, scales = "free_y", switch = "y") +
        scale_x_log10(labels = scales::label_number(scale_cut = scales::cut_short_scale()),
                      breaks = sort(unique(x$n))) +
        scale_y_log10(labels = scales::label_number(drop0trailing = TRUE, big.mark = ",")) +
        scale_colour_manual(values = pkgs[levels(droplevels(x$package))]) +
        labs(x = "Observations (log scale)", y = NULL, colour = NULL) +
        theme_minimal(base_size = 13) +
        theme(legend.position = "bottom", strip.placement = "outside"))
}
```
]

#calepin.chunk(echo: false, results: "verbatim")[
```r
if (!is.null(scale_machine)) cat(scale_machine, sep = "\n")
```
]

= Accuracy

Largest absolute difference between each package's coefficients and those of `feols()` at a tight tolerance, over every fit.

#calepin.chunk(echo: false, results: "typst")[
```r
# One row per package in the results, whether or not it has a comparison
present <- levels(droplevels(res$package))
acc <- data.frame(Package = present)
acc$diff <- vapply(present, function(p) {
    d <- res$max_coef_diff[res$package == p & !is.na(res$max_coef_diff)]
    if (length(d)) format(max(d), digits = 2)
    else if (old_protocol && !"feols" %in% present) "not available (feols reference not run)"
    else "not available (no reference for these fits)"
}, "")
names(acc)[2] <- "Largest coefficient difference"
tinytable::tt(acc)
```
]

= Protocol

- *Data.* 1,000 to 1 million observations with ten regressors: for $n$ observations, $n slash 10$ individuals over 10 years and $n slash 230$ groups. Each dataset is simulated once and saved as a Parquet file.
- *Models.* `y ~ x1 + ... + x10 | indiv_id + year` on the balanced panel, with `+ group_id` on the other processes; iid standard errors.
- *One thread.* Every package and the BLAS run on one thread, and the whole run is pinned to one CPU core.
- *Time.* Each fit runs in a fresh R process: one warmup fit, then the median of three. In-memory fits read the data before the clock starts; DuckDB fits query the Parquet file, so their time includes reading it.
- *Memory.* Peak resident memory during the warmup fit, over its level just before. The data frame of the in-memory fits is not counted.
#calepin.chunk(echo: false, results: "typst")[
```r
stopped_sooner <- if (nrow(short) > 0) {
    paste0(" (", paste(sprintf("%s for %s on %s", durations(short$kill_s), short$package, tolower(short$process)),
                       collapse = "; "), ")")
}
cat("- *Limits.* A fit that takes more than ", duration(limit), " is timed once, and the package is not run at larger sizes. A fit is stopped after ",
    duration(kill), stopped_sooner, ". `dbreg()` runs with its limit of alternating projections raised from 100 to 10,000.\n", sep = "")
cat("- *Accuracy.* Coefficients are compared with those of `feols()` at a tight tolerance (`fixef.tol = 1e-11`), fitted outside the timed runs.\n", sep = "")
```
]

#calepin.chunk(echo: false, results: "verbatim")[
```r
cat(machine, sep = "\n")
```
]

= Code

The benchmark is `website/benchmarks/fixed_effects.R`. It simulates each dataset once with `fixed_effects/simulate.R` and this function:

#bench-code("fixed_effects/dgp")

Each fit runs in a fresh R process with this script (the reference fits run separately, in `fixed_effects/reference.R`):

#bench-code("fixed_effects/cell")
