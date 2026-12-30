if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("duckdb unavailable")
library(XtX)
source("helpers.R")
con <- test_con()
set.seed(42)
d <- data.frame(x = sample(1:5, 500, TRUE), f = sample(letters[1:3], 500, TRUE),
                g = sample(1:7, 500, TRUE), y = rnorm(500), z = rnorm(500), w = runif(500))
DBI::dbWriteTable(con, "comp_test", d, overwrite = TRUE)
log <- new.env()
old <- options(xtx.sql_log = log)
D <- design_matrix(~ x * f, con, table = "comp_test")
y <- with(D, y)
w <- with(D, w)
z <- with(D, z)
g <- design_groups(D, "g")
X <- model.matrix(~ x * f, d)
expect_equal(length(log$sql), 0L)
out <- design_fuse({
    A <- crossprod(D, w * D)
    b <- crossprod(D, w * y)
    beta <- solve(A, b)
    e <- y - D %*% beta
    S <- crossprod(g, (w * e) * D)
    list(beta = beta, plain = crossprod(D), rss = sum(e^2), n = nrow(D),
         rhs = crossprod(D, cbind(y, z)), yz = crossprod(y, z),
         meat = crossprod(D, (w * e)^2 * D), cluster = crossprod(S),
         other = crossprod(D, z), mixed = sum((e + z)^3 * w))
}, compress = TRUE)
expect_equal(colnames(D), colnames(X))
expect_equal(nrow(D), nrow(d))
options(old)
expect_equal(length(log$sql), 1L)
expect_true(grepl("GROUP BY", log$sql[[1L]]))
beta <- solve(crossprod(X, d$w * X), crossprod(X, d$w * d$y))
e <- d$y - drop(X %*% beta)
scores <- rowsum((d$w * e) * X, d$g)
expect_equal(out$beta, beta)
expect_equal(out$n, 500)
expect_equal(out$rhs, crossprod(X, with(d, cbind(y, z))))
expect_equal(out$yz, crossprod(d$y, d$z))
expect_equal(out$plain, crossprod(X))
expect_equal(out$rss, sum(e^2))
expect_equal(out$meat, crossprod(X, (d$w * e)^2 * X))
expect_equal(out$cluster, crossprod(scores))
expect_equal(out$other, crossprod(X, d$z))
expect_equal(out$mixed, sum((e + d$z)^3 * d$w))
expect_error(design_fuse({ y^2 }, compress = TRUE), "individual row")
expect_error(design_fuse({ sum(y^0.5) }, compress = TRUE), "power")
old <- options(xtx.remote_compress_max = 1)
expect_error(design_fuse({ crossprod(D) }, compress = TRUE), "more cells")
options(old)
check <- design_fuse({
    A <- crossprod(D, weights = "w")
    report <- design_explain(A, analyze = TRUE)
    list(A = A, report = report, b = crossprod(D, "y"))
}, compress = TRUE)
expect_equal(check$A, crossprod(X, d$w * X))
expect_equal(check$b, crossprod(D, "y"))
expect_true("block compression" %in% check$report$optimizations)
expect_equal(nrow(check$report$statements), 1L)
fit <- design_fuse({
    R <- chol(crossprod(D, w * D))
    rhs <- crossprod(D, w * y)
    b <- solve(R, solve(t(R), rhs))
    list(b = b, R = R, rss = sum((y - D %*% b)^2))
}, compress = TRUE)
expect_equal(fit$b, beta)
expect_equal(fit$rss, sum(e^2))
expect_equal(chol2inv(fit$R), unname(solve(crossprod(X, d$w * X))))

## A fresh layout learns the levels of its columns in the same scan as the
## products. Preserve numeric factor ordering, exclude incomplete rows,
## and reuse both the column layout and the count after the block.
DBI::dbExecute(con, "CREATE OR REPLACE TABLE comp_levels AS
    SELECT i::DOUBLE y, i%5 AS x, (i%2 = 0) AS flag,
           CASE WHEN i%3=0 THEN 10 ELSE 2 END AS k,
           CASE WHEN i%4=0 THEN 'b' ELSE 'a' END AS f,
           CASE WHEN i=1 THEN NULL WHEN i=2 THEN 'NaN'::DOUBLE ELSE (i%7)::DOUBLE END AS z
    FROM range(50) t(i)")
d2 <- DBI::dbReadTable(con, "comp_levels")
for (formula in list(~ z * f + factor(k) + flag, ~ 0 + f + as.character(k) + z,
                     y ~ f * factor(k) + z, ~ log(z + 1) + f)) {
    ref <- model.matrix(formula, d2)
    log <- new.env()
    old <- options(xtx.sql_log = log)
    D2 <- design_matrix(formula, con, table = "comp_levels")
    y2 <- with(D2, y)
    ans <- design_fuse({ list(A = crossprod(D2), b = crossprod(D2, y2)) }, compress = TRUE)
    expect_equal(colnames(D2), colnames(ref))
    expect_equal(nrow(D2), nrow(ref))
    options(old)
    ## (factor(k) also has the values that occur only in incomplete rows)
    expect_equal(length(log$sql), 1L + any(all.names(formula) == "factor"))
    expect_equal(ans$A, crossprod(ref))
    expect_equal(ans$b, crossprod(ref, d2$y[complete.cases(d2)]))
    expect_null(D2$cache$cell_levels)
}
