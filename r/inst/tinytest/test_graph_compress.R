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
X <- model.matrix(~ x * f, d)
expect_equal(length(log$sql), 0L)
a <- design_cells(D, y = y, z = z, yy = y * y, yz = y * z, w = w, wy = w * y,
                  ww = w * w, wwy = w * w * y, wwyy = w * w * y * y,
                  ws = w * (y + z), wss = w * (y + z)^2, wsss = w * (y + z)^3, by = "g")
expect_equal(colnames(D), colnames(X))
expect_equal(nrow(D), nrow(d))
options(old)
expect_equal(length(log$sql), 1L)
expect_true(grepl("GROUP BY", log$sql[[1L]]))
expect_identical(names(a), c("X", "n", "totals", "by"))
expect_identical(names(a$totals), c("y", "z", "yy", "yz", "w", "wy", "ww", "wwy", "wwyy", "ws", "wss", "wsss"))
expect_equal(nrow(a$X), nrow(unique(d[c("x", "f", "g")])))
expect_identical(colnames(a$X), colnames(X))
expect_true(is.double(a$n))
expect_equal(sum(a$n), nrow(X))
expect_equal(rowsum(a$X * a$n, a$by), rowsum(X, d$g))
expect_equal(crossprod(a$X, a$X * a$n), crossprod(X))

## Use only the returned table from here. The weighted products, residual
## moments and clustered scores are all sums of known cell totals.
A <- a$X
m <- a$totals
G <- crossprod(A, A * m$w)
rhs <- crossprod(A, m$wy)
b <- solve(G, rhs)
eta <- drop(A %*% b)
S <- rowsum(A * (m$wy - m$w * eta), a$by)
rss <- sum(m$yy - 2 * eta * m$y + eta^2 * a$n)
robust <- m$wwyy - 2 * eta * m$wwy + eta^2 * m$ww
mixed <- sum(m$wsss - 3 * eta * m$wss + 3 * eta^2 * m$ws - eta^3 * m$w)
beta <- solve(crossprod(X, d$w * X), crossprod(X, d$w * d$y))
e <- d$y - drop(X %*% beta)
scores <- rowsum((d$w * e) * X, d$g)
expect_equal(b, beta)
expect_equal(crossprod(A, cbind(y = m$y, z = m$z)), crossprod(X, with(d, cbind(y, z))))
expect_equal(sum(m$yz), sum(d$y * d$z))
expect_equal(rss, sum(e^2))
expect_equal(crossprod(A, robust * A), crossprod(X, (d$w * e)^2 * X))
expect_equal(crossprod(S), crossprod(scores))
expect_equal(crossprod(A, m$z), crossprod(X, d$z))
expect_equal(mixed, sum((e + d$z)^3 * d$w))
expect_equal(G, crossprod(X, d$w * X))
R <- chol(G)
expect_equal(solve(R, solve(t(R), rhs)), beta)
expect_equal(chol2inv(R), unname(solve(crossprod(X, d$w * X))))

## No response or group is needed for a table of counts.
counts <- design_cells(D)
expect_null(counts$by)
expect_identical(counts$totals, list())
expect_equal(nrow(counts$X), nrow(unique(d[c("x", "f")])))
expect_equal(crossprod(counts$X, counts$X * counts$n), crossprod(X))
## A fresh layout learns the levels of its columns in the same scan as the
## products. Preserve numeric factor ordering, exclude incomplete rows,
## and reuse both the column layout and the count after the scan.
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
    ans <- design_cells(D2, y = y2)
    expect_equal(colnames(D2), colnames(ref))
    expect_equal(nrow(D2), nrow(ref))
    options(old)
    ## (factor(k) also has the values that occur only in incomplete rows)
    expect_equal(length(log$sql), 1L + any(all.names(formula) == "factor"))
    expect_equal(crossprod(ans$X, ans$X * ans$n), crossprod(ref))
    expect_equal(crossprod(ans$X, ans$totals$y), crossprod(ref, d2$y[complete.cases(d2)]))
    expect_null(D2$cache$cell_levels)
}
test_con_done(con)
