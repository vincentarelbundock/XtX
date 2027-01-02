if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

if (!requireNamespace("duckdb", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
con <- test_con()
set.seed(5)
n <- 600
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = rnorm(n),
    w = runif(n),
    yr = sample(1:5, n, TRUE),
    f = sample(letters[1:4], n, TRUE),
    id = sample(1:80, n, TRUE)
)
d$x[5:9] <- NA
d$z[20:22] <- NA
DBI::dbWriteTable(con, "d", d)
log <- new.env()
op <- options(xtx.sql_log = log)
queries <- function(expr) {
    log$sql <- NULL
    force(expr)
    log$sql
}
D <- design_matrix(~ x + factor(yr) + f, con, table = "d", na.action = na.omit)
D0 <- design_matrix(~x, con, table = "d", na.action = na.omit)
y <- with(D, y)
z <- with(D, z) # has missing values
w <- with(D, w)
g <- design_groups(D, "id")
h <- design_groups(D, "yr")
nan <- with(D, ifelse(y > 2, NaN, y))
none <- D[with(D, y > 100), ]
ops <- expression(
    xtx = crossprod(D),
    xty = crossprod(D, y),
    xtwx = crossprod(D, w * D),
    xtwy = crossprod(D, w * y),
    yz = crossprod(D, cbind(y, z)),
    zz = crossprod(cbind(y, z)),
    ss = sum(y^2),
    m = mean(y),
    mz = mean(z, na.rm = TRUE),
    r = range(y),
    rnan = max(nan),
    snan = sum(nan),
    mnan = min(nan, na.rm = TRUE),
    cs = colSums(D),
    cm = colMeans(cbind(y, w)),
    s1 = design_statistic(D, "sum", by = g),
    s2 = design_statistic(D, "mean", by = g, weights = w),
    s3 = design_statistic(D, "sum", by = h),
    s4 = design_statistic(cbind(y, w), "sum", by = g),
    s5 = design_statistic(cbind(y, z), "mean", by = g),
    ytwy = sum(w * y^2),
    small = crossprod(D0),
    small2 = crossprod(D0, with(D0, y)),
    empty = crossprod(none),
    empty2 = colSums(none),
    ss2 = sum((y - mean(y))^2),
    lazy = nrow(D %*% rep(1, ncol(D))),
    any = any(y > 100),
    nas = sum(is.na(z))
)
alone <- lapply(ops, function(e) eval(e))
## Reorder reductions on the same connection to detect stale sources.
for (k in 1:25) {
    pick <- if (k == 1) names(ops) else sample(names(ops), sample(2:8, 1))
    expect_equal(lapply(ops[pick], function(e) eval(e)), alone[pick], tolerance = 1e-9, info = paste(pick, collapse = " "))
}
## the same variables in another order: the same rows
same <- lapply(list(~ x + z, ~ z + x), design_matrix, data = con, table = "d", na.action = na.omit)
q <- queries(res <- list(a = crossprod(same[[1L]]), b = crossprod(same[[2L]])))
expect_identical(length(q), 2L)
expect_equal(res$a, res$b[c(1L, 3L, 2L), c(1L, 3L, 2L)])
expect_equal(res$a, crossprod(same[[1L]]))
## A first pass obtains the normal equations. A second uses the fitted coefficients.
fit <- function() {
    first <- design_prepare(function(X, y) {
        list(xtx = crossprod(X), xty = crossprod(X, y), total = sum(y))
    }, D, fixed = list(y = y), coefficients = NULL)()
    b <- solve(first$xtx, first$xty)
    m <- mean(y)
    step <- design_prepare(function(X, b, y) {
        e <- y - as.vector(X %*% b)
        list(rss = sum(e * e), meat = crossprod(X, (e * e) * X))
    }, D, fixed = list(y = y))
    z <- step(b = b)
    list(b = b, first = first$total + 1, meat = z$meat, r2 = 1 - z$rss / sum((y - m)^2))
}
z <- fit()
k <- d[complete.cases(d[c("x", "yr", "f")]), ]
ols <- lm(y ~ x + factor(yr) + f, k)
X <- model.matrix(ols)
expect_equal(c(z$b), unname(coef(ols)))
expect_equal(z$r2, summary(ols)$r.squared)
expect_equal(unname(z$meat), unname(crossprod(X * resid(ols))))
expect_equal(z$first, sum(k$y) + 1)
## The first failure interrupts evaluation unless the caller catches it.
bad <- with(D, y)
bad <- structure(c(list(), unclass(bad)), class = class(bad))
bad$sql <- "CAST(s.f AS DOUBLE)"
expect_error(sum(bad))
ran <- FALSE
expect_error(list(a = crossprod(D), b = sum(bad), c = { ran <- TRUE; sum(y) }), "onver")
expect_false(ran)
v <- list(a = crossprod(D), b = tryCatch(sum(bad), error = function(e) "caught"), c = sum(y))
expect_equal(v, list(a = alone$xtx, b = "caught", c = sum(y)))

con2 <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con2, "d", d[1:50, ])
D2 <- design_matrix(~ x + factor(yr) + f, con2, table = "d", na.action = na.omit)
expect_equal(list(a = crossprod(D), b = crossprod(D2)), list(a = alone$xtx, b = crossprod(D2)))

options(op)
DBI::dbDisconnect(con2, shutdown = TRUE)

## Two column summaries over a pending factor do not need its levels.
local({
    con <- test_con()
    on.exit(test_con_done(con))
    DBI::dbExecute(con, "CREATE TABLE empty AS SELECT NULL::VARCHAR AS k, 1 AS x")
    E <- design_matrix(~ k, con, table = "empty", na.action = na.omit)
    x <- design_column(E, "x")
    expect_equal(list(a = sum(x), b = sum(x * x)), list(a = 0, b = 0))
    expect_true(!is.null(XtX:::xtx_pending_schema(E)))
})

## Preserve the original database error even within a transaction.
local({
    con <- test_con()
    on.exit(test_con_done(con))
    DBI::dbExecute(con, "CREATE TABLE bad AS SELECT i AS x, CASE WHEN i = 7 THEN 'NA' ELSE '2' END AS f FROM range(9) AS r(i)")
    D <- design_matrix(~x, con, table = "bad")
    y <- design_column(D, "x")
    f <- with(D, DBI::SQL("CAST(s.f AS DOUBLE)"))
    for (begin in c(FALSE, TRUE)) {
        if (begin) DBI::dbExecute(con, "BEGIN")
        expect_error(list(a = crossprod(D, y), b = crossprod(D, f)), "Could not convert string 'NA'")
        if (begin) DBI::dbExecute(con, "ROLLBACK")
    }
})

## Independent layouts, condition handlers and contrasts.
local({
    con <- test_con()
    on.exit(test_con_done(con))
    set.seed(1)
    n <- 2500
    d <- data.frame(y = rnorm(n), x = rnorm(n), f = sample(letters[1:4], n, TRUE))
    DBI::dbWriteTable(con, "many", d)
    make <- function(f) suppressMessages(design_matrix(f, con, table = "many"))
    D <- make(~ x + f)
    y <- design_column(D, "y")
    X <- model.matrix(~ x + f, d)
    P <- model.matrix(~ poly(x, 2), d)
    new <- function() make(~ poly(x, 2))
    p <- new()
    expect_equal(list(a = crossprod(p), b = colSums(p)), list(a = crossprod(P), b = colSums(P)))
    p <- new()
    expect_equal(list(crossprod(p), colSums(p)), list(crossprod(P), colSums(P)))
    p <- new()
    q <- new()
    expect_equal(
        list(a = crossprod(p), b = crossprod(q), c = colSums(p)),
        list(a = crossprod(P), b = crossprod(P), c = colSums(P))
    )
    positive <- DBI::SQL("x > 0")
    expect_equal(crossprod(D[positive, ]), crossprod(X[d$x > 0, ]))
    expect_equal(crossprod(D), crossprod(X))
    seen <- NULL
    z <- withCallingHandlers(
        list(
            a = tryCatch(sum(y), warning = function(w) "caught"),
            b = { warning("of b"); sum(y^2) },
            c = suppressWarnings({ warning("of c"); sum(y) })
        ),
        warning = function(w) {
            seen <<- c(seen, conditionMessage(w))
            invokeRestart("muffleWarning")
        }
    )
    expect_equal(z, list(a = sum(d$y), b = sum(d$y^2), c = sum(d$y)))
    expect_identical(seen, "of b")
    sums <- function(y) {
        old <- options(contrasts = c("contr.sum", "contr.poly"))
        on.exit(options(old))
        sum(y)
    }
    z <- list(a = sums(y), b = colnames(make(~ x + f)))
    expect_equal(z, list(a = sum(d$y), b = colnames(X)))
})

## Never retry a failed statement, including a cancellation.
local({
    con <- test_con()
    on.exit(test_con_done(con))
    DBI::dbExecute(con, "CREATE TABLE nine AS SELECT i AS x, i % 3 AS g, 'cancelled' AS timeout FROM range(9) AS r(i)")
    D <- design_matrix(~x, con, table = "nine")
    y <- design_column(D, "g")
    step <- design_prepare(function(X, y) {
        list(G = crossprod(X), s = crossprod(X, y), t = sum(y))
    }, D, fixed = list(y = y), coefficients = NULL)
    old <- XtX:::xtx_query
    on.exit(utils::assignInNamespace("xtx_query", old, "XtX"), add = TRUE, after = FALSE)
    sent <- 0L
    say <- NULL
    utils::assignInNamespace("xtx_query", function(D, sql) {
        sent <<- sent + 1L
        stop(say)
    }, "XtX")
    for (say in c("ERROR: canceling statement due to statement timeout", "Query execution was interrupted",
                  "server closed the connection unexpectedly", "division by zero")) {
        sent <- 0L
        expect_error(list(a = crossprod(D), b = crossprod(D, y), c = sum(y)), say)
        expect_identical(sent, 1L)
        sent <- 0L
        expect_error(step(), say)
        expect_identical(sent, 1L)
    }
})
