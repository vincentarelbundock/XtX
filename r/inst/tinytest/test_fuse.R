## Named design_fuse() arguments run once each, in order.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

## in memory: the values, in order
D <- design_matrix(~ wt + factor(cyl), mtcars)
z <- design_fuse(b = crossprod(D), a = crossprod(D, mtcars$mpg), one = 1)
expect_identical(z, list(b = crossprod(D), a = crossprod(D, mtcars$mpg), one = 1))
local({
    here <- 3
    expect_identical(design_fuse(x = here, y = here + 1), list(x = 3, y = 4))
})
expect_identical(design_fuse(a = NULL, b = 2), list(a = NULL, b = 2))
expect_identical(length(design_fuse()), 0L)
expect_error(design_fuse(crossprod(D)), "Name each argument")
expect_error(design_fuse(a = 1, 2), "Name each argument")
expect_error(design_fuse(a = 1, a = 2), "unique")
expect_error(design_fuse(a = 1, b = stop("this one"), c = stop("not this one")), "this one")

## results that use earlier results
z <- design_fuse(a = 2, b = a + 1, c = a * b)
expect_identical(z, list(a = 2, b = 3, c = 6))
local({
    y <- 1:3
    a <- 10
    ## (an argument with the name of a variable: that variable; the later ones: the argument)
    expect_identical(design_fuse(y = sum(y), s = y + a, a = a + 1, t = a), list(y = 6L, s = 16, a = 11, t = 11))
    l <- list(q = 5)
    expect_identical(design_fuse(q = 1, r = l$q), list(q = 1, r = 5))
    m <- diag(2)
    expect_identical(design_fuse(i = 1, r = m[, i]), list(i = 1, r = c(1, 0)))
    ## (the name of a function is not a variable, and a result can be a NULL or a call)
    sum2 <- function(x) x + 1
    expect_identical(design_fuse(sum2 = 1, r = sum2(3)), list(sum2 = 1, r = 4))
    expect_identical(design_fuse(n = NULL, r = is.null(n)), list(n = NULL, r = TRUE))
    expect_identical(design_fuse(e = quote(stop("no")), r = class(e)), list(e = quote(stop("no")), r = "call"))
})
expect_error(design_fuse(b = no_such_variable, no_such_variable = 1), "no_such_variable")
ran <- 0
expect_error(design_fuse(a = stop("the first"), b = {ran <- a; 1}, c = b), "the first")
expect_identical(ran, 0)
through <- function(...) design_fuse(...)
expect_identical(through(a = 1, b = 2), list(a = 1, b = 2))
expect_error(through(a = 1, b = a), "`b` uses `a`")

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
fuse <- function(names) do.call(design_fuse, as.list(ops[names]))
for (k in 1:25) {
    pick <- if (k == 1) names(ops) else sample(names(ops), sample(2:8, 1))
    expect_equal(fuse(pick), alone[pick], tolerance = 1e-9, info = paste(pick, collapse = " "))
}

## Compare the actual sequence of statements to individual calls,
## including ingredients from the same design and different groups.
for (pick in list(c("xtx", "xty", "ss", "cs", "xtwx", "xtwy", "m"),
                  c("r", "m", "ss", "zz", "nas"), c("xtx", "ss", "xtwy", "ytwy"),
                  c("ytwy", "xtx", "xty"), c("xtx", "small"),
                  c("xtx", "xty", "small", "small2"), c("s4", "xtx", "xty"))) {
    direct <- queries(lapply(ops[pick], function(e) eval(e)))
    ## Freezing cbind() allocates a fresh projection name on each call.
    stable <- function(q) gsub("__xtx_f[0-9a-f]{8}_", "__xtx_f_", q)
    expect_identical(stable(queries(fuse(pick))), stable(direct), info = paste(pick, collapse = " "))
}
## the same variables in another order: the same rows
same <- lapply(list(~ x + z, ~ z + x), design_matrix, data = con, table = "d", na.action = na.omit)
q <- queries(res <- design_fuse(a = crossprod(same[[1L]]), b = crossprod(same[[2L]])))
expect_identical(length(q), 2L)
expect_equal(res$a, res$b[c(1L, 3L, 2L), c(1L, 3L, 2L)])
expect_equal(res$a, crossprod(same[[1L]]))
## A regression with robust errors and dependent named arguments.
fit <- function() {
    design_fuse(
        xtx = crossprod(D),
        xty = crossprod(D, y),
        k = 1,
        first = sum(y) + k,
        b = solve(xtx, xty),
        m = mean(y),
        rss = sum((y - D %*% b)^2),
        meat = crossprod(D, (y - D %*% b)^2 * D),
        tss = sum((y - m)^2),
        r2 = 1 - rss / tss
    )
}
z <- fit()
k <- d[complete.cases(d[c("x", "yr", "f")]), ]
ols <- lm(y ~ x + factor(yr) + f, k)
X <- model.matrix(ols)
expect_equal(c(z$b), unname(coef(ols)))
expect_equal(z$r2, summary(ols)$r.squared)
expect_equal(unname(z$meat), unname(crossprod(X * resid(ols))))
expect_equal(z$first, sum(k$y) + 1)
expect_error(design_fuse(a = crossprod(D), b = solve(a, "text"), c = sum(y)))
v <- design_fuse(a = design_fuse(p = crossprod(D), q = p * 2), b = a$q + 1)
expect_equal(v$b, 2 * alone$xtx + 1)
## The first failure interrupts evaluation unless the caller catches it.
bad <- with(D, y)
bad <- structure(c(list(), unclass(bad)), class = class(bad))
bad$sql <- "CAST(s.f AS DOUBLE)"
expect_error(sum(bad))
ran <- FALSE
expect_error(design_fuse(a = crossprod(D), b = sum(bad), c = { ran <- TRUE; sum(y) }), "onver")
expect_false(ran)
v <- design_fuse(a = crossprod(D), b = tryCatch(sum(bad), error = function(e) "caught"), c = sum(y))
expect_equal(v, list(a = alone$xtx, b = "caught", c = sum(y)))

## Nested calls, many arguments and two connections
v <- design_fuse(a = design_fuse(p = crossprod(D), q = sum(y)), b = crossprod(D, y))
expect_equal(v, list(a = list(p = alone$xtx, q = sum(y)), b = alone$xty))
expect_identical(length(queries(design_fuse(a = design_fuse(p = crossprod(D), q = sum(y)), b = crossprod(D, y)))), 3L)
many <- lapply(1:120, function(i) bquote(sum(y * .(i))))
names(many) <- paste0("v", 1:120)
expect_equal(unlist(do.call(design_fuse, many), use.names = FALSE), sum(y) * 1:120)
con2 <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con2, "d", d[1:50, ])
D2 <- design_matrix(~ x + factor(yr) + f, con2, table = "d", na.action = na.omit)
expect_equal(design_fuse(a = crossprod(D), b = crossprod(D2)), list(a = alone$xtx, b = crossprod(D2)))

options(op)
DBI::dbDisconnect(con2, shutdown = TRUE)

## Two column summaries over a pending factor do not need its levels.
local({
    con <- test_con()
    on.exit(test_con_done(con))
    DBI::dbExecute(con, "CREATE TABLE empty AS SELECT NULL::VARCHAR AS k, 1 AS x")
    E <- design_matrix(~ k, con, table = "empty", na.action = na.omit)
    x <- design_column(E, "x")
    expect_equal(design_fuse(a = sum(x), b = sum(x * x)), list(a = 0, b = 0))
    result <- design_fuse({
        out <- list(sum(x), sum(x * x))
        list(plan = design_explain(out, details = TRUE), sums = out)
    })
    expect_equal(result$sums, list(0, 0))
    expect_true(!is.null(result$plan))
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
        expect_error(design_fuse(a = crossprod(D, y), b = crossprod(D, f)), "Could not convert string 'NA'")
        if (begin) DBI::dbExecute(con, "ROLLBACK")
    }
})

## Independent layouts, block recording, condition handlers and contrasts.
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
    expect_equal(design_fuse(a = crossprod(p), b = colSums(p)), list(a = crossprod(P), b = colSums(P)))
    p <- new()
    expect_equal(design_fuse({ list(crossprod(p), colSums(p)) }), list(crossprod(P), colSums(P)))
    p <- new()
    q <- new()
    expect_equal(
        design_fuse(a = crossprod(p), b = crossprod(q), c = colSums(p)),
        list(a = crossprod(P), b = crossprod(P), c = colSums(P))
    )
    positive <- DBI::SQL("x > 0")
    some <- quote(design_fuse({
        S <- D[positive, ]
        crossprod(S)
    }))
    want <- list(a = crossprod(X[d$x > 0, ]), b = crossprod(X))
    expect_equal(eval(bquote(design_fuse(a = .(some), b = crossprod(D)))), want)
    expect_equal(eval(bquote(design_fuse(a = .(some), b = design_fuse({ crossprod(D) })))), want)
    seen <- NULL
    z <- withCallingHandlers(
        design_fuse(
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
    z <- design_fuse(a = sums(y), b = colnames(make(~ x + f)))
    expect_equal(z, list(a = sum(d$y), b = colnames(X)))
})

## Never retry a failed statement, including a cancellation.
local({
    con <- test_con()
    on.exit(test_con_done(con))
    DBI::dbExecute(con, "CREATE TABLE nine AS SELECT i AS x, i % 3 AS g, 'cancelled' AS timeout FROM range(9) AS r(i)")
    D <- design_matrix(~x, con, table = "nine")
    y <- design_column(D, "g")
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
        expect_error(design_fuse(a = crossprod(D), b = crossprod(D, y), c = sum(y)), say)
        expect_identical(sent, 1L)
        sent <- 0L
        expect_error(design_fuse({ list(crossprod(D), crossprod(D, y), sum(y)) }), say)
        expect_identical(sent, 1L)
    }
})
