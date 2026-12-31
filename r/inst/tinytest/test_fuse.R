## design_fuse() (R/fuse.R, core/fuse.c): the results of the operations called
## one by one, with fewer queries.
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
expect_null(XtX:::xtx_fusing$todo)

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
expect_null(XtX:::xtx_fusing$todo)

## One statement per grouping on the same rows, and each sum once per statement.
statements <- function(names, n) {
    q <- queries(fuse(names))
    expect_identical(length(q), n, info = paste(names, collapse = " "))
    q
}
sql <- statements(c("xtx", "xty", "ss", "cs", "xtwx", "xtwy", "m"), 2L)
expect_identical(sum(grepl("GROUP BY", sql, fixed = TRUE)), 1L)
for (q in sql) {
    sums <- strsplit(sub(" FROM b.*", "", sub(".*\\) SELECT ((cast\\()?__xtx_r[0-9]+( AS VARCHAR\\))?, )*", "", q)), " AS __xtx_a[0-9]+(, )?")[[1L]]
    expect_identical(anyDuplicated(sums), 0L)
    expect_identical(sum(sums == "count(*)"), 1L)
}
statements(c("r", "m", "ss", "zz", "nas"), 1L)
statements(c("xtx", "ss", "xtwy", "ytwy"), 2L)
statements(c("ytwy", "xtx", "xty"), 2L)
## the same variables in another order: the same rows
same <- lapply(list(~ x + z, ~ z + x), design_matrix, data = con, table = "d", na.action = na.omit)
q <- queries(res <- design_fuse(a = crossprod(same[[1L]]), b = crossprod(same[[2L]])))
expect_identical(length(q), 1L)
expect_equal(res$a, res$b[c(1L, 3L, 2L), c(1L, 3L, 2L)])
expect_equal(res$a, crossprod(same[[1L]]))
## Each regression round has a scalar query and a query grouped by the design factors.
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
expect_identical(length(queries(z <- fit())), 4L)
k <- d[complete.cases(d[c("x", "yr", "f")]), ]
ols <- lm(y ~ x + factor(yr) + f, k)
X <- model.matrix(ols)
expect_equal(c(z$b), unname(coef(ols)))
expect_equal(z$r2, summary(ols)$r.squared)
expect_equal(unname(z$meat), unname(crossprod(X * resid(ols))))
expect_equal(z$first, sum(k$y) + 1)
expect_error(design_fuse(a = crossprod(D), b = solve(a, "text"), c = sum(y)))
expect_null(XtX:::xtx_fusing$todo)
expect_identical(length(XtX:::xtx_fusing$waiting), 0L)
v <- design_fuse(a = design_fuse(p = crossprod(D), q = p * 2), b = a$q + 1)
expect_equal(v$b, 2 * alone$xtx + 1)
## other rows, other groups: other statements
expect_identical(length(queries(fuse(c("xtx", "small")))), 2L)
expect_identical(length(queries(fuse(c("xtx", "xty", "small", "small2")))), 2L)
expect_identical(length(queries(fuse(c("s4", "xtx", "xty")))), 2L)

## a query that fails: the error of the first expression, and nothing stays pending
bad <- with(D, y)
bad <- structure(c(list(), unclass(bad)), class = class(bad))
bad$sql <- "CAST(s.f AS DOUBLE)"
expect_error(sum(bad))
expect_error(design_fuse(a = crossprod(D), b = sum(bad), c = sum(y)), "onver")
expect_null(XtX:::xtx_fusing$todo)
expect_equal(length(XtX:::xtx_fusing$pending), 0L)
v <- design_fuse(a = crossprod(D), b = tryCatch(sum(bad), error = function(e) "caught"), c = sum(y))
expect_equal(v, list(a = alone$xtx, b = "caught", c = sum(y)))

## one inside of another, more than the depth, two connections
v <- design_fuse(a = design_fuse(p = crossprod(D), q = sum(y)), b = crossprod(D, y))
expect_equal(v, list(a = list(p = alone$xtx, q = sum(y)), b = alone$xty))
expect_identical(length(queries(design_fuse(a = design_fuse(p = crossprod(D), q = sum(y)), b = crossprod(D, y)))), 2L)
many <- lapply(1:120, function(i) bquote(sum(y * .(i))))
names(many) <- paste0("v", 1:120)
expect_equal(unlist(do.call(design_fuse, many), use.names = FALSE), sum(y) * 1:120)
con2 <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con2, "d", d[1:50, ])
D2 <- design_matrix(~ x + factor(yr) + f, con2, table = "d", na.action = na.omit)
expect_equal(design_fuse(a = crossprod(D), b = crossprod(D2)), list(a = alone$xtx, b = crossprod(D2)))

## the plan (C): what is not one of the two forms is left alone
fusible <- function(q, base = FALSE) .Call(XtX:::C_xtx_c_sql_fusible, q, base)
expect_true(fusible("SELECT s.x AS x FROM (SELECT * FROM d) AS s WHERE TRUE", TRUE))
expect_false(fusible("SELECT random() AS x FROM (SELECT * FROM d) AS s WHERE TRUE", TRUE))
from <- "FROM (SELECT * FROM d) AS s WHERE TRUE"
expect_true(fusible(paste("SELECT SUM(s.x) AS a", from)))
expect_true(fusible(paste("SELECT s.f AS g, COUNT(*) - COUNT(s.x) AS a", from, "GROUP BY ALL")))
for (q in c(
    "SELECT 1 AS a",
    "",
    "SELECT SUM(x) AS a FROM d",
    "SELECT (SUM(s.x AS a",
    paste("SELECT s.x AS a", from),
    paste("SELECT SUM(s.x)", from),
    paste("SELECT SUM(DISTINCT s.x) AS a", from),
    paste("SELECT SUM(s.x) / 2 AS a", from),
    paste("SELECT SUM(SUM(s.x)) OVER () AS a", from),
    paste("SELECT SUM(random()) AS a", from),
    paste("SELECT SUM(s.x) AS a", from, "LIMIT 1"),
    paste("SELECT SUM(s.x) AS a", from, "GROUP BY s.f HAVING SUM(s.x) > 1"),
    paste("SELECT SUM(s.x) AS a /* note */", from),
    paste("SELECT APPROX_COUNT_DISTINCT(s.x) AS a", from),
    paste("SELECT DISTINCT s.f AS a", from),
    paste("SELECT s.f AS g, SUM(s.x) AS a", from)
)) {
    expect_false(fusible(q), info = q)
}
plan <- function(...) .Call(XtX:::C_xtx_c_sql_fuse, c(...), rep(list(integer()), ...length()), NULL)
## A numeric minimum can fold over grouped numeric maxima. A text
## minimum cannot, since the database and host may use different orders.
q <- c(paste("SELECT MIN(s.f) AS a", from),
       paste("SELECT s.yr AS __xtx_c1, MAX(CAST(s.x AS DOUBLE)) AS a", from, "GROUP BY ALL"))
merged <- function(q) .Call(XtX:::C_xtx_c_sql_fuse, q, rep(list(5L), 2), NULL)[[1L]]
expect_true(all(is.na(merged(q))))
q[1L] <- paste("SELECT MIN(CAST(s.x AS DOUBLE)) AS a", from)
expect_identical(sum(!is.na(merged(q))), 1L)
## A sum must keep its own keys, whichever way the requests arrive.
q[2L] <- paste("SELECT s.yr AS __xtx_c1, SUM(s.x) AS a", from, "GROUP BY ALL")
expect_true(all(is.na(merged(q))))
expect_true(all(is.na(merged(rev(q)))))
## a lookup table is joined only where it is used
join <- "FROM (SELECT s.*, l.v AS __xtx_lk FROM (SELECT * FROM d) AS s LEFT JOIN t AS l ON (s.id) = l.k) AS s"
join <- paste(join, "WHERE TRUE")
q <- plan(
    paste("SELECT s.id AS g, SUM(s.x) AS a", join, "GROUP BY ALL"),
    paste("SELECT s.id AS g, SUM(s.y) AS a", from, "GROUP BY ALL"),
    paste("SELECT SUM(s.__xtx_lk) AS a", join),
    paste("SELECT SUM(s.y) AS a", from)
)[[1L]]
expect_identical(grepl("LEFT JOIN", q), c(FALSE, TRUE))
## the lookups of another author may have several rows per key: their query is one table, not a step of ours
other <- sub("__xtx_lk", "v2", join)
q <- plan(
    paste("SELECT SUM(s.y) AS a", other),
    paste("SELECT SUM(s.x) AS a", other),
    paste("SELECT SUM(s.x) AS b", from)
)
expect_identical(grepl("LEFT JOIN", q[[1L]][1L]), TRUE)
expect_null(q[[2L]][[3L]])
## the same step under two names is one
again <- gsub("__xtx_lk", "__xtx_lk2", join)
q <- plan(paste("SELECT SUM(s.__xtx_lk * s.x) AS a", join), paste("SELECT SUM(s.__xtx_lk2 * s.y) AS a", again))[[1L]]
expect_identical(length(gregexpr("LEFT JOIN", q)[[1L]]), 1L)
## a source that has a column twice is left alone
twice <- "(SELECT s.*, 1 AS __xtx_a FROM (SELECT s.*, 2 AS __xtx_a FROM (SELECT * FROM d) AS s) AS s)"
twice <- paste("FROM", twice, "AS s WHERE TRUE")
expect_true(all(is.na(plan(paste("SELECT SUM(s.__xtx_a) AS a", twice), paste("SELECT SUM(s.x) AS a", from))[[1L]])))
## x * y and y * x, another filter
q <- plan(paste("SELECT SUM(s.x * s.y) AS a", from), paste("SELECT SUM(s.y * s.x) AS b", from))[[1L]]
expect_identical(length(gregexpr("sum", q)[[1L]]), 1L)
q <- plan(paste("SELECT SUM(s.x) AS a", from), paste("SELECT SUM(s.x) AS a", from, "AND s.y > 0"))[[1L]]
expect_true(all(is.na(q)))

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

    ## A failure in the planner after removal from the queue reaches both callers.
    failed <- list(src = E$src, vars = list(1L))
    f <- function() tryCatch({
        XtX:::xtx_queries(failed, "SELECT SUM(s.x) AS a FROM (SELECT * FROM empty) AS s WHERE TRUE")
        FALSE
    }, error = function(e) TRUE)
    expect_identical(XtX:::xtx_fuse(list(f, f)), list(TRUE, TRUE))
    expect_equal(design_fuse(a = sum(x), b = sum(x * x)), list(a = 0, b = 0))
})

## An error ends a transaction, and those after it only say so: the error of the
## shared statement is reported.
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

## An expression runs inside of the call of the one before it, which waits for
## its query, but does not depend on it: a layout that both need, a block that
## records, a handler of conditions, the contrasts.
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
    some <- quote(design_fuse({
        S <- D[DBI::SQL("x > 0"), ]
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
    expect_false(XtX:::xtx_fusing$running)
})

## A query that was stopped, or that lost its connection, is not sent again.
local({
    con <- test_con()
    on.exit(test_con_done(con))
    DBI::dbExecute(con, "CREATE TABLE nine AS SELECT i AS x, i % 3 AS g, 'cancelled' AS timeout FROM range(9) AS r(i)")
    D <- design_matrix(~x, con, table = "nine")
    y <- design_column(D, "g")
    stopped <- XtX:::xtx_fuse_stopped
    old <- XtX:::xtx_query_now
    on.exit(utils::assignInNamespace("xtx_query_now", old, "XtX"), add = TRUE, after = FALSE)
    sent <- 0L
    say <- NULL
    utils::assignInNamespace("xtx_query_now", function(D, sql) {
        sent <<- sent + 1L
        stop(say)
    }, "XtX")
    for (say in c("ERROR: canceling statement due to statement timeout", "Query execution was interrupted")) {
        sent <- 0L
        expect_error(design_fuse(a = crossprod(D), b = crossprod(D, y), c = sum(y)), say)
        expect_identical(sent, 1L)
        sent <- 0L
        expect_error(design_fuse({ list(crossprod(D), crossprod(D, y), sum(y)) }), say)
        expect_identical(sent, 1L)
    }
    ## Another error is that of each operation, sent alone
    say <- "division by zero"
    sent <- 0L
    expect_error(design_fuse(a = crossprod(D), b = crossprod(D, y), c = sum(y)), say)
    expect_identical(sent, 4L)
    ## The names and values in a message do not count
    failure <- function(sql) tryCatch(DBI::dbGetQuery(con, sql), error = identity)
    expect_false(stopped(failure("SELECT CAST(timeout AS DOUBLE) FROM nine")))
    expect_false(stopped(failure("SELECT timeout FROM range(3)")))
    expect_false(stopped(simpleError("no such column: timeout")))
    expect_false(stopped(simpleError("column \"timeout\" does not exist\nLINE 1: SELECT timeout FROM connection")))
    expect_true(stopped(simpleError("server closed the connection unexpectedly")))
    expect_true(stopped(simpleError("reached elapsed time limit")))
    expect_true(stopped(structure(class = c("duckdb_error", "error", "condition"), list(message = "Interrupted!", error_type = "INTERRUPT"))))
})

## Do not regroup a scalar sum by the keys of a different request.
local({
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE), config = list(threads = "1"))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbWriteTable(con, "cancellation", data.frame(f = c("a", "b", "a"), y = c(1e17, -1e17, 1)))
    X <- design_matrix(~f, con, table = "cancellation")
    y <- with(X, y)
    expect_equal(sum(y), 1)
    out <- design_fuse({list(sum(y), crossprod(X, y))})
    expect_equal(out[[1]], 1)
    expect_equal(out[[2]], crossprod(X, y))
})
