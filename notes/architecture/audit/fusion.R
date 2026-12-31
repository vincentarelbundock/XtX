# Structural probes, no timings. Run from the worktree root.
options(xtx.threads = 1L, xtx.sql_rows = FALSE)
library(XtX)
source("r/inst/tinytest/helpers.R")

products <- function(X, u, w) {
    list(score = crossprod(X, u), gram = crossprod(X, X * w))
}
duplicate <- function(X, u) list(a = crossprod(X, u), b = crossprod(X, u))
finish <- function(score) list(meat = crossprod(score))
i <- 1:1200
d <- data.frame(x = as.double(i %% 13 - 6), u = as.double(i %% 11 - 5),
                w = (i %% 7) / 8, g = i %% 50)
u <- d$u
w <- d$w
X <- design_matrix(~ x, d)
b <- c(0.2, 0.1)
# Count live row programs, reduction records and instruction slots.
observe <- function() {
    counts <- list()
    log <- function(code) {
        counts[[length(counts) + 1L]] <<- c(ncol(code$results), length(code$ops) / 3)
    }
    ns <- asNamespace("XtX")
    suppressMessages(trace("xtx_run_rows", tracer = as.call(list(log, quote(code))),
                           print = FALSE, where = ns))
    on.exit(suppressMessages(untrace("xtx_run_rows", where = ns)))
    inspect <- function(label, expr) {
        counts <<- list()
        force(expr)
        z <- do.call(rbind, counts)
        cat(label, length(counts), if (length(counts)) colSums(z) else c(0, 0), "\n")
        invisible(z)
    }
    cat("case programs reductions instructions\n")
    inspect("repeat", design_fuse({list(a = crossprod(X, u), b = crossprod(X, u))}))
    inspect("reuse", design_fuse({a <- crossprod(X, u); list(a = a, b = a)}))
    a <- design_prepare(duplicate, X, coefficients = NULL, fixed = list(u = u))
    z <- inspect("repeat_prepared", a())
    stopifnot(z[1, 1] == 1L, identical(a()$a, a()$b))
    inspect("distinct", design_fuse({list(score = crossprod(X, u), gram = crossprod(X, X * w))}))
    eval <- design_prepare(products, X, coefficients = NULL, fixed = list(u = u, w = w))
    stopifnot(identical(as.numeric(eval()$score), as.numeric(crossprod(as.matrix(X), u))))
    inspect("distinct_prepared", eval())
    p <- design_fuse({
        v <- X %*% b
        design_explain(list(exp(v) + 1, exp(v) + 1))
    })
    cat("Repeated exp(v) + 1 recorded as", as.character(p$operation), "\n")
}
observe()

sql <- function() {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbWriteTable(con, "observations", d)
    D <- design_matrix(~ x, con, table = "observations")
    u <- with(D, u)
    w <- with(D, w)
    invisible(crossprod(D))
    step <- design_prepare(products, D, fixed = list(u = "u", w = "w"), coefficients = NULL)
    cluster <- design_prepare(products, D, fixed = list(u = "u", w = "w"),
                              coefficients = NULL, by = "g", then = finish)
    run <- function(name, expr) {
        probe <- record_queries(expr)
        statements <- probe$log$sql
        scans <- vapply(statements, function(q) {
            plan <- DBI::dbGetQuery(con, paste("EXPLAIN", q))$explain_value
            sum(lengths(regmatches(plan, gregexpr("SEQ_SCAN|TABLE_SCAN|Seq Scan", plan))))
        }, integer(1))
        stopifnot(sum(scans) == if (name %in% c("direct", "named", "block")) 2L else 1L)
        cat(name, length(statements), sum(scans), sum(probe$log$rows), "\n")
        probe$value
    }
    cat("case statements scans returned_rows\n")
    ref <- run("direct", products(D, u, w))
    named <- run("named", design_fuse(score = crossprod(D, u), gram = crossprod(D, D * w)))
    block <- function() design_fuse({ list(score = crossprod(D, u), gram = crossprod(D, D * w)) })
    base <- run("block", block())
    opt <- options(xtx.sql_rows = TRUE)
    on.exit(options(opt), add = TRUE)
    optin <- run("opt_in", block())
    closed <- run("prepared", step())
    meat <- run("cluster", cluster())
    for (v in list(named, base, optin, closed)) for (k in names(ref))
        stopifnot(isTRUE(all.equal(as.numeric(ref[[k]]), as.numeric(v[[k]]), tolerance = 1e-12)))
    want <- crossprod(rowsum(as.matrix(X) * d$u, d$g))
    stopifnot(isTRUE(all.equal(unname(want), unname(meat$meat))))
}
sql()
