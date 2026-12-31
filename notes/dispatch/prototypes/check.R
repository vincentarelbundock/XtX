## From dispatch root, ulimit -c 0, OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1.
options(xtx.threads = 1L)
library(XtX)
source("notes/dispatch/prototypes/pending.R")
cat(find.package("XtX"), getRversion() |> as.character(), "\n")
open <- function() {
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE), config = list(threads = "1"))
    DBI::dbWriteTable(con, "observations", d)
    con
}
set.seed(11)
d <- data.frame(x = rnorm(57), z = rnorm(57), y = rnorm(57),
                w = rep(c(-1, 0, 1), 19), f = rep(letters[1:3], 19))
X <- model.matrix(~ x + z, d)
con <- open()
D <- design_matrix(~ x + z, con, table = "observations")
y <- with(D, y)
w <- with(D, w)
log <- new.env()
options(xtx.sql_log = log)
reset <- function() {
    log$sql <- NULL
    pending_queue$trace <- character()
    pending_queue$batches <- integer()
}
count <- function() length(log$sql)
err <- function(x) tryCatch({force(x); NA_character_}, error = conditionMessage)
check <- function(a, b) stopifnot(isTRUE(all.equal(a, b, tolerance = 1e-11, check.attributes = FALSE)))
ptr <- function(x) .Call("pending_pointer", x)

rules <- function() {
    reset()
    G <- pending_gram(D)
    r <- pending_rhs(D, y)
    stopifnot(typeof(G) == "double", is.numeric(G), length(G) == 9L, identical(dim(G), c(3L, 3L)),
              identical(dimnames(G), dimnames(crossprod(X))), is.null(names(G)), !is.null(G),
              object.size(G) > 0L, !.Call("pending_loaded", G), count() == 0L)
    check(solve(G, r), solve(crossprod(X), crossprod(X, d$y)))
    stopifnot(count() == 1L, identical(pending_queue$batches, 2L))
    cat("joint solve", count(), "statement via", pending_queue$trace, "\n")
    reset()
    check(solve(pending_gram(D)), solve(crossprod(X)))
    check(sum(pending_rhs(D, y)), sum(crossprod(X, d$y)))
    stopifnot(count() == 2L)

    reset()
    g <- pending_gram(D, w)
    r <- pending_rhs(D, y)
    check(g[1, 1], crossprod(X, X * d$w)[1, 1])
    check(r + 0, crossprod(X, d$y))
    cat("weighted Gram and score", count(), "statement(s)\n")
    stopifnot(count() == 1L)
    ref <- crossprod(X)
    reads <- list(elt = function(z) z[1], subset = function(z) z[c(1, 3, 7)],
                  arithmetic = function(z) z + 1, blas = function(z) z %*% rep(1, 3),
                  print = function(z) capture.output(print(z)), identical = function(z) identical(z, ref),
                  serialized = function(z) unserialize(serialize(z, NULL)), sum = sum,
                  modify = function(z) { z[1] <- 0; z })
    for (k in names(reads)) {
        reset()
        g <- pending_gram(D)
        got <- reads[[k]](g)
        cat(k, count(), "query via", pending_queue$trace, "\n")
        stopifnot(count() == 1L)
        if (k == "serialized") stopifnot(.Call("pending_loaded", got))
        if (!k %in% c("identical", "print")) check(got, reads[[k]](ref))
    }
    reset()
    ## Never submit unreachable requests.
    dead <- pending(D, function() stop("collected request must not execute"))
    rm(dead)
    invisible(gc())
    check(sum(pending_gram(D)), sum(ref))
    stopifnot(identical(pending_queue$batches, 1L))

    other <- open()
    E <- design_matrix(~ x + z, other, table = "observations")
    reset()
    a <- pending_gram(D)
    b <- pending_gram(E)
    check(sum(a), sum(ref))
    stopifnot(count() == 1L, identical(pending_queue$batches, 1L))
    b2 <- pending_rhs(E, with(E, y))
    DBI::dbDisconnect(other, shutdown = TRUE)
    for (z in list(b, b2)) {
        msg <- err(z[1])
        stopifnot(grepl("connection closed", msg), identical(err(z[1]), msg))
    }
    stopifnot(count() == 1L)

    ## Deliberately invalid numeric cast in a real merged statement.
    bad <- with(D, y)
    bad <- structure(c(list(), unclass(bad)), class = class(bad))
    bad$sql <- "CAST(s.f AS DOUBLE)"
    reset()
    good <- pending_gram(D)
    broken <- pending(D, function() sum(bad), label = "sum(bad)")
    check(sum(good), sum(ref))
    msg <- err(broken[1])
    cat("failed merged query", count(), "attempts:", substr(msg, 1L, 80L), "\n")
    stopifnot(grepl("sum(bad)", msg, fixed = TRUE), grepl("onver", msg),
              identical(err(broken[1]), msg), count() == 3L)
    reset()
    first <- TRUE
    interrupted <- pending(D, function() {
        if (first) {
            first <<- FALSE
            stop(structure(list(message = "interrupted", call = NULL), class = c("interrupt", "condition")))
        }
        sum(y)
    }, label = "sum(y)")
    neighbor <- pending_gram(D)
    stopifnot(tryCatch({interrupted[1]; FALSE}, interrupt = function(e) TRUE))
    check(interrupted[1], sum(d$y))
    check(sum(neighbor), sum(ref))
    stopifnot(identical(pending_queue$batches, c(2L, 2L)))
    reset()
    nested <- pending(D, function() second[1], label = "nested")
    second <- pending_gram(D)
    stopifnot(grepl("during a fetch", err(nested[1])))
    check(sum(second), sum(ref))
    warned <- pending(D, function() {warning("test warning"); sum(y)})
    seen <- FALSE
    withCallingHandlers(check(warned[1], sum(d$y)), warning = function(e) {
        seen <<- TRUE
        invokeRestart("muffleWarning")
    })
    stopifnot(seen, !pending_queue$active)
    if (.Platform$OS.type == "unix") {
        z <- pending_gram(D)
        child <- parallel::mcparallel(err(z[1]), silent = TRUE)
        stopifnot(grepl("fork", parallel::mccollect(child)[[1L]]))
        check(sum(z), sum(ref))
    }
    cat("queue rules passed\n")
}

## A weak key detects collection without relying on process RSS. Repeated
## gc() calls bound peak live data if collection is allowed at this entry.
probe_gc <- function() {
    key <- new.env()
    weak <- .Call("pending_weak", key)
    rm(key)
    for (i in 1:12) {
        z <- numeric(2^18)
        z[] <- 1
        rm(z)
        invisible(gc())
    }
    is.null(.Call("pending_key", weak))
}
probe <- function() {
    for (read in list(function(z) z[1], sum, ptr, function(z) z %*% rep(1, 3),
                      function(z) solve(z), function(z) z + 1)) {
        reset()
        gc(reset = TRUE)
        cleared <- NA
        g <- pending(D, function() {
            cleared <<- probe_gc()
            crossprod(D)
        }, c(3L, 3L))
        invisible(read(g))
        usage <- gc()
        cat(pending_queue$trace, "weak key cleared inside", cleared,
            "peak vector MB above live", usage[2,6] - usage[2,2],
            "after", probe_gc(), "\n")
    }
}
error_probe <- function() {
    reset()
    g <- pending(D, function() stop("fetch error"), label = "crossprod(D)")
    cat("Dataptr error", err(ptr(g)), "GC after error", probe_gc(), "\n")
    check(ptr(pending_gram(D)), nrow(d))
}
mode <- commandArgs(TRUE)[1L]
switch(mode, rules = rules(), gc = probe(), error = error_probe(), stop("Choose rules, gc or error"))
DBI::dbDisconnect(con, shutdown = TRUE)
