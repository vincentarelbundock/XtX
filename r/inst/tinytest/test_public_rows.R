if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    objective <- function(X, b, y, w) {
        e <- as.vector(X %*% b) - y
        list(loss = sum(w * e * e / 2), score = crossprod(X, w * e), gram = crossprod(X, X * w))
    }
    finish <- function(score) list(meat = crossprod(score))
    M <- cbind(1, c(-1, 0, 1, 2))
    y <- c(2, 4, 3, 1)
    w <- c(1, 2, 3, 4)
    b <- c(1, -0.5)
    group <- c(2L, 1L, 2L, 1L)
    ref <- objective(M, b, y, w)
    ref$score <- as.vector(ref$score)
    bind <- design_compile(objective, fixed = "y", rows = "w")
    step <- design_prepare(objective, M, fixed = list(y = y), rows = "w")
    expect_equal(step(b = b, w = w), ref)
    expect_error(step(b = b, outputs = "loss"), "dynamic input")
    expect_error(design_compile("objective"), "ordinary R function")
    masked <- local({
        sum <- function(...) stop("must not run")
        function(X, b) list(loss = sum(drop(X %*% b)))
    })
    expect_error(design_compile(masked), "Masked")

    check <- function(X, response, weight, key) {
        fixed <- list(y = response)
        evaluate <- bind(X, fixed)
        expect_equal(evaluate(w = weight, b = b, outputs = c("gram", "score")), ref[c("gram", "score")])
        grouped <- bind(X, fixed, by = key)
        scores <- grouped(b = b, w = weight, outputs = "score")
        want <- unname(rowsum(M * (w * (drop(M %*% b) - y)), group))
        expect_equal(as.numeric(scores$keys), c(1, 2))
        expect_equal(scores$score, want)
        clustered <- bind(X, fixed, by = key, then = finish)
        expect_equal(clustered(b = b, w = weight), finish(want))
    }
    d <- data.frame(x = M[, 2], y = y, w = w, id = group)
    check(design_matrix(~ x, d), y, w, group)
    if (requireNamespace("duckdb", quietly = TRUE)) {
        con <- DBI::dbConnect(duckdb::duckdb())
        on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
        DBI::dbExecute(con, "SET threads = 1")
        DBI::dbWriteTable(con, "observations", d)
        check(design_matrix(~ x, con, table = "observations"), "y", "w", "id")
    }
    M[] <- y[] <- 0
    expect_equal(step(b = b, w = w), ref)
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    duplicate <- function(X, u) list(a = crossprod(X, u), b = crossprod(X, u), total = sum(u))
    finish <- function(a, b) list(left = crossprod(a, b), right = crossprod(a, b))
    bind <- design_compile(duplicate, rows = "u", coefficients = NULL)
    X <- matrix(1, 4L, 1L)
    u <- c(1, 2, 3, 4)
    step <- bind(X)
    expect_identical(step(u = u, outputs = c("b", "total", "a")), list(b = 10, total = 10, a = 10))
    group <- c(1, 1, 2, 2)
    both <- bind(X, by = group)(u = u)
    expect_identical(both$a, matrix(c(3, 7)))
    expect_identical(both$a, both$b)
    expect_identical(as.numeric(both$keys), c(1, 2))
    want <- matrix(58)
    expect_identical(bind(X, by = group, then = finish)(u = u), list(left = want, right = want))
})
