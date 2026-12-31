## Random blocks of design_fuse() against the same code outside of a block:
## products of two designs (one of them a changed copy of the other) with
## integer, logical and double vectors, which share their weights and
## operands so that the planner of the core has passes to choose. A block
## that does not end is a failure (time limit). XTX_TESTS=full runs more
## seeds, XTX_SEEDS=1000:3000 those that you choose.
if (!at_home()) exit_file("at home only: not run on CRAN")
source("helpers.R")
library(XtX)

random_block <- function(seed) {
    set.seed(seed)
    n <- 60L
    integers <- runif(1) < 0.6 # (their products overflow: NA)
    vec <- function() {
        switch(sample(if (integers) 2L else 6L, 1L), sample(100L, n, TRUE), rep(2000000000L, n), rnorm(n) > 0, rnorm(n),
               matrix(sample(9L, n, TRUE), n), matrix(rnorm(n), n))
    }
    d <- data.frame(x = rnorm(n), f = factor(sample(3L, n, TRUE)))
    X <- design_matrix(~ x + f, d)
    if (runif(1) < 0.3) X <- design_matrix(as.matrix(X))
    X2 <- X
    if (is.null(X$vars$x)) X2 <- design_matrix(2 * as.matrix(X)) else X2$vars$x <- 2 * X$vars$x
    env <- list2env(list(X = X, X2 = X2, b = rnorm(4L) / 5, v1 = vec(), v2 = vec(), v3 = vec()), parent = globalenv())
    lines <- out <- character()
    result <- function(...) {
        name <- paste0("r", length(out) + 1L)
        out <<- c(out, name)
        lines <<- c(lines, paste(name, "<-", sprintf(...)))
    }
    ## vectors of the block, not of the caller
    for (i in 1:3) if (runif(1) < 0.7) lines <- c(lines, sprintf("v%d <- v%d + (X %%*%% b > 1e9)", i, i))
    k <- 3L
    w <- paste0("v", sample(3L, 1L)) # (the weights of most products)
    for (s in seq_len(sample(3:8, 1L))) {
        D <- if (runif(1) < 0.1) "X2" else "X"
        a <- paste0("v", sample(k, 1L))
        z <- paste0("v", sample(k, 1L))
        last <- if (runif(1) < 0.6) paste0("v", k) else a
        new <- NULL
        switch(sample(13L, 1L, prob = c(2, 1, 1, 1, 4, 3, 1, 1, 1, 1, 1, .3, 4)),
            new <- paste(if (runif(1) < 0.7) w else a, "*", z),
            new <- paste(a, "+", z),
            new <- "X %*% b",
            new <- paste(a, "*", sample(c("2L", ".5", "TRUE"), 1L)),
            result("crossprod(%s, weights = %s)", D, w),
            result("crossprod(%s, %s)", D, last),
            result(sample(c("crossprod(%1$s, %2$s * %1$s)", "crossprod(%s * %s, v1)"), 1L), D, if (runif(1) < 0.5) w else a),
            result("crossprod(%s, %s)", a, z),
            result("sum(%s)", a),
            {
                result("gram_diagonal(%s, weights = %s)", D, a)
                result("crossprod(%s)", D)
            },
            for (stat in c("1", "2")) result("design_sweep(X %%*%% b, %s)", stat),
            {
                result("crossprod(X, X * 2)")
                result("crossprod(X, weights = 2)") # (an error)
            },
            { # a product and one of its factors
                result("crossprod(%s, %s * %s)", D, z, w)
                result("crossprod(%s, %s)", D, z)
            }
        )
        if (!is.null(new)) {
            k <- k + 1L
            lines <- c(lines, sprintf("v%d <- %s", k, new))
        }
    }
    ## What nothing reads does not run in a block, where its error is not one: every vector is read.
    for (v in paste0("v", seq_len(k))) {
        made <- max(grep(paste0("^", v, " <- "), lines), 0L)
        if (made && !any(grepl(paste0("<- .*\\b", v, "\\b"), lines[-seq_len(made)]))) result(v)
    }
    ## Also vary output requirements independently of the row expressions.
    env$M <- matrix(rnorm(n * 4L), n)
    env$V <- matrix(rnorm(16L), 4L)
    env$idx <- sample.int(4L, 3L, replace = TRUE)
    result("%s", sample(c("diag(X %*% V %*% t(X))", "diag(M %*% t(X))",
                    "crossprod(X)[idx, idx]", "diag(crossprod(M))", "colSums(X)",
                    "solve(crossprod(M), b)"), 1L))
    code <- c(lines, sprintf("list(%s)", paste(out, collapse = ", ")))
    list(code = code, f = eval(parse(text = c("function() {", code, "}")), env))
}

## The value or the message of an error, within `limit` seconds.
within_time <- function(expr, limit = 20) {
    on.exit(setTimeLimit())
    setTimeLimit(elapsed = limit, transient = TRUE)
    tryCatch(suppressWarnings(expr), error = conditionMessage)
}

seeds <- Sys.getenv("XTX_SEEDS")
seeds <- if (nzchar(seeds)) do.call(seq, as.list(as.integer(strsplit(seeds, ":")[[1L]]))) else seq_len(if (full_tests) 4000L else 300L)
bad <- errors <- 0L
for (seed in seeds) {
    block <- random_block(seed)
    want <- within_time(block$f())
    errors <- errors + is.character(want)
    f <- block$f
    got <- within_time(design_fuse({ f() }))
    ## (an error outside is one in a block, perhaps that of another operation)
    same <- if (is.character(want)) is.character(got) else all.equal(got, want, tolerance = 1e-8)
    if (isTRUE(same)) next
    expect_true(FALSE, info = paste(c(sprintf("random_block(%d):", seed), block$code, if (is.character(got)) got else same), collapse = "\n"))
    bad <- bad + 1L
    if (bad == 3L) break
}
expect_equal(bad, 0L)
expect_true(errors < length(seeds) / 2, info = "enough blocks have a value")
