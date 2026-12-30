## Every operation gives the same answer by every route.
##
## An operation is a line of `ops`: an expression in the names of a scope (`D` the design, `x`, `y`, `z`, `w`, `k`
## columns, `g` a grouping by the key, `h` another one). Its oracle is the same expression evaluated in base R, where
## `D` is model.matrix() and `g` the matrix of indicators, or the expression after `~`. A route is a line of `scopes`
## (where the design comes from) and one of `routes` (another way to write the expression), and the test compares
## every operation with its oracle by every route: values, names, and the order of the groups. To add an operation, a
## route, a use of a result in a block, a key or a design, add a line to its table.
##
## `unsupported` lists the errors by design. `known` lists the wrong answers of today: each is a bug to fix, not a
## difference that we accept. The test fails when a line of either list is no longer true, so that the lists only get
## shorter.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)
con <- if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) test_con()
## Text is sorted in the C locale by some routes and in that of the session by others: the test needs one that is not
## the C locale
in_c_locale <- function() identical(sort(c("a", "b", "B")), c("B", "a", "b"))
collate <- Sys.getlocale("LC_COLLATE")
if (in_c_locale()) {
    suppressWarnings(Sys.setlocale("LC_COLLATE", "en_US.UTF-8"))
}

## ---------------------------------------------------------------------------
## The data: a level in one row, an unused level, a missing value, names and levels that need quotes
## ---------------------------------------------------------------------------

make_data <- function(n) {
    d <- data.frame(
        id = seq_len(n),
        y = round(rnorm(n), 2),
        x = round(rnorm(n), 2),
        z = round(rnorm(n), 2),
        w = round(runif(n, 0.5, 2), 3),
        k = sample(0:3, n, TRUE),
        `a b` = round(runif(n), 2),
        s = sample(c("b", "A", "a", "it's"), n, TRUE),
        f = factor(sample(c("lo", "mid", "hi"), n, TRUE), levels = c("lo", "none", "mid", "hi")),
        `is on` = runif(n) < 0.5,
        group = sample(c(10L, 2L, -1L), n, TRUE),
        day = as.Date("2020-01-30") + sample(0:3, n, TRUE),
        check.names = FALSE
    )
    d$z[c(3L, 40L)] <- NA
    d$s[7L] <- "\u00e9"
    d$moment <- d$day + sample(c(0, 0.25, 0.5), n, TRUE)
    d
}
set.seed(7)
small <- make_data(90L)
large <- make_data(2000L)

designs <- list(
    main = y ~ x + f + s + `is on` + group,
    interaction = y ~ 0 + x:f + `a b`,
    missing = y ~ z + f,
    numbers = y ~ x + `a b`,
    poly = y ~ poly(x, 2)
)
keys <- list("s", "f", "is on", "group", "day", "moment", c("s", "is on"), c("f", "group"))

## ---------------------------------------------------------------------------
## The operations: an expression, or `expression ~ oracle in base R`
## ---------------------------------------------------------------------------

ops <- alist(
    ## products
    crossprod(D),
    crossprod(D, D),
    crossprod(D, y),
    crossprod(D, cbind(x, y)),
    crossprod(D, weights = w) ~ crossprod(D, w * D),
    crossprod(D, D, weights = w) ~ crossprod(D, w * D),
    crossprod(D, w * D),
    crossprod(w * D),
    crossprod(w * D, y),
    crossprod(D / w),
    crossprod(-D, y),
    crossprod(D[, 1:2], D[, 3:1]),
    crossprod(D[, last], y),
    crossprod(D[, -1L], weights = w) ~ crossprod(D[, -1L], w * D[, -1L]),
    crossprod(D[, c(2L, 1L, 2L)]),
    crossprod(D[x > 0, ]),
    crossprod(D[x > 0, 2:1]),
    {
        E <- D[x > 0, ]
        crossprod(E, E %*% b)
    },
    crossprod(D, D %*% b),
    t(D) %*% y,
    t(D) %*% D,
    tcrossprod(t(D)),
    y %*% D,
    D %*% b,
    D %*% B,
    tcrossprod(D, t(B)),
    (w * D) %*% b,
    D[, 1:2] %*% b[1:2],
    crossprod(cbind(D, y)),
    crossprod(y),
    crossprod(x, y),
    crossprod(cbind(x, y)),
    crossprod(cbind(a = x, b = w * y), y),
    ## sums, diagonals and other reductions
    colSums(D),
    colMeans(D),
    colSums(w * D),
    colSums(D[, 2:1]),
    colSums(D[x > 0, ]),
    rowSums(D),
    rowMeans(D),
    gram_diagonal(D),
    gram_diagonal(D, weights = w),
    gram_diagonal(w * D),
    quadratic_diagonal(D, V),
    gram_operator(D, w)$mult(b) ~ drop(crossprod(D, w * D) %*% b),
    design_sweep(D, b, "*"),
    crossprod(design_sweep(D, colMeans(D))),
    design_finite(D),
    dim(D),
    colnames(D),
    D,
    D[, 2:1],
    cbind(D, y),
    sum(y),
    sum(w * y^2),
    sum((y - D %*% b)^2),
    mean(y),
    range(y),
    min(y),
    max(y, x),
    prod(w),
    any(y > 0),
    all(y > 0),
    sum(z),
    sum(with(D, ifelse(y > 0, y, 0))) ~ sum(y[y > 0]),
    design_reduce(D, function(X, y) list(a = crossprod(X), b = crossprod(X, y)), y = y) ~
        list(a = crossprod(D), b = crossprod(D, y)),
    design_reduce(D, function(X, y) range(y), y = y, merge = range) ~ range(y),
    ## statistics of all the rows
    design_statistic(D, "sum"),
    design_statistic(D, "mean"),
    design_statistic(D, "var"),
    design_statistic(D, "sd"),
    design_statistic(D, "min"),
    design_statistic(D, "max"),
    design_statistic(D, "nobs"),
    design_statistic(D, "varying"),
    design_statistic(D, "sum", weights = w),
    design_statistic(D, "mean", weights = w),
    design_statistic(D, "var", weights = k),
    design_statistic(D, "sd", weights = k),
    design_statistic(w * D, "mean"),
    design_statistic(D[, 2:1], "mean"),
    design_statistic(z, "mean"),
    design_statistic(z, "sd"),
    design_statistic(z, "nobs"),
    design_statistic(list(a = x, b = y, c = 1), "sum"),
    ## statistics by group
    design_statistic(D, "sum", by = g),
    design_statistic(D, "mean", by = g),
    design_statistic(D, "var", by = g),
    design_statistic(D, "sd", by = g),
    design_statistic(D, "min", by = g),
    design_statistic(D, "max", by = g),
    design_statistic(D, "nobs", by = g),
    design_statistic(D, "varying", by = g),
    design_statistic(D, "sum", by = g, weights = w),
    design_statistic(D, "mean", by = g, weights = w),
    design_statistic(D, "var", by = g, weights = k),
    design_statistic(D, "sd", by = g, weights = k),
    design_statistic(w * D, "mean", by = g),
    design_statistic(D[, 2:1], "sd", by = g),
    design_statistic(y, "sum", by = g),
    design_statistic(y, "mean", by = g, weights = w),
    design_statistic(z, "sum", by = g),
    design_statistic(z, "mean", by = g),
    design_statistic(z, "max", by = g),
    design_statistic(z, "nobs", by = g),
    design_statistic(z, "varying", by = g),
    design_statistic(1, "sum", by = g),
    design_statistic(cbind(x, y), "mean", by = g),
    design_statistic(list(a = x, b = y * w), "sd", by = g),
    {
        E <- D[x > 0, ]
        design_statistic(E, "sum", by = design_groups(E, name))
    },
    rowsum(D, g),
    rowsum(w * D, g),
    rowsum(D, w * g),
    rowsum(D, key, reorder = FALSE),
    ## products with a grouping
    crossprod(g, D),
    crossprod(g, y),
    crossprod(g, cbind(x, y)),
    crossprod(w * g, D),
    crossprod(g, w * D),
    crossprod(g, h) ~ unname(crossprod(g, h)),
    crossprod(g, w * h) ~ unname(crossprod(g, w * h)),
    crossprod(w * g, h) ~ unname(crossprod(w * g, h)),
    crossprod(D, by = g),
    crossprod(D, D[, 2:1], weights = w, by = g),
    g %*% u,
    g %*% design_statistic(cbind(x, y), "mean", by = g),
    y - g %*% design_statistic(y, "mean", by = g),
    D - g %*% design_statistic(D, "mean", by = g),
    crossprod(cbind(x, y) - g %*% design_statistic(cbind(x, y), "mean", by = g)),
    ## groupings
    g$levels ~ levels,
    g$G ~ nrow(levels),
    g$codes ~ codes,
    design_groups(D, keys, levels = g$levels)$codes ~ codes,
    design_groups(D, keys, levels = g$levels) %*% u ~ g %*% u,
    design_statistic(g, "counts"),
    design_statistic(g, "occupied"),
    design_statistic(g, "balanced"),
    design_statistic(g, "singletons"),
    design_statistic(g, "min_size"),
    design_statistic(g, "max_size"),
    design_statistic(g, "nested", by = h),
    design_statistic(g, "balanced", by = h),
    design_statistic(g, "occupied", by = h),
    design_statistic(g, "singletons", by = h),
    design_statistic(g, "min_size", by = h),
    design_statistic(g, "max_size", by = h),
    design_statistic(g, "components", by = h),
    design_statistic(w * g, "counts"),
    design_statistic(D, "sum", by = w * g, weights = k),
    ## least squares (`q` is qr(D))
    qr(D)$pivot,
    qr.coef(qr(D), y),
    qr.coef(qr(w * D), y),
    qr.fitted(qr(D[, 1:2]), y),
    solve(qr(D[, 1:2]), y),
    q$rank,
    qr.R(q) ~ R,
    qr.coef(q, y),
    qr.coef(q, cbind(x, y)),
    qr.fitted(q, y),
    qr.resid(q, y),
    qr.qty(q, y) ~ drop(crossprod(Q, y)),
    qr.qy(q, b[seq_len(q$rank)]) ~ Q %*% b[seq_len(ncol(Q))],
    qr.Q(q) ~ Q,
    base::qr.coef(q, y),
    ## several steps
    {
        M <- design_statistic(cbind(x, y), "mean", by = g)
        S <- design_statistic(cbind(x, y), "sd", by = g)
        design_statistic((cbind(x, y) - g %*% M) / (1 + g %*% ifelse(is.na(S), 0, S)), "var")
    },
    {
        A <- crossprod(D[, 1:2])
        beta <- solve(A, crossprod(D[, 1:2], y))
        sum((y - D[, 1:2] %*% beta)^2)
    },
    design_fuse({
        eta <- D %*% b
        mu <- plogis(eta)
        v <- mu * (1 - mu)
        list(A = crossprod(D, v * D), b = crossprod(D, v * eta + (y - mu)))
    }) ~ {
        eta <- drop(D %*% b)
        v <- dlogis(eta)
        list(A = crossprod(D, v * D), b = crossprod(D, v * eta + (y - plogis(eta))))
    },
    design_fuse({
        N <- crossprod(g, w * h)
        d <- crossprod(g, w)
        crossprod(N, N / d)
    }) ~ unname(crossprod(crossprod(g, w * h) / sqrt(as.vector(crossprod(g, w)))))
)

## ---------------------------------------------------------------------------
## The oracles: what the functions of the package mean, in base R on dense matrices
## ---------------------------------------------------------------------------

in_base <- new.env(parent = globalenv())
local(envir = in_base, {
    ## The matrix of indicators of the groups, sorted. Its columns have the names of the levels of a key of one
    ## variable. Its zeros are no rows: a missing value is in one group only.
    indicators <- function(key) {
        ranks <- lapply(key, function(v) match(xtfrm(v), sort(unique(xtfrm(v)))))
        rank <- Reduce(function(a, b) a * 100 + b, ranks)
        groups <- sort(unique(rank))
        g <- outer(rank, groups, "==") + 0
        colnames(g) <- if (length(key) == 1L) as.character(key[[1L]])[match(groups, rank)]
        attr(g, "groups") <- TRUE
        g
    }
    is_groups <- function(x) isTRUE(attr(x, "groups"))
    crossprod <- function(x, y = x, weights = 1, by = NULL) {
        if (!is.null(by)) {
            one <- lapply(seq_len(ncol(by)), function(l) {
                rows <- by[, l] != 0
                base::crossprod(x[rows, , drop = FALSE], (by[, l] * weights * y)[rows, , drop = FALSE])
            })
            return(array(unlist(one), c(ncol(x), ncol(y), ncol(by)), list(colnames(x), colnames(y), colnames(by))))
        }
        if (is_groups(x) && !is_groups(y)) {
            return(design_statistic(y, "sum", by = x))
        }
        base::crossprod(x, weights * y)
    }
    `%*%` <- function(x, y) if (is_groups(x)) as.matrix(y)[max.col(x), , drop = FALSE] else base::`%*%`(x, y)
    rowsum <- function(x, group, reorder = TRUE) {
        if (is_groups(group)) crossprod(group, x) else base::rowsum(x, group, reorder)
    }
    statistics <- list(
        sum = function(v, u) sum(u * v),
        mean = function(v, u) sum(u * v) / sum(u),
        var = function(v, u) if (sum(u) < 2 || !all(is.finite(v))) NA else var(rep(v, u)),
        sd = function(v, u) sqrt(statistics$var(v, u)),
        min = function(v, u) min(v),
        max = function(v, u) max(v),
        nobs = function(v, u) sum(!is.na(v)),
        varying = function(v, u) max(v) > min(v)
    )
    ## (`by` weighted is the grouping times its weights)
    design_statistic <- function(x, stat = "sum", by = NULL, weights = 1) {
        if (is.list(by)) {
            return(lapply(by, function(g) design_statistic(x, stat, g, weights)))
        }
        if (stat %in% names(diagnostics)) {
            return(diagnostics[[stat]](x, by))
        }
        if (!is.null(by) && !is_groups(by)) {
            by <- indicators(list(by))
        }
        x <- if (is.list(x)) do.call(cbind, x) else as.matrix(x)
        if (nrow(x) == 1L) {
            x <- matrix(x, nrow(by))
        }
        g <- weights * (if (is.null(by)) matrix(1, nrow(x)) else by)
        out <- vapply(seq_len(ncol(x)), FUN.VALUE = numeric(ncol(g)), function(j) {
            apply(g, 2L, function(u) as.numeric(statistics[[stat]](x[u != 0, j], u[u != 0])))
        })
        dim(out) <- c(ncol(g), ncol(x))
        if (stat == "varying") {
            out <- apply(out == 1, 2L, function(v) any(v, na.rm = TRUE) || any(v))
        }
        if (stat == "varying" || is.null(by)) {
            return(structure(as.vector(out), names = colnames(x)))
        }
        dimnames(out) <- if (length(c(colnames(g), colnames(x)))) list(colnames(g), colnames(x))
        out
    }
    pairs <- function(g, h) {
        n <- if (is.null(h)) colSums(g) else as.vector(crossprod(g, h))
        n[n > 0]
    }
    diagnostics <- list(
        counts = function(g, h) colSums(g),
        occupied = function(g, h) length(pairs(g, h)),
        singletons = function(g, h) sum(pairs(g, h) == 1),
        min_size = function(g, h) min(pairs(g, h)),
        max_size = function(g, h) max(pairs(g, h)),
        balanced = function(g, h) {
            all(pairs(g, h) == pairs(g, h)[1L]) && (is.null(h) || length(pairs(g, h)) == ncol(g) * ncol(h))
        },
        nested = function(g, h) all(rowSums(crossprod(g, h) > 0) == 1),
        components = function(g, h) {
            A <- crossprod(cbind(g, h)) > 0
            for (i in seq_len(ncol(A))) {
                A <- A %*% A > 0
            }
            nrow(unique(A))
        }
    )
    gram_diagonal <- function(x, weights = 1) colSums(weights * x^2)
    quadratic_diagonal <- function(x, V) rowSums((x %*% V) * x)
    design_sweep <- function(x, stats, op = "-") sweep(x, 2L, stats, op)
    design_finite <- function(x) all(is.finite(x))
    with <- function(data, expr) eval(substitute(expr), parent.frame())
    design_fuse <- function(...) if (is.null(names(substitute(list(...))))) ..1 else list(...)
})

## ---------------------------------------------------------------------------
## The scopes: what the names of an operation stand for
## ---------------------------------------------------------------------------

## Where a design comes from: `f` is its formula and `d` its data. A line gives a function that makes the design,
## `data`, those of its rows, if they are others, and whether they are on a database (`remote`) and keep their missing
## values (`missing`).
text <- function(d) {
    d$f <- as.character(d$f)
    d
}
other_order <- function(d) d[order(d$w), ]
new_table <- local({
    n <- 0L
    function(d) {
        n <<- n + 1L
        DBI::dbWriteTable(con, sprintf("routes%d", n), d)
        sprintf("routes%d", n)
    }
})
applied <- function(D, d, na.action = na.omit, ...) {
    list(new = function() design_matrix(D, d, na.action = na.action), data = d, ...)
}
stored <- function(D, d, ...) {
    ## (a DATE column of DuckDB holds whole days)
    d$moment <- as.Date(floor(as.numeric(d$moment)), origin = "1970-01-01")
    table <- new_table(d)
    list(new = function() design_matrix(D, con, table = table), data = d, remote = TRUE, ...)
}
scopes <- list(
    `in memory` = function(f, d) list(new = function() design_matrix(f, d), data = d),
    `in memory, reused, other order` = function(f, d) applied(design_matrix(f, d), other_order(d)),
    `in memory, reused, text` = function(f, d) applied(design_matrix(f, d), text(d)),
    `in memory, reused, missing values` = function(f, d) applied(design_matrix(f, d), d, na.pass, missing = TRUE),
    `in memory, from DuckDB` = function(f, d) applied(stored(f, d)$new(), d),
    `on DuckDB` = function(f, d) stored(f, d),
    `on DuckDB, reused, other order, text` = function(f, d) {
        stored(stored(f, complete(f, d))$new(), complete(f, text(other_order(d))))
    },
    `on DuckDB, reused, missing values` = function(f, d) stored(stored(f, d)$new(), d, missing = TRUE),
    `on DuckDB, from memory` = function(f, d) stored(design_matrix(f, d), complete(f, d))
)
complete <- function(f, d) d[stats::complete.cases(d[all.vars(f)]), ]

columns <- c("y", "x", "z", "w", "k", "s")
second <- function(key) if ("f" %in% key) "s" else "f"
## Text is sorted in the C locale by a grouping and on a database, and in the locale of the session by a vector in
## memory. The levels of a grouping by a logical key are 0 and 1.
c_locale <- function(v) {
    if (is.character(v)) {
        factor(v, sort(unique(v), method = "radix"))
    } else if (is.factor(v)) {
        droplevels(v)
    } else {
        v
    }
}
level <- function(v) if (is.logical(v)) as.integer(v) else c_locale(v)

base_scope <- function(formula, data, trained, key, remote, missing) {
    e <- new.env(parent = in_base)
    frame <- function(d) stats::model.frame(formula, d, na.action = if (missing) stats::na.pass else stats::na.omit)
    X <- stats::model.matrix(formula, frame(trained))
    X <- X[match(data$id, trained$id[as.integer(rownames(X))]), , drop = FALSE]
    rownames(X) <- seq_len(nrow(X))
    attr(X, "assign") <- attr(X, "contrasts") <- NULL
    e$D <- X
    ## `[` of a design never drops a dimension
    assign("[", envir = e, value = function(x, ...) {
        if (is.matrix(x) && ...length() == 2L) base::`[`(x, ..., drop = FALSE) else base::`[`(x, ...)
    })
    list2env(data[columns], e)
    ## (the names of the rows of a design are their numbers in the data)
    e$design_groups <- function(D, key) {
        in_base$indicators(lapply(data[as.integer(rownames(D)), key, drop = FALSE], level))
    }
    e$keys <- e$name <- key
    e$g <- e$design_groups(X, key)
    e$h <- e$design_groups(X, second(key))
    if (length(key) == 1L) {
        e$key <- if (remote) c_locale(data[[key]]) else data[[key]]
    }
    e$codes <- as.vector(e$g %*% seq_len(ncol(e$g)))
    e$levels <- unique(data[order(e$codes), key, drop = FALSE])
    e$levels[] <- lapply(e$levels, function(v) {
        if (is.factor(v)) {
            as.character(v)
        } else if (is.logical(v)) {
            as.integer(v)
        } else {
            v
        }
    })
    rownames(e$levels) <- NULL
    ## numbers
    p <- ncol(X)
    e$b <- seq_len(p) / 8
    e$B <- cbind(one = e$b, two = rev(e$b))
    e$last <- colnames(X)[p]
    e$V <- outer(seq_len(p), seq_len(p), function(i, j) 1 / (i + 2 * j))
    e$u <- seq_len(ncol(e$g)) / 4
    ## (R with a positive diagonal, and zeros for the aliased columns)
    delayedAssign("q", qr(D), e, e)
    delayedAssign("R", eval.env = e, assign.env = e, value = {
        kept <- seq_len(q$rank)
        R <- qr.R(q) * ifelse(diag(qr.R(q)) < 0, -1, 1)
        R[-kept, -kept] <- 0
        rownames(R) <- NULL
        R
    })
    delayedAssign("Q", eval.env = e, assign.env = e, value = {
        kept <- seq_len(q$rank)
        qr.Q(q)[, kept, drop = FALSE] %*% diag(sign(diag(qr.R(q))[kept]), q$rank)
    })
    e
}

## The names of a scope, for a new design. Those that need one are made at their first use: inside of a block, if it
## is there.
bind <- function(scope) {
    e <- list2env(scope$values, parent = globalenv())
    e$guard <- guard
    e$D <- scope$new()
    from <- list2env(list(D = e$D, keys = e$keys, h = scope$second), parent = globalenv())
    later <- function(name, value) do.call(delayedAssign, list(name, value, from, e))
    if (scope$remote) {
        for (v in columns) {
            later(v, bquote(with(D, .(as.name(v)))))
        }
    }
    if (scope$groups) {
        later("g", quote(design_groups(D, keys)))
    }
    later("h", quote(design_groups(D, h)))
    later("q", quote(qr(D)))
    e
}

new_scope <- function(where, design, key) {
    formula <- designs[[design]]
    d <- if (design == "poly") large else small
    made <- scopes[[where]](formula, d)
    remote <- isTRUE(made$remote)
    data <- if (isTRUE(made$missing)) made$data else complete(formula, made$data)
    base <- base_scope(formula, data, d, key, remote, isTRUE(made$missing))
    one <- length(key) == 1L
    ## in memory, a key by its name is a variable of the formula, and a grouping by a date is an error
    by_name <- remote ||
        all(key %in% all.vars(formula[[3L]])) && identical(lapply(data[key], class), lapply(d[key], class))
    scope <- list(
        new = made$new,
        remote = remote,
        groups = remote || !inherits(data[[key[1L]]], "Date"),
        second = if (remote) second(key) else data[second(key)],
        base = base,
        ids = data$id,
        answers = new.env(),
        values = c(
            mget(c("b", "B", "V", "u", "last"), envir = base),
            if (!remote) data[columns],
            list(keys = if (remote) key else data[key]),
            if (one) list(key = if (remote) key else data[[key]]),
            if (by_name) list(name = key)
        )
    )
    ## a design that all the operations share, with everything made outside of a block (qr() by the first that needs it)
    scope$used <- bind(scope)
    for (name in setdiff(ls(scope$used), "q")) {
        tryCatch(get(name, scope$used), error = identity)
    }
    scope
}

## ---------------------------------------------------------------------------
## The routes: other ways to write the same expression
## ---------------------------------------------------------------------------

## The calls of `fun` in an expression, changed by `change(call)`, which gives NULL for a call that it leaves alone
in_calls <- function(fun, change) {
    walk <- function(e) {
        if (!is.call(e) || is_block(e)) {
            return(e)
        }
        new <- if (identical(e[[1L]], as.name(fun))) change(e)
        if (!is.null(new)) {
            return(new)
        }
        for (i in seq_along(e)[-1L]) {
            if (is.call(e[[i]])) e[[i]] <- walk(e[[i]])
        }
        e
    }
    walk
}
## a statistic by a grouping
by_group <- function(change) {
    in_calls("design_statistic", function(e) if (is.name(e$by) && !identical(e[[2L]], quote(g))) change(e))
}
swap <- function(e, new, at) {
    e[[at]] <- new
    e
}
grouping_as <- function(e, new) if (!is_block(e)) do.call(substitute, list(e, list(g = new)))
is_block <- function(e) any(c("design_fuse", "function") %in% all.names(e))
## the columns given to an operation as an operand: not those inside of an expression
columns_as <- function(change, weights = change, least_squares = change) {
    one <- function(v, change) if (is.name(v) && as.character(v) %in% c("x", "y", "z", "w", "k")) change(v) else v
    scaled <- in_calls("*", function(e) if (identical(e[[3L]], quote(D))) swap(e, one(e[[2L]], weights), 2L))
    function(e) {
        if (!is.call(e) || is_block(e)) {
            return(e)
        }
        e <- scaled(e)
        f <- label(e[[1L]])
        if (f == "crossprod" && length(e) > 2L && "D" %in% all.names(e[[2L]])) {
            e[[3L]] <- one(e[[3L]], change)
        } else if (f == "design_statistic" && !is.null(e$by)) {
            e[[2L]] <- one(e[[2L]], change)
        } else if (f %in% c("qr.coef", "qr.fitted", "qr.resid", "qr.qty")) {
            e[[3L]] <- one(e[[3L]], least_squares)
        }
        if (!is.null(e$weights)) {
            e$weights <- one(e$weights, weights)
        }
        e
    }
}
named <- function(v) as.call(structure(list(quote(cbind), v), names = c("", as.character(v))))
## a block with these steps, where `.(e)` is the operation
block <- function(...) {
    steps <- list(...)
    function(e) {
        if (!is_block(e)) {
            call(
                "design_fuse",
                as.call(c(quote(`{`), lapply(steps, function(s) do.call(bquote, list(s, list(e = e))))))
            )
        }
    }
}
beside <- function(other, after) {
    function(e) {
        if (!is_block(e)) {
            if (after) {
                bquote(design_fuse(other = .(other), it = .(e)))
            } else {
                bquote(design_fuse(it = .(e), other = .(other)))
            }
        }
    }
}
label <- function(e) gsub("\\s+", " ", paste(deparse(e, width.cutoff = 500L), collapse = " "))
total <- function(e) identical(e[[3L]], "sum")
weighted <- function(e) if (is.null(e$weights)) e$by else bquote(.(e$weights) * .(e$by))

## `write` changes the operation, and `oracle` the oracle, when the result has another form: TRUE is the same change.
## `on` is where the route is possible, and `fresh` says that the design is new, and nothing is known about it.
route <- function(write, oracle = NULL, on = NULL, fresh = FALSE) {
    list(write = write, oracle = oracle, on = on, fresh = fresh)
}
routes <- list(
    alone = route(identity),
    ## another way to give the groups
    `by a list of one` = route(by_group(function(e) swap(e, bquote(list(.(e$by))), "by")), TRUE),
    `by a list of two` = route(by_group(function(e) swap(e, bquote(list(h, .(e$by))), "by")), TRUE),
    `by a list, twice` = route(by_group(function(e) swap(e, bquote(list(.(e$by), h, .(e$by))), "by")), TRUE),
    `by the key` = route(
        by_group(function(e) if (identical(e$by, quote(g)) && !identical(e[[2L]], 1)) swap(e, quote(key), "by")),
        TRUE
    ),
    `rowsum() by the key` = route(
        in_calls("rowsum", function(e) if (identical(e[[3L]], quote(g))) swap(e, quote(key), 3L)),
        TRUE
    ),
    `by a grouping made in place` = route(function(e) grouping_as(e, quote(design_groups(D, keys)))),
    `by a key given by its name` = route(function(e) grouping_as(e, quote(design_groups(D, name))), on = "memory"),
    ## another way to give the weights
    `weights on the grouping` = route(by_group(function(e) {
        if (!is.null(e$weights)) swap(swap(e, weighted(e), "by"), NULL, "weights")
    })),
    `weights on the values` = route(in_calls("design_statistic", function(e) {
        if (!is.null(e$weights) && total(e)) swap(swap(e, bquote(.(e$weights) * .(e[[2L]])), 2L), NULL, "weights")
    })),
    ## another operation
    `the sum as crossprod()` = route(by_group(function(e) if (total(e)) call("crossprod", weighted(e), e[[2L]]))),
    `the sum as rowsum()` = route(by_group(function(e) {
        if (total(e) && identical(e[[2L]], quote(D))) call("rowsum", e[[2L]], weighted(e))
    })),
    `crossprod() as t() %*%` = route(in_calls("crossprod", function(e) {
        if (length(e) == 3L && is.null(names(e)) && identical(e[[2L]], quote(D))) bquote(t(.(e[[2L]])) %*% .(e[[3L]]))
    })),
    ## (a grouping comes first in crossprod())
    `crossprod() transposed` = route(in_calls("crossprod", function(e) {
        if (length(e) == 3L && is.null(names(e)) && !any(c("g", "h") %in% all.names(e))) {
            bquote(t(crossprod(.(e[[3L]]), .(e[[2L]]))))
        }
    })),
    ## another way to give a column: with(), its name (that of the result too), SQL, a position
    `columns as expressions` = route(columns_as(function(v) bquote(with(D, .(v) * 1)))),
    `columns by name` = route(columns_as(as.character), columns_as(named, identity, identity), on = "a database"),
    `columns as SQL` = route(
        columns_as(function(v) bquote(DBI::SQL(.(as.character(v))))),
        columns_as(named, identity, identity),
        on = "a database"
    ),
    `a column of a design by position` = route(in_calls("[", function(e) {
        if (length(e) == 4L && identical(e[[4L]], quote(last))) swap(e, quote(which(colnames(D) == last)), 4L)
    })),
    `a column of a design by a condition` = route(in_calls("[", function(e) {
        if (length(e) == 4L && identical(e[[4L]], quote(last))) swap(e, quote(colnames(D) == last), 4L)
    })),
    `columns of a design by name` = route(in_calls("[", function(e) {
        if (length(e) == 4L && is.call(e[[4L]])) swap(e, bquote(colnames(D)[.(e[[4L]])]), 4L)
    })),
    ## a block
    `in a block` = route(block(quote(.(e))), fresh = TRUE),
    `in a block, computed there` = route(block(quote(v <- .(e)), quote(design_compute(v))), fresh = TRUE),
    `in a block with crossprod(D)` = route(
        block(quote(list(crossprod(D), .(e)))),
        function(e) bquote(list(crossprod(D), .(e))),
        fresh = TRUE
    ),
    ## (the products of least squares are computed together)
    `in a block with crossprod(D) and crossprod(D, y)` = route(
        block(quote(list(crossprod(D), crossprod(D, y), .(e)))),
        function(e) bquote(list(crossprod(D), crossprod(D, y), .(e))),
        fresh = TRUE
    )
)
## next to another operation, before and after it
partners <- expression(crossprod(D), colSums(D), sum(y), design_statistic(D, "mean", by = g))
for (other in partners) {
    routes[[paste("before", label(other))]] <- route(beside(other, FALSE), TRUE, fresh = TRUE)
    routes[[paste("after", label(other))]] <- route(beside(other, TRUE), TRUE, fresh = TRUE)
}

## ---------------------------------------------------------------------------
## The comparison
## ---------------------------------------------------------------------------

## An ordinary value. What may differ, here and nowhere else:
## - The rows of the data. A remote design has no order: its rows are read with `id`, and all are sorted by it. Their
##   names, "1" to "n", are kept by some operations in memory and not by others: they are dropped. One column can be a
##   vector or a matrix.
## - Objects of the package and sparse matrices are compared as dense matrices, and numbers whatever their type.
## - The product of two groupings has no names: its rows and columns are the codes.
## - qr.coef() on a database adds the attribute "moments".
## - The other values are the same up to rounding, and a missing value can be NA or NaN.
ordinary <- function(v, ids) {
    if (inherits(v, "xtx_remote")) {
        v <- cbind(v)
    }
    if (inherits(v, "xtx_column") || inherits(v, "xtx_remote_table")) {
        column <- inherits(v, "xtx_column")
        rows <- as.data.frame(v, keep = "id")
        ## (a table has the columns of the data too)
        values <- if (column) names(rows) != "id" else startsWith(names(rows), ".")
        rows <- rows[order(rows$id), values, drop = FALSE]
        columns <- if (column) colnames(v) %||% if (length(rows) > 1L && !any(startsWith(names(rows), "."))) names(rows)
        return(matrix(as.numeric(unlist(rows)), nrow(rows), dimnames = if (!is.null(columns)) list(NULL, columns)))
    }
    if (inherits(v, c("sparseMatrix", "xtx_matrix", "xtx_sub", "xtx_group_stat"))) {
        v <- as.matrix(v)
    }
    if (is.list(v) && !is.data.frame(v)) {
        return(lapply(v, ordinary, ids))
    }
    if (is.atomic(v) && !is.null(v) && NROW(v) == length(ids) && length(dim(v)) < 3L) {
        columns <- colnames(v)
        v <- matrix(v + 0, NROW(v))[order(ids), , drop = FALSE]
        colnames(v) <- columns
    }
    attr(v, "moments") <- NULL
    v
}

## The value, or the message of the error, and that of a warning
guard <- function(expr) {
    warned <- NULL
    value <- withCallingHandlers(
        tryCatch(expr, error = function(e) structure(conditionMessage(e), class = "failed")),
        warning = function(w) {
            warned <<- conditionMessage(w)
            invokeRestart("muffleWarning")
        },
        message = function(m) invokeRestart("muffleMessage")
    )
    list(value = value, warned = warned)
}
attempt <- function(code, env, ids) guard(ordinary(eval(code, new.env(parent = env)), ids))
failed <- function(x) inherits(x$value, "failed")

## NULL, or what is different
different <- function(got, want) {
    if (is.list(want)) {
        if (!is.list(got) || !identical(names(got), names(want)) || length(got) != length(want)) {
            return(paste("another list:", label(class(got)), label(names(got))))
        }
        for (i in seq_along(want)) {
            if (!is.null(d <- different(got[[i]], want[[i]]))) return(sprintf("%s in [[%d]]", d, i))
        }
        return(NULL)
    }
    kind <- function(v) if (is.numeric(v)) "numeric" else class(v)[1L]
    no_value <- all(is.na(want)) && (is.numeric(got) || is.logical(got))
    if (kind(got) != kind(want) && !no_value) {
        return(sprintf("%s and not %s", kind(got), kind(want)))
    }
    if (length(got) != length(want) || !identical(dim(got), dim(want))) {
        return(sprintf(
            "dimensions %s and not %s",
            label(dim(got) %||% length(got)),
            label(dim(want) %||% length(want))
        ))
    }
    names_of <- function(v) {
        c(list(names(v)), if (is.null(dimnames(v))) vector("list", length(dim(v))) else unname(dimnames(v)))
    }
    if (!identical(names_of(got), names_of(want))) {
        return(sprintf("names %s and not %s", label(names_of(got)), label(names_of(want))))
    }
    ok <- is.na(got) == is.na(want)
    known <- ok & !is.na(want)
    ok[known] <- if (is.numeric(want)) {
        got[known] == want[known] | abs(got[known] - want[known]) <= 1e-8 * pmax(1, abs(want[known]))
    } else {
        got[known] == want[known]
    }
    if (!all(ok)) {
        i <- which(!ok)[1L]
        sprintf("%d of %d values, the first %s and not %s", sum(!ok), length(ok), format(got[[i]]), format(want[[i]]))
    }
}
## NULL, or what is wrong: an error in base R is an error by every route
verdict <- function(got, want) {
    if (failed(want)) {
        return(if (!failed(got)) paste("no error; in base R:", want$value))
    }
    if (failed(got)) {
        return(paste("error:", got$value))
    }
    different(got$value, want$value) %||%
        if (!is.null(got$warned) && is.null(want$warned)) paste("warning:", got$warned)
}

## ---------------------------------------------------------------------------
## The uses of a result in a block
## ---------------------------------------------------------------------------

## `v` is the result in the block, and `v0` the same outside of a block. A function that needs an ordinary value can
## also stop with an error that names design_compute(), as ?design_fuse says.
uses <- expression(
    names(v),
    dimnames(v),
    dim(v),
    length(v),
    v[[1L]],
    v[1L],
    head(v, 2L),
    is.na(v),
    anyNA(v),
    is.finite(v),
    is.numeric(v),
    is.null(v),
    c(v),
    c(v, 1),
    unlist(list(v)),
    as.vector(v),
    rev(v),
    rep(v, 2L),
    rbind(v, v),
    cbind(v, 1),
    lapply(v, abs),
    vapply(v, abs, 0),
    ifelse(v > 0, v, 0),
    if (v[[1L]] > 0) "yes" else "no",
    if (any(v > 0)) "yes" else "no",
    identical(v, NULL),
    identical(round(v + pi, 6), round(v0 + pi, 6)),
    isTRUE(all.equal(v, v0)),
    sum(v),
    max(v),
    range(v),
    mean(v),
    median(v),
    round(v, 2),
    order(v),
    sort(v),
    which.max(v),
    which(v > 0),
    v[v > 0],
    pmax(v, 0),
    v %in% 1,
    paste(v > 0),
    data.frame(v),
    {
        changed <- v
        changed[1L] <- 0
        changed
    },
    {
        for (one in v) {
            last_one <- one
        }
        last_one
    },
    design_compute(v)
)

## The results that are used. The slow routes are for these operations too.
results <- expression(
    crossprod(D),
    crossprod(D, y),
    colSums(D),
    sum((y - D %*% b)^2),
    design_statistic(D, "mean"),
    design_statistic(D, "mean", by = g),
    design_statistic(y, "sum", by = g),
    rowsum(D, g),
    crossprod(D, weights = w)
)

## ---------------------------------------------------------------------------
## The differences of today
## ---------------------------------------------------------------------------

## An entry: the reason, the operations, the routes and the places ("<scope>, <design> by <key>"), exact or as one
## pattern that starts with "^", and a pattern of the message. Every comparison that it covers must differ, or `some`
## of them.
entry <- function(reason, op = "^", route = "^", at = "^", problem = "^", some = FALSE) {
    list(reason = reason, op = op, route = route, at = at, problem = problem, some = some)
}
unsupported <- list(
    entry(
        "a grouped product would need one Gram matrix per group",
        "^crossprod\\(D, .*by = g",
        "alone",
        "^on DuckDB",
        "not available for remote"
    ),
    entry(
        "the rows of a remote design have no order",
        c("y %*% D", "rowsum(D, key, reorder = FALSE)", "base::qr.coef(q, y)"),
        "alone",
        "^on DuckDB",
        "order"
    ),
    entry(
        "the rows stay in the database",
        c("design_finite(D)", "gram_operator(D, w)$mult(b)"),
        "alone",
        "^on DuckDB",
        "remote|in-memory"
    ),
    entry(
        "design_reduce() reads the variables from the table",
        "^design_reduce",
        "alone",
        "^on DuckDB.*, poly",
        "reader for variables"
    ),
    entry(
        "a grouping by dates needs a database",
        route = "by a grouping made in place",
        at = "^in memory.* by (day|moment)$",
        problem = "must be a vector"
    ),
    entry(
        "weights are given once",
        'design_statistic(D, "sum", by = w * g, weights = k)',
        "alone",
        problem = "Give the weights once"
    ),
    entry("diagnostics count rows", 'design_statistic(w * g, "counts")', "alone", problem = "do not use weights"),
    entry(
        "an aliased coefficient is NA, and a product needs finite ones",
        "^\\{ A <- ",
        "alone",
        "^.*missing values, missing",
        "Contains missing values"
    )
)
## (a use of a result in a block)
used_as <- function(...) paste(c(...), "in a block")
in_block <- c(
    "in a block",
    "in a block, computed there",
    "in a block with crossprod(D)",
    "in a block with crossprod(D) and crossprod(D, y)"
)
known <- c(
    list(
        entry(
            "a result in a block is not an ordinary value for these functions, and they return a wrong value",
            route = used_as(
                "names(v)",
                "is.na(v)",
                "anyNA(v)",
                "is.numeric(v)",
                "c(v)",
                "c(v, 1)",
                "unlist(list(v))",
                "identical(round(v + pi, 6), round(v0 + pi, 6))",
                "isTRUE(all.equal(v, v0))"
            )
        ),
        entry(
            "these functions stop in a block with an error that does not name design_compute()",
            route = used_as(
                "v[[1L]]",
                "is.finite(v)",
                "rep(v, 2L)",
                "rbind(v, v)",
                "ifelse(v > 0, v, 0)",
                'if (v[[1L]] > 0) "yes" else "no"',
                'if (any(v > 0)) "yes" else "no"',
                "median(v)",
                "order(v)",
                "sort(v)",
                "which.max(v)",
                "which(v > 0)",
                "pmax(v, 0)",
                "v %in% 1",
                "data.frame(v)",
                "{ changed <- v changed[1L] <- 0 changed }",
                "{ for (one in v) { last_one <- one } last_one }"
            ),
            problem = "^error"
        ),
        entry(
            "qr() stops in a block",
            "^((solve\\(|qr\\.[a-z]+\\()?qr\\(D|q\\$|qr\\.[a-zQR]+\\(q[,)])",
            in_block,
            problem = "^error"
        ),
        entry("base::qr.coef() stops in a block", "base::qr.coef(q, y)", in_block, problem = "^error"),
        entry(
            "w * D stops in a block in these functions",
            c("colSums(w * D)", "rowsum(w * D, g)"),
            in_block,
            problem = "^error"
        ),
        entry(
            "rowsum(reorder = FALSE) stops in a block",
            "rowsum(D, key, reorder = FALSE)",
            in_block,
            problem = "^error"
        ),
        entry("is.na() of a result in a block", "^\\{ M <- ", in_block, problem = "^error"),
        entry(
            "the names of the columns are lost",
            c("D %*% B", "tcrossprod(D, t(B))"),
            "alone",
            "^in memory",
            "^names"
        ),
        entry(
            "the names of the columns are lost",
            'g %*% design_statistic(cbind(x, y), "mean", by = g)',
            "alone",
            problem = "^names"
        ),
        entry(
            "the levels of a logical key by its name are text, and not 0 and 1",
            "^\\{ E <- .*name",
            "alone",
            "^in memory.* by is on$",
            "^names"
        ),
        entry(
            "the levels of a logical key by its name are text, and not 0 and 1",
            route = "by a key given by its name",
            at = "^in memory.* by (s and )?is on$",
            problem = "^names.*FALSE|character and not numeric",
            some = TRUE
        )
    ),
    if (!in_c_locale() && !is.null(con)) {
        list(
            entry(
                "new data of a design from a database: a text key is sorted in the locale of the session",
                "^\\{ E <- .*name",
                "alone",
                "^in memory, from DuckDB, main by s"
            ),
            entry(
                "new data of a design from a database: a text key is sorted in the locale of the session",
                route = "by a key given by its name",
                at = "^in memory, from DuckDB, main by s",
                some = TRUE
            )
        )
    },
    if (!is.null(con)) {
        list(
            entry(
                "a new design with poly() in design_fuse(a = , b = )",
                route = "^(before|after) ",
                at = "^on DuckDB.*, poly",
                problem = "promise already"
            ),
            entry("qr() stops in a block", "qr.coef(qr(w * D), y)", in_block, "^on DuckDB", "^error"),
            entry(
                "rows cannot be selected by a column in a block",
                "^.*x > 0",
                in_block,
                "^on DuckDB",
                "Rows of a remote design"
            ),
            entry(
                "sum and mean of a column by the name of a key",
                "^(design_statistic\\(([yz], \"(sum|mean)|cbind)|y - |crossprod\\(cbind|\\{ M)",
                "by the key",
                "^on DuckDB",
                "must be a design"
            ),
            entry(
                "a column in SQL has a name of class SQL",
                "^design_statistic\\([yz], \"[^v]",
                "columns as SQL",
                "^on DuckDB",
                "SQL"
            ),
            entry("the names of the columns are lost", "qr.coef(q, cbind(x, y))", "alone", "^on DuckDB", "^names")
        )
    }
)

## ---------------------------------------------------------------------------
## The loop
## ---------------------------------------------------------------------------

sides <- lapply(ops, function(op) {
    if (is.call(op) && identical(op[[1L]], quote(`~`))) list(op[[2L]], op[[3L]]) else list(op, op)
})
labels <- vapply(sides, function(s) label(s[[1L]]), "")
groups <- c("g", "h", "key", "keys", "name")
needs_key <- vapply(ops, function(op) any(groups %in% all.names(op)), NA)

seen <- new.env()
done <- new.env()
note <- function(i, route, scope, problem) {
    seen[[as.character(length(seen) + 1L)]] <- list(op = labels[i], route = route, at = scope$at, problem = problem)
}
defined <- function(e, scope) all(intersect(all.names(e), groups) %in% ls(scope$used))
## The oracle, and an operation alone, are evaluated once
oracle <- function(e, scope) {
    k <- label(e)
    if (is.null(scope$answers[[k]])) {
        scope$answers[[k]] <- attempt(e, scope$base, scope$ids)
    }
    scope$answers[[k]]
}
alone <- function(i, scope) {
    k <- paste("alone", i)
    if (is.null(scope$answers[[k]])) {
        got <- attempt(sides[[i]][[1L]], scope$used, scope$ids)
        scope$answers[[k]] <- list(got = got, problem = verdict(got, oracle(sides[[i]][[2L]], scope)))
    }
    scope$answers[[k]]
}
## An operation that is wrong alone is not compared by the other routes: they would repeat the same problem.
compare <- function(i, route, scope) {
    id <- paste(labels[i], route, scope$at, sep = " | ")
    if (!is.null(done[[id]])) {
        return()
    }
    done[[id]] <- TRUE
    e <- sides[[i]][[1L]]
    want <- sides[[i]][[2L]]
    r <- routes[[route]]
    code <- r$write(e)
    if (is.null(code) || !defined(code, scope) || !is.null(r$on) && scope$remote != (r$on == "a database")) {
        return()
    }
    if (route == "alone") {
        return(note(i, route, scope, alone(i, scope)$problem))
    }
    if (identical(code, e) || defined(e, scope) && !is.null(alone(i, scope)$problem)) {
        return()
    }
    want <- if (isTRUE(r$oracle)) {
        r$write(want)
    } else if (is.function(r$oracle)) {
        r$oracle(want)
    } else {
        want
    }
    got <- attempt(code, if (isTRUE(r$fresh)) bind(scope) else scope$used, scope$ids)
    note(i, route, scope, verdict(got, oracle(want, scope)))
}
## The uses of a result, all in one block, or one by one when the block stops
use <- function(i, scope) {
    e <- sides[[i]][[1L]]
    if (is_block(e) || !defined(e, scope) || !is.null(alone(i, scope)$problem)) {
        return()
    }
    v <- alone(i, scope)$got$value
    if (failed(attempt(routes[["in a block"]]$write(e), scope$used, scope$ids)) || NROW(v) == length(scope$ids)) {
        return()
    }
    want <- lapply(uses, attempt, list2env(list(v = v, v0 = v), parent = globalenv()), scope$ids)
    ## (a function that stops outside of a block too has nothing to compare)
    asked <- which(!vapply(want, failed, NA))
    env <- list2env(list(v0 = v), parent = scope$used)
    ask <- function(some) {
        guard(eval(
            bquote(design_fuse({
                v <- .(e)
                .(as.call(c(quote(list), lapply(uses[some], function(use) bquote(guard(.(use)))))))
            })),
            env
        ))
    }
    got <- ask(asked)
    got <- if (!failed(got)) {
        got$value
    } else {
        lapply(asked, function(j) {
            one <- ask(j)
            if (failed(one)) one else one$value[[1L]]
        })
    }
    for (j in seq_along(asked)) {
        one <- got[[j]]
        clear <- failed(one) && grepl("design_compute()", one$value, fixed = TRUE)
        if (!failed(one)) {
            one$value <- guard(ordinary(one$value, scope$ids))$value
        }
        note(i, paste(label(uses[[asked[j]]]), "in a block"), scope, if (!clear) verdict(one, want[[asked[j]]]))
    }
}

used_results <- vapply(results, label, "")
made <- new.env()
visit <- function(where, design = "main", key = "s", through = "alone", only = seq_along(ops), used = FALSE) {
    at <- sprintf("%s, %s by %s", where, design, paste(key, collapse = " and "))
    if (is.null(made[[at]])) {
        made[[at]] <- c(new_scope(where, design, key), at = at)
    }
    for (i in only) {
        for (route in through) {
            compare(i, route, made[[at]])
        }
        if (used && labels[i] %in% used_results) use(i, made[[at]])
    }
}

## What goes where. In memory, all the operations go by all the routes for one key. On DuckDB, all go alone, and by the
## other routes with XTX_TESTS=full. The rest is for a `few` operations (those of `results`), or for `some` of those with
## a grouping.
in_memory <- grep("^in memory", names(scopes), value = TRUE)
on_duckdb <- setdiff(names(scopes), in_memory)
if (is.null(con)) {
    in_memory <- setdiff(in_memory, "in memory, from DuckDB")
    on_duckdb <- NULL
}
beside_another <- grep("^(before|after) ", names(routes), value = TRUE)
rewritten <- setdiff(names(routes), beside_another)
few <- match(used_results, labels)
others <- match(c("crossprod(D[x > 0, ])", "colSums(w * D)", "qr.coef(qr(w * D), y)", "qr.fitted(q, y)"), labels)
by_key <- which(needs_key)
some <- by_key[seq_along(by_key) %% 6L == 0L]
keys_of <- function(where) if (grepl("text|from DuckDB", where)) list("s", "is on", c("s", "is on")) else keys
for (where in in_memory) {
    for (key in keys_of(where)) {
        visit(where, key = key, through = c("alone", "by the key", "rowsum() by the key"), only = by_key)
        visit(where, key = key, through = rewritten, only = some)
    }
}
for (where in c("in memory", "in memory, reused, missing values")) {
    for (design in setdiff(names(designs), "main")) {
        visit(where, design)
    }
}
visit("in memory", through = rewritten)
visit("in memory", through = beside_another, only = few, used = TRUE)
for (where in on_duckdb) {
    for (key in if (where == "on DuckDB") keys else c("s", "moment")) {
        visit(where, key = key, only = some)
    }
    visit(where, only = few)
}
if (!is.null(con)) {
    visit("on DuckDB")
    visit("on DuckDB", through = rewritten, only = if (full_tests) seq_along(ops) else c(few, some, others))
    visit("on DuckDB", through = beside_another, only = few, used = TRUE)
    visit(
        "on DuckDB",
        "poly",
        through = c("alone", grep("(crossprod|colSums)", beside_another, value = TRUE)),
        only = c(few[1:3], grep("^design_reduce", labels))
    )
    visit("on DuckDB, reused, missing values", "missing", only = few)
    test_con_done(con)
}
invisible(Sys.setlocale("LC_COLLATE", collate))

## The verdict: a problem that is on no list, and an entry that covers a comparison without its problem
matches <- function(pattern, x) if (startsWith(pattern[1L], "^")) grepl(pattern, x) else x %in% pattern
all_seen <- lapply(c(op = "op", route = "route", at = "at", problem = "problem"), function(field) {
    vapply(as.list(seen), function(s) s[[field]] %||% "", "")
})
listed <- logical(length(seen))
for (e in c(unsupported, known)) {
    covered <- matches(e$op, all_seen$op) & matches(e$route, all_seen$route) & matches(e$at, all_seen$at)
    differ <- nzchar(all_seen$problem) & grepl(e$problem, all_seen$problem)
    listed <- listed | covered & differ
    if (is.null(con) && grepl("DuckDB", e$at)) {
        next
    }
    true <- any(covered & differ) && (e$some || all(differ[covered]))
    fine <- which(covered & !differ)[1L]
    expect_true(
        true,
        info = if (!true) {
            sprintf(
                "no longer true, change the list: %s (%s | %s | %s)",
                e$reason,
                all_seen$op[fine],
                all_seen$route[fine],
                all_seen$at[fine]
            )
        }
    )
}
wrong <- nzchar(all_seen$problem) & !listed
for (op in labels) {
    mine <- which(all_seen$op == op)
    new <- mine[wrong[mine]]
    first <- head(new, 5L)
    expect_true(length(mine) > 0L, info = paste(op, "is compared nowhere"))
    expect_true(
        length(new) == 0L,
        info = paste(
            c(op, sprintf("  %s | %s: %s", all_seen$route[first], all_seen$at[first], all_seen$problem[first])),
            collapse = "\n"
        )
    )
}
