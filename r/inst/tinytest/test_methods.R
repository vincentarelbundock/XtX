## The base R methods that replace exported functions: D[, j] (columns of
## the design), with() (columns from R expressions), within() (designs with
## new values of variables), design_matrix() of a numeric matrix, and the
## algebra of groupings (g %*% values, crossprod(g, x), w * g), in memory
## and on DuckDB.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

expect_equal(
    sort(grep("^[a-z]", getNamespaceExports("XtX"), value = TRUE)),
    sort(c(
        "design_finite",
        "gram_diagonal",
        "quadratic_diagonal",
        "design_fuse",
        "design_compute",
        "design_explain",
        "gram_operator",
        "design_groups",
        "design_matrices",
        "design_matrix",
        "design_parts",
        "design_statistic",
        "design_sweep",
        "design_reduce",
        "colSums",
        "colMeans",
        "rowSums",
        "rowMeans",
        "coerce",
        "qr.coef",
        "qr.fitted",
        "qr.resid",
        "qr.qty",
        "qr.qy",
        "qr.Q"
    ))
)

set.seed(3)
n <- 60
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = runif(n) + 0.5,
    f = gl(3, 20),
    firm = sample(c("a", "b", "c", "d"), n, TRUE),
    w = runif(n),
    flag = sample(c(TRUE, FALSE), n, TRUE)
)
fo <- y ~ x * f + log(z)
D <- design_matrix(fo, d)
X <- model.matrix(fo, d)

## ---- D[, j]: a design, the columns j ----
expect_inherits(D[, 2:3], "xtx_sub")
expect_identical(D[, seq_len(ncol(D))], D)
expect_equal(as.matrix(D[, c("x", "f3")]), X[, c("x", "f3")], check.attributes = FALSE)
expect_equal(as.matrix(D[, -1]), X[, -1], check.attributes = FALSE)
expect_equal(as.matrix(D[, c(TRUE, FALSE)]), X[, c(TRUE, FALSE)], check.attributes = FALSE)
expect_equal(as.matrix(D[5:9, c("x", "log(z)")]), X[5:9, c("x", "log(z)")], check.attributes = FALSE)
expect_equal(as.matrix(D[d$x > 0, 2]), X[d$x > 0, 2, drop = FALSE], check.attributes = FALSE)
expect_error(D[, "nope"], "No column")
expect_error(D[, c(1, -2)], "mix")
expect_error(D[, 99], "out of bounds")
expect_error(D[, NA], "missing")

## ---- design_matrix() of a numeric matrix ----
M <- design_matrix(X)
expect_true(inherits(M, "xtx_matrix"))
expect_identical(as.matrix(M), X)
b <- seq_len(ncol(X)) / 10
expect_error(design_matrix(X, d), "numeric matrix")

## ---- with() in memory ----
eta <- D %*% b
expect_equal(drop(with(D, y - eta)), d$y - drop(eta))
expect_equal(with(D, ifelse(y > 0, y, 0)), ifelse(d$y > 0, d$y, 0))
expect_equal(with(D, `log(z)`), log(d$z))
expect_equal(with(D, pnorm(x, sd = 2)), pnorm(d$x, sd = 2))
expect_identical(as.character(with(D, f)), as.character(d$f))
expect_error(with(M, y), "no variables")

## ---- within() ----
fit <- lm(y ~ splines::ns(x, 3) * f + log(z), data = d)
DF <- design_matrix(fit)
same_pred <- function(Dn, nd) isTRUE(all.equal(drop(Dn %*% coef(fit)), unname(predict(fit, nd))))
## an input of a transformation: the basis computed again from the knots
expect_true(same_pred(within(DF, x <- 0.5), transform(d, x = 0.5)))
expect_true(same_pred(within(DF, x <- d$x + 1), transform(d, x = x + 1)))
## a factor, by the label of a level
expect_true(same_pred(within(DF, f <- "2"), transform(d, f = factor("2", levels = levels(f)))))
## two variables at once, and a variable of the model frame by its name
expect_true(same_pred(
    within(DF, {
        x <- 0
        z <- 2
    }),
    transform(d, x = 0, z = 2)
))
expect_true(same_pred(within(DF, `log(z)` <- log(3)), transform(d, z = 3)))
## nothing changed: the design itself
expect_identical(within(DF, NULL), DF)
expect_error(within(DF, nope <- 1), "Not a variable")
expect_error(within(DF, f <- "9"), "not a level")
expect_error(within(M, x <- 1), "within")

## a variable of the model frame is also an input: the variables computed
## from it are computed again, with the parameters of the training data,
## as the design of the trained design on the new data
D2 <- design_matrix(~ x + I(x^2), data.frame(x = 1:3))
expect_equal(unname(as.matrix(within(D2, x <- 0))[, 3]), c(0, 0, 0))
set.seed(7)
dp <- data.frame(
    y = rnorm(30),
    x = runif(30, 1, 3),
    z = rnorm(30),
    g = sample(c("a", "b", "c"), 30, TRUE),
    k = sample(1:3, 30, TRUE)
)
DP <- design_matrix(y ~ x + I(x^2) + log(x) + x:z + poly(x, 2) + splines::ns(x, 3) + factor(k) + g + z, dp)
same_new <- function(Dn, nd, X = as.matrix(design_matrix(DP, nd))) {
    isTRUE(all.equal(as.matrix(Dn), X, check.attributes = FALSE))
}
expect_true(same_new(within(DP, x <- 2), transform(dp, x = 2)))
expect_true(same_new(within(DP, x <- x + 0.5), transform(dp, x = x + 0.5)))
expect_true(same_new(
    within(DP, {
        x <- 2
        z <- 0
    }),
    transform(dp, x = 2, z = 0)
))
## an input outside the model frame, and the levels of factor(k) kept
expect_true(same_new(within(DP, k <- 1L), transform(dp, k = 1L)))
expect_true(same_new(within(DP, k <- rev(dp$k)), transform(dp, k = rev(k))))
expect_error(within(DP, k <- 9L), "not a level")
expect_true(same_new(within(DP, g <- "b"), transform(dp, g = "b")))
## a variable assigned keeps its value, even when its input changes too
X2 <- as.matrix(design_matrix(DP, transform(dp, x = 2)))
X2[, "I(x^2)"] <- 7
expect_true(same_new(
    within(DP, {
        x <- 2
        `I(x^2)` <- 7
    }),
    X = X2
))
## a subset of rows
expect_true(same_new(within(DP[5:10, ], x <- 2), transform(dp, x = 2)[5:10, ]))
## an input outside the model frame that is not assigned
D3 <- design_matrix(~ x + I(x * w), data.frame(x = 1:3, w = 4:6))
expect_error(within(D3, x <- 0), "cannot be computed again")
expect_equal(
    unname(as.matrix(within(D3, {
        x <- 0
        w <- 1
    }))[, 3]),
    c(0, 0, 0)
)
## ... even when a variable of that name is in the environment of the formula
w <- 100
D3 <- design_matrix(~ x + I(x * w), data.frame(x = 1:3, w = 4:6))
expect_error(within(D3, x <- 0), "cannot be computed again")
rm(w)
## a constant of that environment is an input
c0 <- 1.5
D4 <- design_matrix(~ x + I(x - c0), data.frame(x = 1:3))
expect_equal(unname(as.matrix(within(D4, x <- 0))[, 3]), rep(-1.5, 3))
rm(c0)
## a single value stands for one in every row, of a subset too
D5 <- design_matrix(~ x + I(cumsum(x)), data.frame(x = c(1, 5, 7, 2)))
expect_equal(unname(as.matrix(within(D5, x <- 2))[, 3]), c(2, 4, 6, 8))
expect_equal(unname(as.matrix(within(D5[2:3, ], x <- 2))[, 3]), c(2, 4))
## a variable assigned its own value keeps it
expect_equal(
    unname(as.matrix(within(D2, {
        x <- 2
        `I(x^2)` <- `I(x^2)`
    }))[, 3]),
    c(1, 4, 9)
)
## assignments count as they are evaluated (xtx#2wv3): not one in a branch
## not taken; one by assign(), or in a function, even of the old value
expect_equal(
    unname(as.matrix(within(D2, {
        x <- 0
        if (FALSE) `I(x^2)` <- 7
    }))[, 3]),
    c(0, 0, 0)
)
expect_equal(
    unname(as.matrix(within(D2, {
        x <- 0
        if (TRUE) `I(x^2)` <- 7
    }))[, 3]),
    c(7, 7, 7)
)
expect_equal(
    unname(as.matrix(within(D2, {
        x <- 2
        assign("I(x^2)", `I(x^2)`)
    }))[, 3]),
    c(1, 4, 9)
)
expect_equal(
    unname(as.matrix(within(D2, {
        x <- 2
        invisible(lapply(1, function(i) `I(x^2)` <<- `I(x^2)`))
    }))[, 3]),
    c(1, 4, 9)
)
expect_equal(unname(as.matrix(within(D2, x[2] <- 5))[, 2:3]), cbind(c(1, 5, 3), c(1, 25, 9)))
## a column of the data that is not a variable of the model frame is never
## read from the environment, even where its stored values match (x all 0)
w <- 100
D7 <- design_matrix(~ x + I(x * w), data.frame(x = c(0, 0, 0), w = 4:6))
expect_error(within(D7, x <- 1), "column of the data")
expect_equal(
    unname(as.matrix(within(D7, {
        x <- 1
        w <- 2
    }))[, 3]),
    c(2, 2, 2)
)
expect_error(within(design_matrix(~ I(x * w), data.frame(x = c(0, 0, 0), w = 4:6)), x <- 1), "column of the data")
rm(w)
## (a design of a fitted model has no record: its stored values are checked)
d8 <- data.frame(y = 1:4, x = c(1, 2, 4, 3), w = c(2, 5, 3, 1))
D8 <- design_matrix(lm(y ~ x + I(x * w), d8))
expect_error(within(D8, x <- 1), "cannot be computed again")
## a matrix keeps its columns: a single value, or one row as a vector
dm <- data.frame(y = 1:3)
dm$m <- matrix(1:6, 3)
Dm <- design_matrix(~ m + rowSums(m), dm)
expect_equal(unname(as.matrix(within(Dm, m <- c(10, 20)))[, -1]), matrix(c(10, 20, 30), 3, 3, byrow = TRUE))
expect_equal(unname(as.matrix(within(Dm, m <- 1))[, -1]), matrix(c(1, 1, 2), 3, 3, byrow = TRUE))
expect_equal(unname(as.matrix(within(Dm[2:3, ], m <- c(10, 20)))[, -1]), matrix(c(10, 20, 30), 2, 3, byrow = TRUE))
## (an input of the data only: its columns recorded by design_matrix())
Dm1 <- design_matrix(~ rowSums(m), dm)
expect_equal(unname(as.matrix(within(Dm1, m <- c(10, 20)))[, 2]), c(30, 30, 30))
## (and its column names: m[, "left"] still selects its column)
dmn <- data.frame(y = 1:3)
dmn$m <- matrix(1:6, 3, dimnames = list(NULL, c("left", "right")))
Dmn <- design_matrix(~ m[, "left"], dmn)
expect_equal(unname(as.matrix(within(Dmn, m <- c(10, 20)))[, 2]), c(10, 10, 10))
## the record of the data from a tibble and a data.table, whose `[` selects
## rows (each column read by `[[`)
dl <- list(x = c(0, 0, 0, 0), w = c(2, 5, 3, 1))
for (pkg in c("tibble", "data.table")) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
        next
    }
    dd <- if (pkg == "tibble") tibble::as_tibble(dl) else data.table::as.data.table(dl)
    if (pkg == "data.table") {
        data.table::setkeyv(dd, "w")
    }
    Dd <- design_matrix(~ x + I(x * w), dd)
    expect_equal(sort(names(Dd$data_inputs)), c("w", "x"), info = pkg)
    expect_error(within(Dd, x <- 1), "column of the data", info = pkg)
}
## an unseen level is an error, beside a missing value
D6 <- design_matrix(~ factor(k), data.frame(k = c(1, 2, 3, 1)))
expect_error(within(D6, k <- c(1, 9, NA, 2)), "not a level")

## a value is given its n rows only where they are read: the design is that
## of the modified data, whether or not a variable is computed again
d9 <- transform(dp[1:6, ], g = factor(g, levels = c("a", "b", "c")))
d9$m <- matrix(1:12, 6)
D9 <- design_matrix(~ x * g + z + m, d9)
D9t <- design_matrix(~ x * g + I(cumsum(x)) + z + m + rowSums(m), d9)
new_m <- function(v) {
    d9$m <- matrix(v, 6, 2, byrow = TRUE)
    d9
}
for (Dk in list(D9, D9t)) {
    same_d9 <- function(Dn, nd) same_new(Dn, X = as.matrix(design_matrix(Dk, nd)))
    expect_true(same_d9(within(Dk, g <- "b"), transform(d9, g = factor("b", levels = levels(g)))))
    expect_true(same_d9(within(Dk, g <- rev(g)), transform(d9, g = rev(g))))
    expect_true(same_d9(within(Dk, z <- 2), transform(d9, z = 2)))
    expect_true(same_d9(within(Dk, x <- 2), transform(d9, x = 2)))
    expect_true(same_d9(within(Dk, x <- rev(x)), transform(d9, x = rev(x))))
    expect_true(same_d9(within(Dk, m <- 3), new_m(3)))
    expect_true(same_d9(within(Dk, m <- c(3, 4)), new_m(c(3, 4))))
    expect_true(same_d9(
        within(Dk, {
            x <- 2
            g <- "c"
            m <- c(3, 4)
        }),
        transform(new_m(c(3, 4)), x = 2, g = factor("c", levels = levels(g)))
    ))
    expect_error(within(Dk, z <- c(1, 2)))
    expect_error(
        within(Dk, {
            z <- 2
            nope <- 1
        }),
        "Not a variable"
    )
    expect_true(same_new(
        within(Dk[2, ], g <- "b"),
        X = as.matrix(design_matrix(Dk, transform(d9, g = factor("b", levels = levels(g)))))[2, , drop = FALSE]
    ))
}
## (a variable that all.vars() does not see in a term computed again)
D9g <- design_matrix(~ x + I(z * cumsum(get("x"))), d9)
expect_equal(
    unname(as.matrix(within(D9g, {
        x <- 2
        z <- 3
    }))[, 3]),
    6 * 1:6
)

## ---- groupings as indicator matrices ----
g <- design_groups(D, d["firm"])
g2 <- design_groups(D, d["f"])
y <- with(D, y)
ybar <- design_statistic(y, "mean", by = g)
expect_equal(drop(g %*% ybar), ave(d$y, d$firm))
expect_equal(drop(y - g %*% ybar), d$y - ave(d$y, d$firm))
expect_equal(crossprod(g, D), design_statistic(D, "sum", by = g))
expect_equal(crossprod(g, y), design_statistic(y, "sum", by = g))
expect_equal(crossprod(d$w * g, D), design_statistic(D, "sum", by = g, weights = d$w))
expect_equal(crossprod(g * d$w, D), design_statistic(D, "sum", by = g, weights = d$w))
expect_equal(as.matrix(crossprod(g, g2)), unclass(table(d$firm, d$f)), check.attributes = FALSE)
expect_equal(as.matrix(crossprod(g, d$w * g2)), as.matrix(group_crosstab(g, g2, d$w)))
expect_equal(as.matrix(crossprod(g)), diag(as.vector(table(d$firm))), check.attributes = FALSE)
## nested: G1 non-zero entries
gf <- design_groups(D, d[c("firm", "f")])
expect_true(length(crossprod(gf, g)@x) == gf$G)
expect_false(length(crossprod(g, g2)@x) == g$G)
expect_error(g + 1, "only weights")
expect_error(ybar %*% g, "grouping first")
expect_error((d$w * g) %*% ybar, "without weights")

## ---- remote ---- (one connection and table for the file: con, "d", R)
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    R <- design_matrix(fo, con, table = "d")
    expect_equal(as.matrix(R[, c("x", "f3")]), X[, c("x", "f3")], check.attributes = FALSE)
    expect_equal(sort(as.vector(as.matrix(R[DBI::SQL("x > 0"), "x"]))), sort(d$x[d$x > 0]))
    etar <- R %*% b
    r <- with(R, y - etar)
    expect_true(inherits(r, "xtx_column"))
    expect_equal(sum(r), sum(d$y - drop(eta)))
    expect_equal(sum(with(R, ifelse(y > 0, y, 0))), sum(pmax(d$y, 0)))
    expect_equal(sum(with(R, pmax(r, 0))), sum(pmax(d$y - drop(eta), 0)))
    expect_equal(sum(with(R, pmin(r, 0, -1))), sum(pmin(d$y - drop(eta), -1)))
    expect_equal(
        sum(with(R, pnorm(etar, mean = 1, sd = 2, lower.tail = FALSE))),
        sum(pnorm(drop(eta), 1, 2, lower.tail = FALSE))
    )
    expect_equal(sum(with(R, dnorm(x, sd = 2))), sum(dnorm(d$x, sd = 2)))
    expect_equal(sum(with(R, pcauchy(x))), sum(pcauchy(d$x)))
    expect_equal(sum(with(R, firm == "a")), sum(d$firm == "a"))
    expect_equal(sum(with(R, flag)), sum(d$flag))
    expect_equal(sum(with(R, DBI::SQL("x * 2"))), sum(d$x * 2))
    expect_equal(with(R, pnorm(1.96)), pnorm(1.96))
    ## pmax of columns never missing is DuckDB's greatest(), without guards
    expect_true(grepl("greatest", unclass(with(R, pmax(x, 0)))$sql))
    ## no SQL translation: evaluated in R into a table, combining with the
    ## other columns of the design
    expect_message(lp <- with(R, pnorm(x, log.p = TRUE)), "R")
    expect_equal(sum(lp), sum(pnorm(d$x, log.p = TRUE)))
    double_it <- function(v) {
        stopifnot(is.numeric(v))
        v * 2
    }
    expect_message(with(R, double_it(x)), "R")
    expect_equal(sum(with(R, double_it(x)) + r), sum(d$x * 2 + d$y - drop(eta)))
    expect_error(with(R, double_it(r)))
    ## stored in a table
    rc <- with(R, r^2, compute = TRUE)
    expect_equal(sum(rc), sum((d$y - drop(eta))^2))
    rn <- with(R, r, compute = "resid_tbl")
    expect_true(DBI::dbExistsTable(con, "resid_tbl"))
    expect_error(with(R, r, compute = "resid_tbl"))
    rn <- with(R, r, compute = "resid_tbl", overwrite = TRUE)
    expect_equal(sum(rn), sum(r))
    expect_error(within(R, x <- 1))
    ## groupings
    gr <- design_groups(R, "firm")
    yr <- with(R, y)
    dm <- yr - gr %*% design_statistic(yr, "mean", by = gr)
    expect_equal(sum(dm^2), sum((d$y - ave(d$y, d$firm))^2))
    expect_equal(crossprod(gr, R), crossprod(g, D), check.attributes = FALSE)
    expect_equal(crossprod(with(R, w) * gr, R), crossprod(d$w * g, D), check.attributes = FALSE)
    expect_equal(as.matrix(crossprod(gr, design_groups(R, "f"))), as.matrix(crossprod(g, g2)), check.attributes = FALSE)
}

# terms(): the terms of a design, with the predvars of its transformations
d_t <- data.frame(y = rnorm(20), x = rnorm(20), f = gl(2, 10))
fit_t <- lm(y ~ poly(x, 2) + f, d_t)
tt_t <- terms(design_matrix(fit_t, newdata = d_t[1:3, ]))
expect_inherits(tt_t, "terms")
expect_equal(attr(tt_t, "predvars"), attr(delete.response(terms(fit_t)), "predvars"))
expect_equal(attr(terms(design_matrix(y ~ x, d_t)), "term.labels"), "x")

## rowsum(): design_statistic(x, "sum", by = group), as base R's rowsum() on
## the dense matrix; as.ts(): the dense matrix as a time series (ar())
D <- design_matrix(fo, d)
X <- as.matrix(D)
expect_equal(rowsum(D, d$firm), rowsum(X, d$firm))
expect_equal(rowsum(d$w * D, d$f), rowsum(d$w * X, d$f))
expect_equal(rowsum(D, design_groups(D, d["firm"])), design_statistic(D, "sum", by = design_groups(D, d["firm"])))
## reorder = FALSE: the groups in the order of their first row, as base R
expect_identical(rowsum(D, d$firm, reorder = FALSE), rowsum(X, d$firm, reorder = FALSE))
expect_identical(rownames(rowsum(D, d$firm, reorder = FALSE)), unique(d$firm))
expect_equal(rowsum(d$w * D, d$f, reorder = FALSE), rowsum(d$w * X, d$f, reorder = FALSE))
ff <- factor(d$firm, levels = c("d", "c", "b", "a", "zz")) # factor, unused level
expect_equal(rowsum(D, ff, reorder = FALSE), rowsum(X, ff, reorder = FALSE))
gnum <- rep(c(3.5, -1, 2), length.out = nrow(d)) # numeric groups
expect_equal(rowsum(D, gnum, reorder = FALSE), rowsum(X, gnum, reorder = FALSE))
expect_equal(rowsum(D[, c(1, 3)], d$firm, reorder = FALSE), rowsum(X[, c(1, 3)], d$firm, reorder = FALSE))
expect_equal(crossprod(rowsum(d$w * D, d$firm, reorder = FALSE)), crossprod(rowsum(d$w * X, d$firm)))
expect_error(rowsum(D, replace(d$firm, 2, NA), reorder = FALSE), "missing")
expect_error(rowsum(D, design_groups(D, d["firm"]), reorder = FALSE), "vector")
expect_error(rowsum(D, d$firm, reorder = NA), "reorder")
expect_error(rowsum(D, d$firm, na.rm = TRUE), "na.rm")
expect_error(rowsum(D, d$firm, foo = 1), "foo")
expect_equal(as.ts(D), as.ts(X))
expect_equal(
    ar(as.ts(D[, c("x", "log(z)")]), order.max = 1, aic = FALSE)$ar,
    ar(as.ts(X[, c("x", "log(z)")]), order.max = 1, aic = FALSE)$ar
)
if (requireNamespace("duckdb", quietly = TRUE)) {
    expect_equal(rowsum(R, "firm"), rowsum(X, d$firm), check.attributes = FALSE)
    expect_equal(dimnames(rowsum(R, "firm")), dimnames(rowsum(X, d$firm)))
    expect_error(rowsum(R, "firm", reorder = FALSE), "no order")
}

## t(): a lazy transpose; t(D) %*% y is crossprod(D, y), M %*% t(D) is
## t(D %*% t(M))
D <- design_matrix(fo, d)
X <- as.matrix(D)
M <- matrix(seq_len(3 * ncol(D)) / 10, 3)
expect_equal(dim(t(D)), rev(dim(D)))
expect_equal(dimnames(t(D)), rev(dimnames(X)))
expect_identical(t(t(D)), D)
expect_equal(as.matrix(t(D)), t(X))
expect_equal(t(D) %*% d$w, t(X) %*% d$w)
expect_equal(t(D) %*% cbind(d$w, 1), t(X) %*% cbind(d$w, 1))
expect_equal(t(D) %*% (d$w * D), t(X) %*% (d$w * X))
expect_equal(M %*% t(D), M %*% t(X), check.attributes = FALSE)
expect_equal(M[1, ] %*% t(D), M[1, , drop = FALSE] %*% t(X), check.attributes = FALSE)
expect_equal(t(d$w * D) %*% d$w, t(d$w * X) %*% d$w)
## the idiom of clustered HC2/HC3: a block X_g V X_g' of a few rows
V <- solve(crossprod(X))
expect_equal(D[1:4, ] %*% V %*% t(D[1:4, ]), X[1:4, ] %*% V %*% t(X[1:4, ]), check.attributes = FALSE)
expect_equal(D %*% t(D), X %*% t(X), check.attributes = FALSE)
expect_error(t(D) %*% t(D), "supported")
if (requireNamespace("duckdb", quietly = TRUE)) {
    expect_equal(t(R) %*% "w", crossprod(R, "w"))
    expect_identical(t(t(R)), R)
    expect_error(M %*% t(R), "remote")
}

## ---- M %*% design: crossprod(t(M), design) ----
set.seed(11)
d_m <- data.frame(y = rnorm(40), x = rnorm(40), f = gl(4, 10))
D_m <- design_matrix(y ~ x * f, d_m)
X_m <- model.matrix(y ~ x * f, d_m)
M_m <- matrix(rnorm(3 * 40), 3)
expect_equal(M_m %*% D_m, M_m %*% X_m, check.attributes = FALSE)
expect_equal(d_m$x %*% D_m, d_m$x %*% X_m, check.attributes = FALSE)
expect_equal(M_m %*% (d_m$x * D_m), M_m %*% (d_m$x * X_m), check.attributes = FALSE)
expect_equal(M_m %*% D_m[, c(1, 3)], M_m %*% X_m[, c(1, 3)], check.attributes = FALSE)
expect_equal(t(D_m) %*% diag(40) %*% D_m, crossprod(X_m), check.attributes = FALSE)
expect_error(matrix(1, 2, 39) %*% D_m, "non-conformable")
expect_error("a" %*% D_m, "numeric")

## ---- tcrossprod(x, y) = x %*% t(y) ----
B_m <- matrix(rnorm(2 * ncol(X_m)), 2)
expect_equal(tcrossprod(D_m, B_m), tcrossprod(X_m, B_m), check.attributes = FALSE)
expect_equal(tcrossprod(B_m, D_m), tcrossprod(B_m, X_m), check.attributes = FALSE)
expect_equal(tcrossprod(seq_len(ncol(X_m)), D_m), tcrossprod(seq_len(ncol(X_m)), X_m), check.attributes = FALSE)
expect_equal(tcrossprod(t(D_m), M_m), tcrossprod(t(X_m), M_m), check.attributes = FALSE)
expect_equal(tcrossprod(M_m, t(D_m)), tcrossprod(M_m, t(X_m)), check.attributes = FALSE)
expect_equal(tcrossprod(t(D_m)), crossprod(X_m), check.attributes = FALSE)
expect_equal(tcrossprod(d_m$x * D_m, B_m), tcrossprod(d_m$x * X_m, B_m), check.attributes = FALSE)
expect_equal(
    tcrossprod(B_m[, c(1, 3)], D_m[, c(1, 3)]),
    tcrossprod(B_m[, c(1, 3)], X_m[, c(1, 3)]),
    check.attributes = FALSE
)
expect_equal(tcrossprod(D_m), tcrossprod(X_m), check.attributes = FALSE)
expect_equal(tcrossprod(D_m, D_m), tcrossprod(X_m, X_m), check.attributes = FALSE)
expect_error(tcrossprod(D_m, seq_len(ncol(X_m))), "rows")
if (requireNamespace("duckdb", quietly = TRUE)) {
    DBI::dbWriteTable(con, "d_m", d_m)
    R_m <- design_matrix(y ~ x * f, con, table = "d_m")
    expect_error(M_m %*% R_m, "no order")
    expect_error(M_m %*% R_m[, 1:2], "no order")
    expect_equal(
        sort(as.vector(as.matrix(tcrossprod(R_m, B_m[1, , drop = FALSE])))),
        sort(drop(tcrossprod(X_m, B_m[1, , drop = FALSE]))),
        check.attributes = FALSE
    )
    expect_equal(tcrossprod(t(R_m), "x"), crossprod(X_m, d_m$x), check.attributes = FALSE)
    expect_error(tcrossprod(B_m, R_m), "remote")
    test_con_done(con)
}

## rbind(), anyNA(), is.na() and mean() answer for the matrix of the design
db <- data.frame(y = c(1, 2, 3, 4), x = c(1, NA, 3, Inf), f = factor(c("a", "b", "b", NA)))
Db <- design_matrix(design_matrix(y ~ x + f, data.frame(y = 1:3, x = 1:3 / 2, f = factor(c("a", "b", "b")))), db)
Mb <- as.matrix(Db)
for (X in list(Db, 2 * Db, 2 * Db - Db, Db[, 2:3], Db[c(4, 1, 1, 2), ], XtX:::as_design(Mb))) {
    M <- as.matrix(X)
    expect_identical(rbind(X, X), rbind(M, M))
    expect_identical(rbind(1, X, last = seq_len(ncol(M))), rbind(1, M, last = seq_len(ncol(M))))
    expect_identical(anyNA(X), TRUE)
    expect_identical(is.na(X), is.na(M))
    expect_error(mean(X), "colMeans")
}
expect_identical(rbind(Db, 1 * Db, Db[, 1:3]), rbind(Mb, 1 * Mb, Mb))
last <- c(1, 2, 3)
expect_identical(rbind(Db, last), rbind(Mb, last))
expect_identical(rbind(Db, last, deparse.level = 0), rbind(Mb, last, deparse.level = 0))
# an infinite value is not a missing one; a column without missing values
expect_false(anyNA(Db[c(1, 3), ]))
expect_false(anyNA(design_matrix(~x, data.frame(x = c(1, Inf)))))
expect_true(anyNA(0 * design_matrix(~x, data.frame(x = c(1, Inf)))))
expect_false(anyNA(Db[, 1]))
expect_false(anyNA(Db[0, ]))
expect_identical(design_fuse({
    E <- 2 * Db
    rbind(E, Db)
}), rbind(2 * Mb, Mb))
expect_error(rbind(design_groups(Db, c(1, 1, 2, 2)), 1), "grouping")
if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    DBI::dbWriteTable(con, "db", db[1:3, ])
    R <- design_matrix(~x, con, table = "db")
    expect_false(anyNA(R))
    expect_error(rbind(R, R), "stay in the database")
    R <- design_matrix(design_matrix(~x, data.frame(x = 1:3 / 2)), con, table = "db")
    expect_true(anyNA(R))
    expect_true(anyNA(R[, 2]))
    expect_false(anyNA(R[, 1]))
    expect_true(anyNA(with(R, x)))
    expect_equal(sum(is.na(R)), 1)
    expect_error(mean(R[, 2]), "colMeans")
    DBI::dbDisconnect(con, shutdown = TRUE)
}
