if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

set.seed(3)
d <- data.frame(x = rnorm(40), f = gl(4, 10), g = sample(c(3, 1, 2), 40, TRUE))
D <- design_matrix(~ x * f, d)
X <- model.matrix(~ x * f, d)
w <- runif(40)

# rowsum(): the groups, their order and the row names of base::rowsum()
expect_equal(design_statistic(D, "sum", by = d$g), rowsum(X, d$g))
expect_identical(dimnames(design_statistic(D, "sum", by = d$g)), dimnames(rowsum(X, d$g)))
fg <- factor(sample(c("b", "a", "c"), 40, TRUE), levels = c("c", "b", "a", "unused"))
expect_identical(dimnames(design_statistic(D, "sum", by = fg)), dimnames(rowsum(X, fg)))
expect_equal(design_statistic(D, "sum", by = fg), rowsum(X, fg))
cg <- sample(c("u", "v"), 40, TRUE)
expect_equal(design_statistic(D, "sum", by = cg), rowsum(X, cg))

# missing groups in a plain vector: an error
ng <- d$g
ng[c(2, 7)] <- NA
expect_error(design_statistic(D, "sum", by = ng), "missing values")

# weights through arithmetic, on one design and on a combination of two
expect_equal(design_statistic(w * D, "sum", by = d$g), rowsum(w * X, d$g))
D1 <- design_matrix(~ x * f, transform(d, x = x + 1))
X1 <- model.matrix(~ x * f, transform(d, x = x + 1))
expect_equal(design_statistic(w * D1 - D, "sum", by = d$g), rowsum(w * X1 - X, d$g), check.attributes = FALSE)

# group means
expect_equal(design_statistic((1 / tabulate(d$f)[d$f]) * D, "sum", by = d$f), rowsum(X, d$f) / as.vector(table(d$f)))

# colSums() and friends, with the names of the dense versions
expect_equal(colMeans(D), colMeans(X))
expect_equal(rowMeans(D), rowMeans(X))
expect_identical(names(colSums(D)), colnames(X))
expect_identical(names(rowSums(D)), rownames(X))
expect_equal(colMeans(w * D1 - D), colMeans(w * X1 - X), check.attributes = FALSE)

# zero rows and zero columns
D0 <- design_matrix(~ x * f, d[0, ])
expect_identical(colSums(D0), colSums(model.matrix(~ x * f, d[0, ])))
expect_identical(dim(design_statistic(D0, "sum", by = integer(0))), c(0L, ncol(D0)))

# Dense fallback, including combinations, delegates grouping to base; a
# missing group is an error.
dense <- design_matrix(lm(x ~ f, d))
fgn <- fg
fgn[1L] <- NA
for (J in list(dense, -dense, w * dense, dense - w * dense)) {
    expect_identical(design_statistic(J, "sum", by = fg), rowsum(as.matrix(J), fg))
    expect_error(design_statistic(J, "sum", by = fgn), "missing values")
}
expect_equal(design_statistic(-D, "sum", by = d$g), rowsum(-X, d$g))
expect_identical(dim(design_statistic(-D0, "sum", by = integer(0))), c(0L, ncol(D0)))
for (X in list(matrix(.Machine$integer.max, 3L), matrix(TRUE, 3L))) {
    dense <- XtX:::xtx_dense_design(X)
    expect_identical(unname(design_statistic(dense, "sum", by = c(1L, 1L, 1L))), matrix(sum(as.double(X))))
}

# Grouped column summaries keep rowsum ordering and omit unused levels.
for (J in list(D, w * D1 - D, dense)) {
    group <- rep(fg, length.out = nrow(J))
    ref <- rowsum(as.matrix(J) * 1.0, group)
    counts <- rowsum(rep(1, nrow(J)), group)
    expect_equal(design_statistic(J, "sum", by = group), ref)
    expect_equal(design_statistic(J, "mean", by = group), ref / as.vector(counts))
}
expect_identical(dim(design_statistic(D0, "mean", by = integer())), c(0L, ncol(D0)))

## rowsum() on a design: design_statistic(D, "sum", by = group)
expect_equal(rowsum(D, d$g), design_statistic(D, "sum", by = d$g))

# ---- the bound of the structured grouped sums (xtx_colsums_struct_ok()):
# relative to the G x p output, so that a grouping with millions of levels
# (a fixed effect at 5 million levels) keeps the structured kernel; the
# check allocates nothing
local({
    dat <- as.data.frame(matrix(rnorm(50), 5, 10))
    dat$y <- rnorm(5)
    D <- design_matrix(reformulate(paste0("V", 1:10), "y"), dat)
    ok <- getFromNamespace("xtx_colsums_struct_ok", "XtX")
    expect_true(ok(D, 1e6))
    expect_true(ok(D, 5e6))
    expect_true(ok(D, c(5e6, 10)))
})

## grouped sums of a combination of two designs (the Jacobian of a
## contrast): the sum of the scaled parts, structured or not
local({
    set.seed(21)
    n <- 3000
    d <- data.frame(
        y = rnorm(n),
        x1 = rnorm(n),
        f = factor(sample(letters[1:6], n, TRUE)),
        tr = factor(sample(c("a", "b"), n, TRUE)),
        g = sample(40, n, TRUE)
    )
    D <- design_matrix(y ~ tr * (x1 + f), d)
    d1 <- d
    d1$tr <- factor("b", levels = c("a", "b"))
    d0 <- d
    d0$tr <- factor("a", levels = c("a", "b"))
    D1 <- design_matrix(D, d1)
    D0 <- design_matrix(D, d0)
    X1 <- as.matrix(D1)
    X0 <- as.matrix(D0)
    s1 <- runif(n)
    s0 <- runif(n)
    for (st in c(TRUE, FALSE)) {
        op <- options(xtx.structured = st)
        expect_equal(design_statistic(D1 - D0, "sum", by = d$g), rowsum(X1 - X0, d$g), tolerance = 1e-12, info = st)
        expect_equal(
            design_statistic(s1 * D1 - s0 * D0, "sum", by = d$g),
            rowsum(s1 * X1 - s0 * X0, d$g),
            tolerance = 1e-12,
            info = st
        )
        expect_equal(
            design_statistic(D1 - D0, "mean", by = d$f),
            rowsum(X1 - X0, d$f) / as.vector(table(d$f)),
            tolerance = 1e-12,
            info = st
        )
        options(op)
    }
})

## design_statistic() by groups: designs, matrices and vectors, by a
## grouping (every level, in level order, zeros for empty groups) or by a
## plain vector (as rowsum()); a list of groupings; the removed group argument
## of colSums() and colMeans()
local({
    set.seed(5)
    n <- 400
    d <- data.frame(
        y = rnorm(n),
        x = rnorm(n),
        f = factor(sample(letters[1:4], n, TRUE)),
        g = sample(c(3, 1, 7), n, TRUE),
        h = sample(c("p", "q"), n, TRUE)
    )
    D <- design_matrix(y ~ x * f, d)
    X <- as.matrix(D)
    w <- runif(n)
    g <- design_groups(D, d["g"])
    ## a grouping: rows named by the levels, columns by the design
    S <- design_statistic(D, "sum", by = g)
    expect_equal(S, rowsum(X, d$g), tolerance = 1e-12)
    expect_identical(dimnames(S), list(c("1", "3", "7"), colnames(D)))
    expect_equal(design_statistic(w * D, "sum", by = g), rowsum(w * X, d$g), tolerance = 1e-12)
    expect_equal(design_statistic(D, "mean", by = g), rowsum(X, d$g) / as.vector(table(d$g)), tolerance = 1e-12)
    ## a grouping by two variables: rows unnamed
    g2 <- design_groups(D, d[c("g", "h")])
    expect_null(rownames(design_statistic(D, "sum", by = g2)))
    expect_identical(colnames(design_statistic(D, "sum", by = g2)), colnames(D))
    ## coded against known levels: a level with no rows sums to zero
    gl <- design_groups(D, d["g"], levels = data.frame(g = c(1, 3, 5, 7)))
    Sl <- design_statistic(D, "sum", by = gl)
    expect_identical(rownames(Sl), c("1", "3", "5", "7"))
    expect_true(all(Sl["5", ] == 0))
    expect_equal(Sl[-3, ], S, tolerance = 1e-12)
    expect_true(all(is.nan(design_statistic(D, "mean", by = gl)["5", ])))
    ## a plain vector: as rowsum(), and missing groups are an error
    expect_equal(design_statistic(D, "sum", by = d$h), rowsum(X, d$h), tolerance = 1e-12)
    expect_equal(design_statistic(X, "sum", by = d$f), rowsum(X, d$f), tolerance = 1e-12)
    expect_equal(design_statistic(d$y, "sum", by = d$h), rowsum(d$y, d$h), tolerance = 1e-12)
    expect_equal(design_statistic(d$y, "mean", by = d$h), rowsum(d$y, d$h) / as.vector(table(d$h)), tolerance = 1e-12)
    hn <- d$h
    hn[3] <- NA
    expect_error(design_statistic(D, "sum", by = hn), "missing values")
    expect_error(design_statistic(D, "sum", by = d$h[-1]), "one value per row")
    ## columns by a grouping
    expect_equal(
        design_statistic(cbind(a = d$y, b = d$x), "sum", by = g),
        rowsum(cbind(a = d$y, b = d$x), d$g),
        tolerance = 1e-12
    )
    ## a list of groupings: one matrix per grouping
    L <- design_statistic(D, "sum", by = list(g, g2))
    expect_equal(L[[1L]], S, tolerance = 1e-12)
    expect_equal(L[[2L]], design_statistic(D, "sum", by = g2), tolerance = 1e-12)
    Lm <- design_statistic(d$y, "mean", by = list(g, g2))
    expect_equal(Lm[[1L]], design_statistic(d$y, "mean", by = g), tolerance = 1e-12)
    ## a grouping of other rows
    expect_error(design_statistic(design_matrix(y ~ x, d[1:10, ]), "sum", by = g), "groups 400 rows")
    ## the removed forms fail: no group argument on a design, base R on a matrix
    expect_error(colSums(D, group = g), "design_statistic")
    expect_error(colMeans(D, group = g), "design_statistic")
    expect_error(colSums(D, group = d$g), "design_statistic")
    expect_error(rowSums(D, group = g), "unused argument")
    expect_error(colSums(X, group = g))
})

# colSums() of an unscaled structured design sums the columns without a
# vector of ones: the same values, bit for bit, as X'1, on any number of
# threads (rows past one block, terms with and without factors)
set.seed(4)
n4 <- 5000
d4 <- data.frame(
    x = rnorm(n4),
    z = rnorm(n4),
    f = factor(sample(letters[1:5], n4, TRUE)),
    h = factor(sample(1:3, n4, TRUE)),
    b = sample(c(TRUE, FALSE), n4, TRUE)
)
for (fo in list(~ x + z + I(x * z), ~ x * f + h, ~ 0 + x + f:z + poly(z, 2) + b, ~ x:z + f:h)) {
    D4 <- design_matrix(fo, d4)
    for (th in c(1L, 3L)) {
        old <- options(xtx.threads = th)
        expect_identical(colSums(D4), drop(crossprod(D4, rep(1, n4)))[colnames(D4)])
        expect_identical(colMeans(D4), colSums(D4) / n4)
        expect_equal(colSums(D4), colSums(model.matrix(fo, d4)))
        options(old)
    }
}
