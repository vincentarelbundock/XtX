source("helpers.R")
library(xtx)

set.seed(3)
d <- data.frame(x = rnorm(40), f = gl(4, 10), g = sample(c(3, 1, 2), 40, TRUE))
D <- design_matrix(~ x * f, d)
X <- model.matrix(~ x * f, d)
w <- runif(40)

# rowsum(): the groups, their order and the row names of base::rowsum()
expect_equal(colSums(D, group = d$g), rowsum(X, d$g))
expect_identical(dimnames(colSums(D, group = d$g)), dimnames(rowsum(X, d$g)))
expect_equal(colSums(D, group = d$g, reorder = FALSE), rowsum(X, d$g, reorder = FALSE))
expect_identical(rownames(colSums(D, group = d$g, reorder = FALSE)), rownames(rowsum(X, d$g, reorder = FALSE)))
fg <- factor(sample(c("b", "a", "c"), 40, TRUE), levels = c("c", "b", "a", "unused"))
expect_identical(dimnames(colSums(D, group = fg)), dimnames(rowsum(X, fg)))
expect_equal(colSums(D, group = fg), rowsum(X, fg))
cg <- sample(c("u", "v"), 40, TRUE)
expect_equal(colSums(D, group = cg), rowsum(X, cg))

# missing groups: a row of their own, with base R's warning
ng <- d$g
ng[c(2, 7)] <- NA
expect_warning(colSums(D, group = ng), "missing values for 'group'")
expect_equal(suppressWarnings(colSums(D, group = ng)), suppressWarnings(rowsum(X, ng)))
expect_identical(rownames(suppressWarnings(colSums(D, group = ng))), rownames(suppressWarnings(rowsum(X, ng))))

# weights through arithmetic, on one design and on a combination of two
expect_equal(colSums(w * D, group = d$g), rowsum(w * X, d$g))
D1 <- design_matrix(~ x * f, transform(d, x = x + 1))
X1 <- model.matrix(~ x * f, transform(d, x = x + 1))
expect_equal(colSums(w * D1 - D, group = d$g), rowsum(w * X1 - X, d$g), check.attributes = FALSE)

# group means
expect_equal(colSums((1 / tabulate(d$f)[d$f]) * D, group = d$f), rowsum(X, d$f) / as.vector(table(d$f)))

# colSums() and friends, with the names of the dense versions
expect_equal(colSums(D), colSums(X))
expect_equal(colMeans(D), colMeans(X))
expect_equal(rowSums(D), rowSums(X))
expect_equal(rowMeans(D), rowMeans(X))
expect_identical(names(colSums(D)), colnames(X))
expect_identical(names(rowSums(D)), rownames(X))
expect_equal(colMeans(w * D1 - D), colMeans(w * X1 - X), check.attributes = FALSE)

# zero rows and zero columns
D0 <- design_matrix(~ x * f, d[0, ])
expect_identical(colSums(D0), colSums(model.matrix(~ x * f, d[0, ])))
expect_identical(dim(colSums(D0, group = integer(0))), c(0L, ncol(D0)))

# Dense fallback, including combinations, delegates grouping and NA handling to base.
dense <- design_matrix(lm(x ~ f, d))
fg[1L] <- NA
for (J in list(dense, -dense, w * dense, dense - w * dense)) {
    for (reorder in c(FALSE, TRUE)) {
        expect_identical(suppressWarnings(colSums(J, group = fg, reorder = reorder)),
                         suppressWarnings(rowsum(as.matrix(J), fg, reorder)))
    }
}
expect_equal(colSums(-D, group = d$g), rowsum(-X, d$g))
expect_identical(dim(colSums(-D0, group = integer(0))), c(0L, ncol(D0)))
for (X in list(matrix(.Machine$integer.max, 3L), matrix(TRUE, 3L))) {
    dense <- xtx:::xtx_dense_design(X)
    expect_identical(unname(colSums(dense, group = c(1L, 1L, 1L))), matrix(sum(as.double(X))))
}

# Grouped column summaries keep rowsum ordering and omit unused levels.
for (J in list(D, w * D1 - D, dense)) {
    group <- rep(fg, length.out = nrow(J))
    ref <- suppressWarnings(rowsum(as.matrix(J) * 1.0, group))
    counts <- suppressWarnings(rowsum(rep(1, nrow(J)), group))
    expect_equal(suppressWarnings(colSums(J, group = group)), ref)
    expect_equal(suppressWarnings(colMeans(J, group = group)), ref / as.vector(counts))
}
expect_identical(dim(colMeans(D0, group = integer())), c(0L, ncol(D0)))

## rowsum() on a design is no longer supported (group_sums())
expect_error(rowsum(D, d$g))

# ---- the bound of the structured grouped sums (xtx_colsums_struct_ok()):
# relative to the G x p output, so that a grouping with millions of levels
# (a fixed effect at 5 million levels) keeps the structured kernel; the
# check allocates nothing
local({
    dat <- as.data.frame(matrix(rnorm(50), 5, 10))
    dat$y <- rnorm(5)
    D <- design_matrix(reformulate(paste0("V", 1:10), "y"), dat)
    ok <- getFromNamespace("xtx_colsums_struct_ok", "xtx")
    expect_true(ok(D, 1e6))
    expect_true(ok(D, 5e6))
    expect_true(ok(D, c(5e6, 10)))
})

## grouped sums of a combination of two designs (the Jacobian of a
## contrast): the sum of the scaled parts, structured or not
local({
    set.seed(21)
    n <- 3000
    d <- data.frame(y = rnorm(n), x1 = rnorm(n), f = factor(sample(letters[1:6], n, TRUE)),
                    tr = factor(sample(c("a", "b"), n, TRUE)), g = sample(40, n, TRUE))
    D <- design_matrix(y ~ tr * (x1 + f), d)
    d1 <- d; d1$tr <- factor("b", levels = c("a", "b"))
    d0 <- d; d0$tr <- factor("a", levels = c("a", "b"))
    D1 <- design_matrix(D, d1); D0 <- design_matrix(D, d0)
    X1 <- as.matrix(D1); X0 <- as.matrix(D0)
    s1 <- runif(n); s0 <- runif(n)
    for (st in c(TRUE, FALSE)) {
        op <- options(xtx.structured = st)
        expect_equal(colSums(D1 - D0, group = d$g), rowsum(X1 - X0, d$g), tolerance = 1e-12, info = st)
        expect_equal(colSums(s1 * D1 - s0 * D0, group = d$g), rowsum(s1 * X1 - s0 * X0, d$g), tolerance = 1e-12, info = st)
        expect_equal(colMeans(D1 - D0, group = d$f), rowsum(X1 - X0, d$f) / as.vector(table(d$f)), tolerance = 1e-12, info = st)
        options(op)
    }
})

## group_sums() and group_means(): designs, matrices and vectors, by a
## grouping (every level, in level order, zeros for empty groups) or by a
## plain vector (as rowsum()); a list of groupings; the deprecated colSums()
local({
    set.seed(5)
    n <- 400
    d <- data.frame(y = rnorm(n), x = rnorm(n), f = factor(sample(letters[1:4], n, TRUE)),
                    g = sample(c(3, 1, 7), n, TRUE), h = sample(c("p", "q"), n, TRUE))
    D <- design_matrix(y ~ x * f, d)
    X <- as.matrix(D)
    w <- runif(n)
    g <- design_groups(D, d["g"])
    ## a grouping: rows named by the levels, columns by the design
    S <- group_sums(D, g)
    expect_equal(S, rowsum(X, d$g), tolerance = 1e-12)
    expect_identical(dimnames(S), list(c("1", "3", "7"), colnames(D)))
    expect_equal(group_sums(w * D, g), rowsum(w * X, d$g), tolerance = 1e-12)
    expect_equal(group_means(D, g), rowsum(X, d$g) / as.vector(table(d$g)), tolerance = 1e-12)
    ## a grouping by two variables: rows unnamed
    g2 <- design_groups(D, d[c("g", "h")])
    expect_null(rownames(group_sums(D, g2)))
    expect_identical(colnames(group_sums(D, g2)), colnames(D))
    ## coded against known levels: a level with no rows sums to zero
    gl <- design_groups(D, d["g"], levels = data.frame(g = c(1, 3, 5, 7)))
    Sl <- group_sums(D, gl)
    expect_identical(rownames(Sl), c("1", "3", "5", "7"))
    expect_true(all(Sl["5", ] == 0))
    expect_equal(Sl[-3, ], S, tolerance = 1e-12)
    expect_true(all(is.nan(group_means(D, gl)["5", ])))
    ## a plain vector: as rowsum(), and missing groups are an error
    expect_equal(group_sums(D, d$h), rowsum(X, d$h), tolerance = 1e-12)
    expect_equal(group_sums(X, d$f), rowsum(X, d$f), tolerance = 1e-12)
    expect_equal(group_sums(d$y, d$h), rowsum(d$y, d$h), tolerance = 1e-12)
    expect_equal(group_means(d$y, d$h), rowsum(d$y, d$h) / as.vector(table(d$h)), tolerance = 1e-12)
    hn <- d$h
    hn[3] <- NA
    expect_error(group_sums(D, hn), "missing values")
    expect_error(group_sums(D, d$h[-1]), "one value per row")
    ## columns by a grouping
    expect_equal(group_sums(cbind(a = d$y, b = d$x), g), rowsum(cbind(a = d$y, b = d$x), d$g), tolerance = 1e-12)
    ## a list of groupings: one matrix per grouping
    L <- group_sums(D, list(g, g2))
    expect_equal(L[[1L]], S, tolerance = 1e-12)
    expect_equal(L[[2L]], group_sums(D, g2), tolerance = 1e-12)
    Lm <- group_means(d$y, list(g, g2))
    expect_equal(Lm[[1L]], group_means(d$y, g), tolerance = 1e-12)
    ## a grouping of other rows
    expect_error(group_sums(design_matrix(y ~ x, d[1:10, ]), g), "groups 400 rows")
})
