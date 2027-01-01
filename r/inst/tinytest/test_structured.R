if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# The column-structured kernels (used for finite designs) agree with the
# dense computation and with the row kernels, up to rounding.
close_to <- function(a, b, tol = 1e-10) {
    identical(dim(as.matrix(a)), dim(as.matrix(b))) && !anyNA(a) && all(near_each(a, b, tol, least = 1))
}
rows_only <- function(expr) {
    old <- options(xtx.structured = FALSE)
    on.exit(options(old))
    expr
}

set.seed(21)
used <- 0
for (r in 1:150) {
    d <- fuzz_data(sample(c(5, 40, 300), 1), special = FALSE)
    fo <- fuzz_formula()
    D <- tryCatch(suppressWarnings(design_matrix(fo, d, contrasts.arg = fuzz_contrasts(d))), error = function(e) NULL)
    if (is.null(D) || ncol(D) == 0L) {
        next
    }
    X <- as.matrix(D)
    if (!all(is.finite(X)) || !XtX:::xtx_struct_ok(D)) {
        next
    }
    used <- used + 1
    info <- paste(r, deparse(fo))
    n <- nrow(X)
    p <- ncol(X)
    w <- runif(n)
    b <- rnorm(p)
    B <- matrix(rnorm(3 * p), p)
    Y <- matrix(rnorm(2 * n), n)
    expect_true(close_to(crossprod(D), crossprod(X)), info = paste(info, "gram"))
    expect_true(close_to(crossprod(D, w * D), crossprod(X, w * X)), info = paste(info, "weighted gram"))
    expect_true(close_to(crossprod(sqrt(w) * D), crossprod(sqrt(w) * X)), info = paste(info, "scaled gram"))
    expect_true(close_to(crossprod(D, Y), crossprod(X, Y)), info = paste(info, "xty"))
    expect_true(close_to(crossprod(w * D, Y), crossprod(w * X, Y)), info = paste(info, "scaled xty"))
    expect_true(close_to(D %*% b, X %*% b), info = paste(info, "mult"))
    expect_true(close_to(D %*% B, X %*% B), info = paste(info, "mult matrix"))
    expect_true(close_to((w * D) %*% b, (w * X) %*% b), info = paste(info, "scaled mult"))
    expect_true(close_to(crossprod(D), rows_only(crossprod(D))), info = paste(info, "gram vs rows"))
    expect_true(close_to(D %*% b, rows_only(D %*% b)), info = paste(info, "mult vs rows"))
}
expect_true(used > 50)

# Designs the structured kernels decline: missing factor codes, non-finite
# or overflowing values, non-finite weights or scales. The row kernels then
# reproduce NA, NaN and Inf where the dense computation has them.
d <- data.frame(x = c(1, Inf, 3, 4), f = factor(c("a", "b", NA, "a")), y = 1:4)
p <- design_matrix(y ~ x + f, d[c(1, 4), ])
D <- design_matrix(p, d)
expect_false(XtX:::xtx_struct_ok(D))
D2 <- design_matrix(y ~ x * f, data.frame(x = c(1e200, 2, 3), f = gl(3, 1), y = 1:3))
expect_false(XtX:::xtx_struct_ok(D2))
D3 <- design_matrix(y ~ x * f, data.frame(x = c(1, 2, 3, 4), f = gl(2, 2), y = 1:4))
expect_true(XtX:::xtx_struct_ok(D3))
X3 <- as.matrix(D3)
w <- c(1, NA, 2, 3)
expect_identical(crossprod(D3, w * D3), crossprod(X3, w * X3))
expect_identical(crossprod(D3, w), crossprod(X3, w))
s <- c(1, Inf, 1, 1)
expect_true(same_numbers((s * D3) %*% rep(1, 4), (s * X3) %*% rep(1, 4)))

# the option turns the structured kernels off
expect_false(rows_only(XtX:::xtx_struct_ok(D3)))

# The model frame skips na.omit()'s copy when nothing is missing; results
# stay identical to model.matrix() under every standard na.action, with and
# without missing values, and with a custom na.action.
mm_same <- function(fo, d, ...) {
    a <- capture(function() as.matrix(design_matrix(fo, d, ...)))
    b <- capture(function() model.matrix(fo, d, ...))
    same_outcome(a, b)
}
d0 <- data.frame(y = rnorm(6), x = rnorm(6), f = gl(3, 2), ch = letters[c(1, 2, 1, 2, 1, 2)])
d1 <- d0
d1$x[2] <- NA
d1$f[5] <- NA
d2 <- d0
rownames(d2) <- paste0("r", 1:6)
custom <- function(object, ...) object[-1, , drop = FALSE]
for (naa in list("na.omit", "na.exclude", "na.fail", "na.pass", custom)) {
    old <- options(na.action = naa)
    for (dd in list(d0, d1, d2)) {
        expect_true(mm_same(y ~ x * f + ch, dd), info = paste(deparse(naa)[1], nrow(dd)))
        expect_true(mm_same(~ log(abs(x)) + f, dd), info = paste(deparse(naa)[1], "no response"))
    }
    options(old)
}
d3 <- d1
attr(d3, "na.action") <- "na.fail"
expect_true(mm_same(y ~ x + f, d3))

# Roborev 1271 regressions ----------------------------------------------

# 2. The model frame is evaluated once, with or without missing values, and
#    new levels on rows that na.omit() drops are not an error
count <- 0
tick <- function(x) {
    count <<- count + 1
    x
}
dd <- data.frame(y = rnorm(6), x = c(1, NA, 3, 4, 5, 6))
count <- 0
invisible(design_matrix(y ~ tick(x), dd))
expect_equal(count, 1)
dd$x[2] <- 2
count <- 0
invisible(design_matrix(y ~ tick(x), dd))
expect_equal(count, 1)
dx <- data.frame(y = rnorm(4), x = c(1, NA, 3, 4), f = factor(c("a", "c", "b", "a")))
expect_true(mm_same(y ~ x + f, dx, xlev = list(f = c("a", "b"))))

# 4-5. Row scales are not combined or moved when that would overflow
D45 <- design_matrix(~ 0 + x, data.frame(x = 1e-160))
X45 <- as.matrix(D45)
expect_equal(unname(crossprod(1e160 * D45)), unname(crossprod(1e160 * X45)))
expect_equal(unname(crossprod(1e160 * D45, 1e160)), unname(crossprod(1e160 * X45, 1e160)))
expect_equal(unname(crossprod(1e160 * D45, 1e160 * D45)), unname(crossprod(1e160 * X45)))
expect_equal(unname(drop((1e160 * D45) %*% 1e160)), unname(drop((1e160 * X45) %*% 1e160)))
expect_true(is.finite(crossprod(1e160 * D45)))

# 7. Combined factor levels beyond int range (1300^3 > 2^31): the structured
#    kernels decline instead of overflowing
lv <- as.character(1:1300) # 1300^3 combined levels > 2^31
d7 <- data.frame(
    f1 = factor(c("1", "2", "3"), levels = lv),
    f2 = factor(c("3", "1", "2"), levels = lv),
    f3 = factor(c("2", "3", "1"), levels = lv)
)
cm <- matrix(seq_len(1300) / 1300, ncol = 1)
D7 <- design_matrix(~ f1 * f2 * f3, d7, contrasts.arg = list(f1 = cm, f2 = cm, f3 = cm))
expect_false(XtX:::xtx_struct_ok(D7))
X7 <- as.matrix(D7)
expect_equal(unname(crossprod(D7)), unname(crossprod(X7)))

# Roborev 1272 regressions -------------------------------------------------

# 2. No underflow from moving scales or regrouping products
D2 <- design_matrix(~ 0 + x, data.frame(x = 1e-150))
X2 <- as.matrix(D2)
expect_equal(unname(drop((1e100 * D2) %*% 1e-200)), unname(drop((1e100 * X2) %*% 1e-200)))
expect_true(drop((1e100 * D2) %*% 1e-200) != 0)
D2b <- design_matrix(~ 0 + x, data.frame(x = 1e150))
X2b <- as.matrix(D2b)
expect_equal(unname(crossprod(1e-100 * D2b, 1e-250)), unname(crossprod(1e-100 * X2b, 1e-250)))
expect_true(crossprod(1e-100 * D2b, 1e-250) != 0)

# 3. Tiny numerics times large contrasts: the structured kernels decline,
#    so X'X keeps entries whose squares would underflow if regrouped
d3 <- data.frame(y = rnorm(4), x = c(1, 2, 3, 4) * 1e-200, f = factor(c("a", "b", "a", "b")))
cm3 <- matrix(c(-1e100, 1e100), ncol = 1)
D3 <- design_matrix(y ~ x:f, d3, contrasts.arg = list(f = cm3))
expect_false(XtX:::xtx_struct_ok(D3))
X3 <- as.matrix(D3)
expect_equal(qr(D3)$rank, qr(X3)$rank)

# Factor x factor interactions (design.matrix#fj49): the structured kernels
# take each factor of a pair of terms in turn (selections in place, other
# contrasts by products), with moments by cell of the union of the two
# terms' factors. They agree with the row kernels and with model.matrix(),
# for 2- and 3-way interactions, with and without weights, with empty
# cells and unused levels, and for every kind of contrast.
set.seed(49)
ff_data <- function(n) {
    d <- data.frame(
        y = rnorm(n),
        x = rnorm(n),
        z = runif(n),
        f1 = factor(sample(letters[1:6], n, TRUE), levels = letters[1:7]), # unused level
        f2 = factor(sample(LETTERS[1:4], n, TRUE)),
        f3 = factor(sample(c("u", "v", "w"), n, TRUE)),
        lg = sample(c(TRUE, FALSE), n, TRUE)
    )
    ## empty cells: f1 = "a" never meets f2 = "A", f3 = "u" never meets f2 = "B"
    d$f2[d$f1 == "a" & d$f2 == "A"] <- "C"
    d$f3[d$f3 == "u" & d$f2 == "B"] <- "v"
    d
}
sel_cm <- matrix(c(0, 2, 0, 0, 0, 0, 1, -1), 4, 2) # a selection: two levels in one column
ff_formulas <- list(
    y ~ f1 * f2,
    y ~ f1 * f2 * f3,
    y ~ f1:f2,
    y ~ 0 + f1:f2:f3,
    y ~ f1 * f3 + f2,
    y ~ f1 + f1:f2,
    y ~ x * f1 * f2,
    y ~ x:f1:f2 + f3,
    y ~ poly(x, 2) * f1 * f3,
    y ~ f1 * lg * f3,
    y ~ (f1 + f2 + f3)^2 + z
)
ff_contrasts <- list(
    NULL,
    list(f1 = "contr.sum", f2 = "contr.helmert", f3 = "contr.poly"),
    list(f1 = "contr.SAS", f2 = "contr.sum"),
    list(f2 = sel_cm)
)
for (n in c(30, 400)) {
    d <- ff_data(n)
    w <- runif(n)
    g <- sample(1:5, n, TRUE)
    for (fo in ff_formulas) {
        for (ca in ff_contrasts) {
            info <- paste(n, deparse(fo), paste(names(ca), collapse = ","))
            D <- suppressWarnings(design_matrix(fo, d, contrasts.arg = ca))
            X <- suppressWarnings(model.matrix(fo, d, contrasts.arg = ca))
            expect_true(XtX:::xtx_struct_ok(D), info = info)
            expect_true(close_to(crossprod(D), crossprod(X)), info = paste(info, "gram"))
            expect_true(close_to(crossprod(D), rows_only(crossprod(D))), info = paste(info, "gram vs rows"))
            expect_true(isSymmetric(unname(crossprod(D))), info = paste(info, "symmetric"))
            expect_true(close_to(crossprod(D, w * D), crossprod(X, w * X)), info = paste(info, "weighted"))
            expect_true(
                close_to(crossprod(D, w * D), rows_only(crossprod(D, w * D))),
                info = paste(info, "weighted vs rows")
            )
            expect_true(close_to(crossprod(sqrt(w) * D), crossprod(sqrt(w) * X)), info = paste(info, "scaled"))
            Y <- cbind(d$y, w)
            expect_true(close_to(crossprod(D, Y), crossprod(X, Y)), info = paste(info, "xty"))
            B <- matrix(rnorm(2 * ncol(X)), ncol(X))
            expect_true(close_to(D %*% B, X %*% B), info = paste(info, "mult"))
            expect_true(close_to(design_statistic(D, "sum", by = g), rowsum(X, g)), info = paste(info, "group sums"))
            gs <- XtX:::xtx_p_colsums_groups(w * D, list(XtX:::xtx_c_codes(g, 5L)))[[1L]]
            expect_true(close_to(gs, rowsum(w * X, g)), info = paste(info, "structured group sums"))
            expect_true(close_to(quadratic_diagonal(D, diag(ncol(X))), rowSums(X^2)), info = paste(info, "quad"))
        }
    }
}

# Numeric blocks use their term order directly. Mixed blocks may reuse a
# single moment or need to reorder levels and matrix-valued columns.
set.seed(538)
d <- ff_data(120L)
d$m <- I(matrix(rnorm(240L), 120L))
Y <- cbind(d$y, d$z)
w <- rep(c(-1, 0, 2), 40L)
for (fo in list(~ m * x, ~ f1 * f2 + f1 * f3 + f2 * (m + x))) {
    D <- design_matrix(fo, d)
    A <- model.matrix(fo, d)
    expect_true(XtX:::xtx_struct_ok(D))
    expect_true(close_to(crossprod(D, D * w), crossprod(A, w * A)))
    expect_true(close_to(crossprod(D, w * Y), crossprod(A, w * Y)))
}

# ---- the range of the values of a variable (range_scan() in
# core/structured.c: chunks of 4096 values, four chains): xtx_safe_product()
# against the test value by value, at every position of a chunk and of a
# chain, and xtx_struct_ok() on designs whose variables leave the bounds at
# one row
in_range_ref <- function(x, lo, hi) all(is.finite(x) & abs(x) <= hi & (x == 0 | abs(x) >= lo))
set.seed(77)
for (n in c(0L, 1L, 3L, 4L, 5L, 4095L, 4096L, 4097L, 8191L, 8200L, 12289L)) {
    x <- rnorm(n)
    expect_identical(XtX:::xtx_safe_product(x), in_range_ref(x, 1e-100, 1e100), info = paste("n =", n))
    if (n == 0L) {
        next
    }
    for (pos in unique(pmin(n, c(1L, 2L, 3L, 4L, 4095L, 4096L, 4097L, n - 1L, n)))) {
        if (pos < 1L) {
            next
        }
        for (bad in c(Inf, -Inf, NaN, NA, 1e101, -1e101, 1e-101, -1e-101, 0)) {
            xb <- x
            xb[pos] <- bad
            expect_identical(
                XtX:::xtx_safe_product(xb),
                in_range_ref(xb, 1e-100, 1e100),
                info = paste("n =", n, "pos =", pos, "value =", bad)
            )
        }
    }
}
expect_true(XtX:::xtx_safe_product(numeric(5)))
# (not the limits 1e-100 and 1e100 themselves: R reads them with another last
# bit than the C compiler where long double is a double, as on Apple silicon)
expect_true(XtX:::xtx_safe_product(c(0, 1.01e-100, -0.99e100)))
n <- 9000L
ds <- data.frame(y = rnorm(n), x = rnorm(n), z = rnorm(n))
expect_true(XtX:::xtx_struct_ok(design_matrix(y ~ x + z, ds)))
for (pos in c(1L, 4096L, 4097L, 8999L, 9000L)) {
    for (bad in c(Inf, -Inf, 1e60, 1e-60)) {
        db <- ds
        db$z[pos] <- bad
        expect_false(XtX:::xtx_struct_ok(design_matrix(y ~ x + z, db)), info = paste("pos =", pos, "value =", bad))
    }
}
ds$z[17L] <- 0
expect_true(XtX:::xtx_struct_ok(design_matrix(y ~ x + z, ds)))

# xtx_struct_ok() scans a variable once however many terms use it (the
# treatment of an interaction model, say): the range found for one term
# still enters the bound of every later term that uses the variable, and a
# missing or out-of-range code of a shared factor still declines the design.
set.seed(78)
n <- 50L
ds <- data.frame(y = rnorm(n), x = rnorm(n), z = rnorm(n), f = gl(5, 10))
fs <- y ~ x * f + x:z + x:z:f + z
expect_true(XtX:::xtx_struct_ok(design_matrix(fs, ds)))
# alone within the bounds, but not their product in x:z and x:z:f
db <- ds
db$x[7L] <- 1e30
db$z[9L] <- 1e30
expect_true(XtX:::xtx_struct_ok(design_matrix(y ~ x + z, db)))
expect_false(XtX:::xtx_struct_ok(design_matrix(fs, db)))
expect_false(XtX:::xtx_struct_ok(design_matrix(y ~ x + z + x:z, db)))
# a bad value of the shared variable, at the first or last row, and a
# missing code of the shared factor, through a design reused on new data
# (which keeps every row: a model frame from a formula drops NaN and NA)
p <- design_matrix(fs, ds)
for (pos in c(1L, n)) {
    for (bad in c(Inf, NaN, NA, 1e60)) {
        db <- ds
        db$x[pos] <- bad
        expect_false(XtX:::xtx_struct_ok(design_matrix(p, db)), info = paste("x: pos =", pos, "value =", bad))
    }
}
db <- ds
db$f[c(3L, n)] <- NA
expect_false(XtX:::xtx_struct_ok(design_matrix(p, db)))
# the structured products agree with the dense ones on such a design
D <- design_matrix(fs, ds)
X <- as.matrix(D)
b <- rnorm(ncol(X))
expect_true(close_to(D %*% b, X %*% b))
expect_true(close_to(design_statistic(D, "sum", by = ds$f), rowsum(X, ds$f)))

# The scan of a numeric variable (range_scan() in src/structured.c, with
# SSE2 vectors of two values in four chains, then scalar chains for the
# rest of each chunk of 4096): the smallest non-zero and the largest
# absolute value (1 for either when there is none), and the signed range.
# The scan stores no bounds for nonfinite inputs. The first structured operation scans the design. Checked
# against R at every position of a vector, a chain and a chunk.
scan_ref <- function(x) {
    if (!all(is.finite(x))) {
        return(numeric(0))
    }
    a <- abs(x)
    nz <- a[a > 0]
    c(if (length(nz)) min(nz) else 1, if (any(a > 0)) max(a) else 1, range(x))
}
# (rows with NA or NaN leave the model frame, so values are given by
# within() on a design of as many rows)
cached_scans <- function(D) .Call(XtX:::C_xtx_struct_scans, D)
scan_of <- function(vals) {
    D <- within(design_matrix(~x, data.frame(x = as.numeric(seq_along(vals)))), x <- vals)
    XtX:::xtx_struct_ok(D)
    cached_scans(D)[[1L]]
}
set.seed(78)
for (n in c(1L, 2L, 7L, 8L, 9L, 15L, 16L, 17L, 4095L, 4096L, 4097L, 4103L, 8200L)) {
    x <- rnorm(n) * 10^runif(n, -5, 5)
    expect_identical(scan_of(x), scan_ref(x), info = paste("n =", n))
    for (pos in unique(pmin(n, c(1L, 2L, 3L, 8L, 9L, 4096L, 4097L, n)))) {
        for (v in c(0, -0, 5e-324, -1e-310, 1e300, -1e300, Inf, -Inf, NaN, NA)) {
            xb <- x
            xb[pos] <- v
            expect_identical(scan_of(xb), scan_ref(xb), info = paste("n =", n, "pos =", pos, "value =", v))
        }
    }
}
expect_identical(scan_of(numeric(20)), c(1, 1, 0, 0))
expect_identical(scan_of(rep(-3, 20)), c(3, 3, -3, -3))
expect_identical(scan_of(rep(c(-3, 3), 10)), c(3, 3, -3, 3))
expect_identical(scan_of(c(numeric(19), -3e-200)), c(3e-200, 3e-200, -3e-200, 0))
# design_matrix() does not scan a design: its first structured operation does
D <- design_matrix(~x, data.frame(x = c(numeric(19), -3e-200)))
expect_identical(cached_scans(D), list(NULL))
invisible(crossprod(D))
expect_identical(cached_scans(D)[[1L]], c(3e-200, 3e-200, -3e-200, 0))
invisible(XtX:::xtx_struct_ok(D))
expect_identical(cached_scans(D)[[1L]], c(3e-200, 3e-200, -3e-200, 0))
# Neither a restored frame nor its public cache can vouch for its range.
restored <- unserialize(serialize(D, NULL))
restored$cache$struct_ok <- TRUE
expect_true(is.null(cached_scans(restored)))
expect_false(XtX:::xtx_struct_ok(restored))
expect_true(is.null(cached_scans(restored)))
old_setup <- append(D$setup, list(rhs_response = -1L), after = 6L)
expect_error(.Call(XtX:::C_xtx_seal_layout, old_setup), "Obsolete XtX design format")

# An immutable schema is compiled on demand and reused with fresh rows.
# Binding must not retain an unused response or the model-frame attributes.
layout_bytes <- function(x) .Call(XtX:::C_xtx_layout_bytes, x)
ds <- data.frame(y = 21:26, x = c(0, 1, 2, 3, 4, 5), f = gl(3, 2))
typed <- design_matrix(y ~ x * f, ds)
expect_identical(layout_bytes(typed), 0)
expect_identical(as.matrix(typed), model.matrix(y ~ x * f, ds))
expect_true(layout_bytes(typed) > 0)
replaced <- design_replace(typed, list(x = -ds$x))
expect_identical(.subset2(replaced, "setup"), .subset2(typed, "setup"))
expect_identical(as.matrix(replaced), model.matrix(y ~ x * f, transform(ds, x = -x)))
expect_identical(as.matrix(typed), model.matrix(y ~ x * f, ds))
reloaded <- unserialize(serialize(typed, NULL))
expect_identical(layout_bytes(reloaded), 0)
expect_identical(as.matrix(reloaded), model.matrix(y ~ x * f, ds))
expect_identical(layout_bytes(reloaded), layout_bytes(typed))
captured <- XtX:::xtx_own_design(typed)$design
expect_identical(dim(captured$vars[[1L]]), c(nrow(ds), 0L))
expect_null(attributes(captured$vars))
expect_equal(unname(crossprod(captured)), unname(crossprod(model.matrix(y ~ x * f, ds))))

# A failed first compilation never becomes the cached template.
local({
    invalid <- unclass(typed)
    setup <- typed$setup
    setup$assign[1L] <- 1L
    invalid$setup <- .Call(XtX:::C_xtx_seal_layout, setup)
    for (attempt in 1:2) {
        expect_error(.Call(XtX:::C_xtx_fill, invalid, NULL, 1L), "terms of its columns")
        expect_identical(layout_bytes(invalid), 0)
    }
})

# Even a custom contrast returning a compact map does not retain a
# reference to a caller's buffer.
local({
    old <- options(xtx.implicit_contrasts = FALSE)
    on.exit(options(old))
    frame <- data.frame(f = gl(3L, 2L))
    map <- structure(c(-1L, 0L, 1L), class = "xtx_cmap", ncol = 2L,
                     colnames = c("2", "3"), levels = levels(frame$f))
    contrasts <- function(x, contrasts) map
    setup <- .Call(XtX:::C_xtx_setup, terms(~ f), frame, environment())
    expect_identical(setup$contr1[[1L]], map)
    expect_false(.Call(XtX:::C_xtx_same_storage, list(map), setup$contr1))
})

# Deliberately mutate private metadata by reference. A changed frame can
# match the edited width and still be too short for the template.
if (requireNamespace("data.table", quietly = TRUE)) local({
    old <- options(xtx.implicit_contrasts = TRUE)
    on.exit(options(old))
    fill <- function(x) .Call(XtX:::C_xtx_fill, x, NULL, 1L)
    frame <- data.frame(x = 1:6, f = gl(3L, 2L))
    frame$m <- matrix(1:12, 6L)
    a <- design_matrix(~ x + m, frame)
    invisible(fill(a))
    widths <- XtX:::xtx_layout(a)$columns
    holder <- structure(list(v = widths), class = "data.frame", row.names = 1:2)
    data.table::set(holder, i = 2L, j = "v", value = 1L)
    a$vars <- list(frame$x, frame$m[, 1L])
    expect_error(fill(a), "compiled variable dimensions")
    expect_error(.Call(XtX:::C_xtx_struct_info, a), "compiled variable dimensions")

    b <- design_matrix(~ f, frame)
    invisible(fill(b))
    data.table::setattr(XtX:::xtx_layout(b)$contr1[[1L]], "ncol", 1L)
    expect_error(fill(b), "contrast")

    c <- design_matrix(~ f, frame, contrasts.arg = list(f = "contr.sum"))
    invisible(fill(c))
    m <- XtX:::xtx_layout(c)$contr1[[1L]]
    data.table::setattr(m, "dimnames", NULL)
    data.table::setattr(m, "dim", rev(dim(m)))
    expect_error(fill(c), "contrast")
})

# The intercept and f each contribute one cell, m and m:f each
# contribute two. Structural queries do not validate individual values.
local({
    frame <- data.frame(f = gl(3L, 2L))
    frame$m <- matrix(1:12, 6L)
    x <- design_matrix(~ m * f, frame)
    expect_true(XtX:::kernel_ok(x))
    expect_true(layout_bytes(x) > 0)
    expect_identical(.Call(XtX:::C_xtx_struct_info, x), 6)
    expect_identical(cached_scans(x), list(NULL, NULL))
    expect_identical(.Call(XtX:::C_xtx_struct_info, x[integer(), ]), 6)
})

# Keep the owned vector scan when a neighbouring matrix is borrowed.
dm <- data.frame(x = c(1, -2, 0, 3))
dm$m <- matrix(c(1, 4, 2, 3, 5, 8, 7, 6), 4)
mixed <- design_matrix(~ x + m, dm)
expect_true(XtX:::xtx_struct_ok(mixed))
expect_identical(cached_scans(mixed), list(c(1, 3, -2, 3), NULL))
owned <- XtX:::xtx_own_design(mixed)$design
expect_identical(cached_scans(owned), list(c(1, 3, -2, 3), c(1, 8, 1, 8)))
expect_identical(cached_scans(mixed), list(c(1, 3, -2, 3), NULL))

# Above the bound on the tables of X'X, products with vectors, sums and
# diagonals keep the tables of each term: two factors with many levels
set.seed(9)
n <- 3000L
dl <- data.frame(x = rnorm(n), f = factor(sample(60L, n, TRUE)), g = factor(sample(50L, n, TRUE)))
old_cap <- XtX:::the$table_cap
cap <- XtX:::the
cap$table_cap <- 1000
D <- design_matrix(~ x + f + g, dl)
X <- unname(as.matrix(D))
expect_false(XtX:::xtx_struct_ok(D))
expect_true(XtX:::xtx_struct_ok(D, sums = TRUE))
# Binding a row program needs safe individual terms. It cannot upgrade
# a sums-only verdict to permission to build every pair table.
bound <- XtX:::xtx_own_design(D)$design
expect_true(XtX:::xtx_row_layout_ok(bound))
expect_false(XtX:::xtx_struct_ok(bound))
expect_identical(cached_scans(bound), cached_scans(D))
score <- design_prepare(function(X, y) list(score = crossprod(X, y)), D, coefficients = NULL, rows = "y")
expect_equal(score(y = dl$x)$score, drop(crossprod(X, dl$x)))
expect_false(XtX:::xtx_struct_ok(design_matrix(~ f:g, dl), sums = TRUE))
expect_false(XtX:::xtx_struct_ok(design_matrix(~ x + f, dl, contrasts.arg = list(f = "contr.sum")), sums = TRUE))
expect_equal(unname(crossprod(D, dl$x)), crossprod(X, dl$x))
expect_equal(unname(colSums(D)), colSums(X))
expect_equal(unname(gram_diagonal(D)), colSums(X^2))
expect_equal(unname(crossprod(D)), crossprod(X))
expect_equal(quadratic_diagonal(D, diag(ncol(X))), rowSums(X^2))
# (one factor: its indicators need no matrix of contrasts)
cap$table_cap <- 300
expect_true(XtX:::xtx_struct_ok(design_matrix(~ x + f, dl)))
cap$table_cap <- old_cap

# an interaction of as many variables as the core takes in a term, and more
for (k in 31:33) {
    dk <- as.data.frame(matrix(rnorm(20 * k, 1, 0.1), 20))
    fk <- as.formula(paste("~", paste(names(dk), collapse = ":")))
    expect_equal(unname(crossprod(design_matrix(fk, dk))), unname(crossprod(model.matrix(fk, dk))), info = paste(k, "variables"))
}
