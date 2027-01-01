if (!at_home()) { exit_file("at home only: not run on CRAN") }
# A design is read and checked in one place of the C code (xtx_read_design()):
# a list that is not a valid design is an error in every kernel.
ns <- asNamespace("XtX")
n <- 12L
set.seed(1)
d <- data.frame(x = rnorm(n), f = factor(rep(c("a", "b", "c"), 4)), g = factor(rep(1:2, 6)), i = 1:n)
d$m <- matrix(rnorm(2 * n), n)
D <- design_matrix(~ x * f + m + i + C(g, contr.sum), d)
p <- ncol(D)
w <- runif(n)
V <- diag(p)
codes <- rep(1:2, 6)
plan <- .Call(ns$C_xtx_gop_plan, D, p, 0L)

## The reducer always produces exactly one block without a grouping.
score <- function(g, G, cols = NULL) .Call(ns$C_xtx_jac_crossprod, D, cols, matrix(w), g, G, NULL, 1L)
expect_identical(score(NULL, 0L), score(NULL, 1L))
expect_error(score(codes, NA_integer_), "width")
expect_error(score(replace(codes, 1L, 0L), 2L), "group code")
expect_error(.Call(ns$C_xtx_jac_crossprod, D, NULL, cbind(w, w), codes, .Machine$integer.max, NULL, 1L), "width")
expect_error(score(NULL, 1L, c(1L, NA_integer_)), "out of range")
expect_error(score(NULL, 1L, p + 1L), "out of range")
expect_error(score(NULL, 1L, 0L), "out of range")
expect_identical(dim(score(codes, 2L, integer())), c(0L, 2L))

## Sparse weights can gather physical design rows, including repeats.
gather <- function(rows) .Call(ns$C_xtx_jac_crossprod, D, NULL, NULL, NULL, 1L, rows, 1L)
expect_error(gather(1.5), "integer row")
for (i in c(-1L, NA_integer_, n)) expect_error(gather(i), "row index")
expect_identical(gather(integer()), matrix(0, p, 1L))

kernels <- list(
    fill = function(x) .Call(ns$C_xtx_fill, x, NULL, 1L),
    fill_columns = function(x) .Call(ns$C_xtx_fill, x, seq_len(p), 1L),
    struct_ok = function(x) .Call(ns$C_xtx_struct_ok, x, 1e6, NULL),
    struct_info = function(x) .Call(ns$C_xtx_struct_info, x),
    min_nonzero = function(x) .Call(ns$C_xtx_min_nonzero, x),
    xty = function(x) .Call(ns$C_xtx_contract_xty, x, w, 1L),
    mult = function(x) .Call(ns$C_xtx_contract_mult, x, V, 1L),
    quad = function(x) .Call(ns$C_xtx_contract_quad, x, V, 1e6, 1L),
    quad_sparse = function(x) .Call(ns$C_xtx_contract_quad_sparse, x),
    grouped = function(x) .Call(ns$C_xtx_jac_crossprod, x, NULL, NULL, codes, 2L, NULL, 1L),
    gop_plan = function(x) .Call(ns$C_xtx_gop_plan, x, p, 2L),
    row_groups = function(x) .Call(ns$C_xtx_row_groups, list(design = x)),
    patterns = function(x) .Call(ns$C_xtx_c_patterns_add, .Call(ns$C_xtx_c_patterns_new), x, list(), list(), 100L, NULL, NULL),
    jac_mult = function(x) .Call(ns$C_xtx_jac_mult, x, V, NULL, 1L),
    jac_crossprod = function(x) .Call(ns$C_xtx_jac_crossprod, x, NULL, matrix(w), NULL, 1L, NULL, 1L),
    jac_gram_diag = function(x) .Call(ns$C_xtx_jac_gram_diag, x, NULL, w, 1L),
    gram = function(x) .Call(ns$C_xtx_jac_gram_sel, x, NULL, NULL, NULL, w, NULL, 1L, 1L),
    cross = function(x) .Call(ns$C_xtx_jac_gram_sel, D, x, NULL, NULL, w, NULL, 1L, 1L),
    jac_gram_mult = function(x) .Call(ns$C_xtx_jac_gram_mult, x, w, V, 1L),
    jac_sparse = function(x) .Call(ns$C_xtx_jac_sparse, x, 1L),
    jac_dense = function(x) .Call(ns$C_xtx_jac_dense, x, 1L),
    jac_entries = function(x) .Call(ns$C_xtx_jac_entries_mean, x, 5L),
    jac_finite = function(x) .Call(ns$C_xtx_jac_finite, x, 1L),
    jac_quad = function(x) .Call(ns$C_xtx_jac_quad, x, NULL, V, NULL, 1L),
    gram_sel = function(x) .Call(ns$C_xtx_jac_gram_sel, x, NULL, 1:2, 2:3, w, NULL, 1L, 1L),
    gram_sel2 = function(x) .Call(ns$C_xtx_jac_gram_sel, D, x, 1:2, 2:3, w, NULL, 1L, 1L)
)
X <- replace(unclass(D), c("vars", "setup"), list(D$vars, D$setup))
with_setup <- function(...) {
    s <- X$setup
    new <- list(...)
    s[names(new)] <- new
    replace(X, "setup", list(s))
}
with_var <- function(j, v) replace(X, "vars", list(replace(unclass(X$vars), j, list(v))))
s <- X$setup
at <- function(v) match(v, names(X$vars))
bad <- list(
    `not a list` = 1, null = NULL, matrix = as.matrix(D), `no set-up` = X[-1L], `empty set-up` = replace(X, "setup", list(list())),
    `short set-up` = replace(X, "setup", list(s[-1L])),
    `double terms` = with_setup(schema = within(s$schema, slot <- slot + 0)),
    `other terms` = with_setup(schema = within(s$schema, selector <- selector + 5L)),
    `missing term` = with_setup(schema = within(s$schema, slot[2L] <- NA_integer_)),
    `fewer terms` = with_setup(schema = within(s$schema, offset <- offset[-1L])),
    `invalid offsets` = with_setup(schema = within(s$schema, offset[2L] <- -1L)),
    `more terms` = with_setup(nterms = 1000L),
    `missing number` = with_setup(nterms = NA_integer_), `more variables` = with_setup(nVar = 1000L),
    `wide variable` = with_setup(columns = s$columns + 1L), `more columns` = with_setup(count = s$count + 1L),
    `column names` = with_setup(xnames = s$xnames[-1L]), `assign` = with_setup(assign = s$assign[-1L]),
    `another term` = with_setup(assign = replace(s$assign, 2L, 0L)), `two terms swapped` = with_setup(assign = rev(s$assign)),
    `no contrasts` = with_setup(contr1 = list(), contr2 = list()),
    `null contrasts` = with_setup(contr1 = vector("list", length(s$contr1)), contr2 = vector("list", length(s$contr2))),
    `text contrasts` = with_setup(contr1 = rep(list("a"), length(s$contr1)), contr2 = rep(list("a"), length(s$contr2))),
    `map out of its columns` = with_setup(contr1 = lapply(s$contr1, function(m) if (inherits(m, "xtx_cmap")) m + 9L else m)),
    `no variables` = replace(X, "vars", list(list())), `fewer variables` = replace(X, "vars", list(X$vars[1:2])),
    `short number` = with_var(at("x"), d$x[-1L]), `short factor` = with_var(at("f"), d$f[-1L]), `text` = with_var(at("x"), as.character(d$x)),
    `number for a factor` = with_var(at("f"), d$x), `vector for a matrix` = with_var(at("m"), d$x), `null variable` = with_var(at("i"), NULL),
    `number without columns` = with_var(at("x"), matrix(0, n, 0L)), `integer without columns` = with_var(at("i"), matrix(0L, n, 0L)),
    `factor without columns` = with_var(at("f"), matrix(0L, n, 0L)), `logical without columns` = with_var(at("f"), matrix(NA, n, 0L))
)
expect_true(all(c("xnames", "assign", "contr1", "contr2", "nVar", "nterms", "count", "columns", "schema") %in% names(s)))
# (NULL: a matrix without terms, or the same design again; patterns of a matrix)
## (the rows are compared by their codes, whatever column a map gives them)
allowed <- list(
    gop_plan = "null", cross = "null", gram_sel2 = "null", jac_gram_diag = "matrix",
    patterns = c("matrix", "map out of its columns"),
    row_groups = "map out of its columns"
)
for (k in names(kernels)) {
    expect_silent(kernels[[k]](D), info = k)
    for (b in setdiff(names(bad), allowed[[k]])) expect_error(kernels[[k]](bad[[b]]), info = paste(k, b))
}

# two designs with their scales
E <- design_matrix(D, transform(d, x = x + 1))
J <- w * D - E
expect_equal(.Call(ns$C_xtx_jac_mult, J, V, NULL, 1L), unname(as.matrix(J)))
other <- function(...) replace(unclass(J), names(list(...)), list(...))
small <- design_matrix(~x, d)
for (x in list(other(scale = w[-1L]), other(scale = 1L), other(scale2 = w[-1L]), other(scale2 = "a"), other(design2 = small),
               other(design2 = D[-1L, ]), other(design = 1), other(design2 = 1))) {
    for (k in c("jac_mult", "jac_dense", "jac_finite", "gram_sel")) expect_error(kernels[[k]](x), info = k)
}
for (x in list(other(scale = w[-1L]), other(design2 = D[-1L, ]))) expect_error(.Call(ns$C_xtx_row_groups, x))

# columns outside the design
expect_error(.Call(ns$C_xtx_jac_gram_sel, D, NULL, p + 1L, NULL, NULL, NULL, 1L, 1L), "out of range")
expect_error(.Call(ns$C_xtx_jac_quad, D, p + 1L, matrix(1), NULL, 1L), "out of range")
expect_error(.Call(ns$C_xtx_fill, D, c(1L, p + 1L), 1L), "out of bounds")
expect_error(.Call(ns$C_xtx_fill, D, 0L, 1L), "out of bounds")

# Every grouping must match the design, including the last of several.
expect_equal(t(kernels$grouped(D)), unname(rowsum(as.matrix(D), codes)))
g <- design_groups(D, codes)
expect_error(design_statistic(D, by = list(g, g), weights = w[-1L]), "one value per row")
for (invalid in c(0L, 3L, NA_integer_)) {
    other <- g
    other$codes <- replace(codes, n, invalid)
    expect_error(design_statistic(D, by = list(g, other)), "within 1..G")
}
# one column reads only its term: a wrong `assign` is an error there too, and no address outside the design
for (j in seq_len(p)) {
    wrong <- with_setup(assign = replace(s$assign, j, (s$assign[j] + 1L) %% 3L))
    expect_error(.Call(ns$C_xtx_fill, wrong, j, 1L), "not valid|the terms of its columns", info = j)
}
X1 <- as.matrix(D)
attributes(X1) <- list(dim = dim(X1))
for (cols in list(1L, p, c(3L, 3L, 1L), p:1, c(p, 2L, 7L), integer())) {
    expect_identical(.Call(ns$C_xtx_fill, D, cols, 1L), X1[, cols, drop = FALSE])
}

# Matrix slots keep both dimensions and their column order on a row
# gather. The new frame owns the result, including repeated or empty rows.
local({
    source <- ns$xtx_vars(D)$m
    for (rows in list(c(8L, 1L, 8L), 2L, integer())) {
        gathered <- D[rows, ]
        owner <- ns$xtx_frame_owner(gathered)
        expect_true(.Call(ns$C_xtx_same_storage, owner, owner))
        expect_false(.Call(ns$C_xtx_same_storage, owner, ns$xtx_frame_owner(D)))
        expect_identical(ns$xtx_vars(gathered)$m, source[rows, , drop = FALSE])
        expect_identical(as.vector(as.matrix(gathered)), as.vector(X1[rows, , drop = FALSE]))
        for (k in 0:2) {
            m <- source[, seq_len(k), drop = FALSE]
            rownames(m) <- letters[seq_len(nrow(m))]
            expect_identical(ns$xtx_var_rows(m, rows), m[rows, , drop = FALSE])
        }
    }
})

# integers are read as they are, and a missing one is NA
local({
    e <- data.frame(f = gl(3, 5))
    e$k <- matrix(c(1:29, NA), 15L)
    op <- options(na.action = "na.pass")
    on.exit(options(op))
    for (fo in list(~ k, ~ k:f, ~ f * k)) {
        K <- design_matrix(fo, e)
        want <- model.matrix(fo, model.frame(fo, e))
        expect_identical(as.matrix(K), want)
        for (j in seq_len(ncol(K))) expect_identical(as.vector(.Call(ns$C_xtx_fill, K, j, 1L)), as.vector(want[, j]))
    }
})

# more columns than the block between two checks for an interrupt
local({
    e <- data.frame(f = factor(c(1:3000, 1:50)), g = gl(2, 1525), x = 1:3050 / 7)
    for (fo in list(~ f, ~ g:f + x, ~ f:x)) expect_identical(as.matrix(design_matrix(fo, e)), model.matrix(fo, e))
})

# one column of a matrix of integers does not convert the others (160 MB)
local({
    K <- design_matrix(~ 0 + k, list(k = matrix(1:2e7L, 1e5L)))
    before <- gc(reset = TRUE)[2L, 2L]
    out <- .Call(ns$C_xtx_fill, K, 7L, 1L)
    after <- gc()
    expect_true(after[2L, ncol(after)] - before < 20)
    expect_identical(out[, 1L], 6e5 + 1:1e5)
})
