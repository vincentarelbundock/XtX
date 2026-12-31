## What design_fuse() refuses. Behind most of these errors is a result that
## would be wrong without a word: sums over the rows that remain, the product
## of another design, an unweighted product, a mean that ignores `trim`.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
source("helpers.R")
library(XtX)

set.seed(4)
n <- 400L
d <- data.frame(
    y = rnorm(n), f = sample(letters[1:3], n, TRUE), i = sample(1:3, n, TRUE),
    g = sample(c("u", "v"), n, TRUE), w = runif(n)
)
d$yn <- replace(d$y, 1:20, NA)
d$yi <- replace(d$y, 5L, Inf)
d$gn <- replace(d$g, 1:20, NA)
con <- test_con()
DBI::dbWriteTable(con, "d", d)
R <- design_matrix(y ~ f + i, con, table = "d")
other <- design_matrix(y ~ i, con, table = "d")
D <- design_matrix(y ~ f + i, d)
X <- as.matrix(D)
y <- with(R, y)
b <- c(1, -1, 0.5, 2)

## compress = TRUE: the products that it takes, then what it does not
expect_equal(design_fuse({ crossprod(R, y - R %*% b) }, compress = TRUE), crossprod(X, d$y - X %*% b), check.attributes = FALSE)
expect_equal(design_fuse({ mean(y, trim = 0) }, compress = TRUE), mean(d$y))
refused <- list(
    "missing row operands" = quote(crossprod(R, "yn")),
    "non-finite cell moments" = quote(crossprod(R, "yi")),
    "multiple designs" = quote(list(crossprod(R), crossprod(other))),
    "a pre-scaled or joined design" = quote(crossprod(scaled)),
    "missing cluster keys" = quote(crossprod(missing_keys, y * R)),
    "individual row outputs" = quote(R %*% b),
    "mean" = quote(mean(y, trim = 0.2)),
    "exp" = quote(sum(exp(y))),
    "/" = quote(crossprod(R, y / 0)),
    "this power" = quote(sum(y^40)),
    "a block without a remote design" = quote(crossprod(D))
)
scaled <- "w" * R
missing_keys <- design_groups(R, "gn")
for (what in names(refused)) {
    block <- call("{", refused[[what]])
    expect_error(eval(bquote(design_fuse(.(block), compress = TRUE))), paste("cannot compress", what), fixed = TRUE, info = what)
}
old <- options(xtx.remote_compress_max = 4)
expect_error(design_fuse({ crossprod(R) }, compress = TRUE), "more cells than xtx.remote_compress_max")
options(old)

## a block in a block, a result of one as an operand of the next, and a block
## after an error
expect_error(design_fuse({ design_fuse({ crossprod(D) }) }), "outside design_fuse")
kept <- NULL
expect_error(design_fuse({ kept <<- crossprod(D); 1 }), "simple local assignments")
expect_null(kept)
kept <- design_fuse({ crossprod(D) })
expect_equal(design_fuse({ kept + crossprod(D) }), 2 * crossprod(D))
expect_equal(design_fuse({ crossprod(D) }), crossprod(X), check.attributes = FALSE)

## integers overflow in a block as they do in R: NA with a warning
top <- rep(.Machine$integer.max, n)
over <- function(X) design_fuse({
    eta <- X %*% b
    e <- exp(eta)
    r <- (e < 1e6) + top
    list(crossprod(X, e * X), crossprod(X, e * r))
})
expect_warning(got <- over(D), "integer overflow")
expect_true(all(is.na(got[[2L]])))
test_con_done(con)

## two linear predictors with different coefficients in one block: the
## compiled tiles hold one, so the block is computed otherwise
n2 <- 4000
d2 <- data.frame(x = rnorm(n2), z = rnorm(n2))
D2 <- design_matrix(~ x + z, d2)
X2 <- unname(as.matrix(D2))
v <- rnorm(n2)
got <- design_fuse({
    e1 <- D2 %*% c(0.1, 0.2, 0.3)
    e2 <- D2 %*% c(0, 1, -1)
    w <- exp(e1) * exp(e2)
    r <- v - e2
    list(gram = crossprod(D2, w * D2), rhs = crossprod(D2, w * r))
})
e1 <- drop(X2 %*% c(0.1, 0.2, 0.3))
e2 <- drop(X2 %*% c(0, 1, -1))
expect_equal(unname(got$gram), crossprod(X2, exp(e1 + e2) * X2), info = "two linear predictors: gram")
expect_equal(unname(got$rhs), crossprod(X2, exp(e1 + e2) * (v - e2)), info = "two linear predictors: rhs")
