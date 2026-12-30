## Values kept on a design or a factorization belong to the data they were
## computed from: a design whose variables were changed since, and a second
## response, are computed again. (Each of the four checks that see to this
## can be removed from the code without any other test noticing.)
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

set.seed(11)
n <- 400
d <- data.frame(y = rnorm(n), y2 = rnorm(n), x = rnorm(n, 5), z = rnorm(n), f = factor(sample(letters[1:4], n, TRUE)))
new <- d$x^2

## the kept state of a design, after its variables are edited in place
edited <- function(D) {
    D$vars$x[] <- new
    D
}
## a design changed by within()
D <- design_matrix(y ~ x * f + z, d)
b <- seq_len(ncol(D))
invisible(within(D, z <- 0) %*% b)
Dn <- edited(D)
ref <- model.matrix(~ x * f + z, transform(d, x = new, z = 0))
expect_equal(drop(unname(as.matrix(within(Dn, z <- 0) %*% b))), unname(drop(ref %*% b)), info = "within() after an edit")

## the centering of qr() (a column whose mean is large)
d$x <- d$x + 1e5
D <- design_matrix(y ~ x + z, d)
invisible(qr(D))
D$vars$x <- D$vars$x + d$z
ref <- model.matrix(y ~ x + z, transform(d, x = x + z))
expect_equal(abs(diag(qr.R(qr(D)))), abs(diag(qr.R(qr(ref)))), info = "qr() after an edit", check.attributes = FALSE)
d$x <- d$x - 1e5

## qr(x, y = ) keeps X'y for that y only
con <- test_con()
DBI::dbWriteTable(con, "d", d)
q <- qr(design_matrix(y ~ x + z + f, con, table = "d"), y = "y")
M <- model.matrix(y ~ x + z + f, d)
expect_equal(as.vector(qr.coef(q, "y")), unname(qr.coef(qr(M), d$y)), info = "the response of qr()")
expect_equal(as.vector(qr.coef(q, "y2")), unname(qr.coef(qr(M), d$y2)), info = "another response")

## design_fuse() keeps the lookup of one result by one grouping: another
## grouping with as many groups is another lookup
d$g <- sample(1:4, n, TRUE)
d$h <- sample(1:4, n, TRUE)
DBI::dbWriteTable(con, "groups", d)
R <- design_matrix(y ~ x, con, table = "groups")
got <- design_fuse({
    g <- design_groups(R, "g")
    h <- design_groups(R, "h")
    s <- design_statistic(R, "mean", by = g)
    list(crossprod(R, g %*% s), crossprod(R, h %*% s))
})
M <- model.matrix(y ~ x, d)
s <- rowsum(M, d$g) / as.vector(table(d$g))
expect_equal(unname(got[[1L]]), unname(crossprod(M, s[d$g, ])), info = "lookup by the first grouping")
expect_equal(unname(got[[2L]]), unname(crossprod(M, s[d$h, ])), info = "lookup by the second grouping")

## a remote design takes options("contrasts") when it is made, not when it
## is first used
R <- design_matrix(y ~ f, con, table = "groups")
old <- options(contrasts = c("contr.sum", "contr.poly"))
got <- crossprod(R)
options(old)
expect_equal(unname(got), unname(crossprod(model.matrix(y ~ f, d))), info = "contrasts of a remote design", check.attributes = FALSE)
test_con_done(con)

## the design that within() returns can be built again on new data, also
## when it was itself built from another design
D <- design_matrix(design_matrix(y ~ x + z, d), d)
expect_equal(
    as.vector(as.matrix(design_matrix(within(D, x <- 0), d[1:3, ]))),
    as.vector(model.matrix(y ~ x + z, d[1:3, ])), info = "new data for a design from within()"
)
