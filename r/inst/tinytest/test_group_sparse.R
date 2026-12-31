if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
df <- data.frame(g = c(1, 1, 2, 2, 2, 3), h = c("z", "x", "y", "x", "y", "z"),
                 w = c(-1, 2, 3, 4, 5, 6), x = 1:6)
products <- function(g, h, w, X, which = "both") {
    switch(which,
        gram = design_fuse({
            N <- crossprod(g, w * h)
            crossprod(N, N / crossprod(g, w))
        }),
        rhs = design_fuse({
            N <- crossprod(g, w * h)
            crossprod(N, crossprod(g, w * X) / crossprod(g, w))
        }),
        scale = design_fuse({ crossprod(g, w * h) / crossprod(g, w) }),
        collect = design_fuse({
            design_compute(list(N = crossprod(g, w * h), d = crossprod(g, w), b = crossprod(g, w * X)))
        }),
        both = design_fuse({
            N <- crossprod(g, w * h)
            d <- crossprod(g, w)
            b <- crossprod(g, w * X)
            list(S = crossprod(N, N / d), B = crossprod(N, b / d))
        })
    )
}
D <- design_matrix(~ x, df)
g <- design_groups(D, df$g)
h <- design_groups(D, df["h"])
N <- crossprod(g, df$w * h)
d <- crossprod(g, df$w)[, 1L]
b <- crossprod(g, df$w * D)
ref <- list(S = Matrix::crossprod(N, Matrix::Diagonal(x = 1 / d) %*% N), B = Matrix::crossprod(N, b / d))
expect_equal(products(g, h, df$w, D), ref)
expect_equal(products(g, h, df$w, D, "scale"), Matrix::Diagonal(x = 1 / d) %*% N)
w0 <- df$w
w0[2] <- 1
expect_error(products(g, h, w0, D, "gram"), "finite and nonzero")

if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "t", df)
D <- design_matrix(~ x, con, table = "t")
g <- design_groups(D, "g")
h <- design_groups(D, "h")
w <- with(D, w)
out <- products(g, h, w, D)
expect_equal(g$G, 3L)
expect_equal(h$G, 3L)
expect_equal(h$levels$h, c("x", "y", "z"))
expect_equal(unname(design_statistic(h, "counts")), c(2, 2, 2))
expect_equal(out, ref)
expect_equal(products(g, h, w, D, "gram"), ref$S)
expect_equal(products(g, h, w, D, "rhs"), ref$B)
expect_equal(products(g, h, w, D, "scale"), Matrix::Diagonal(x = 1 / d) %*% N)
a <- products(g, h, w, D, "collect")
expect_equal(a$N, N)
expect_equal(a$d[, 1L], d)
expect_equal(a$b, b)
for (bad in list(w0, replace(df$w, 3L, NA_real_), replace(df$w, 3L, Inf))) {
    DBI::dbWriteTable(con, "u", transform(df, w = bad), overwrite = TRUE)
    Du <- design_matrix(~x, con, table = "u")
    expect_error(products(design_groups(Du, "g"), design_groups(Du, "h"), with(Du, w), Du), "finite and nonzero")
}
## A row with a missing key is not dropped.
for (key in c("g", "h")) {
    bad <- df
    bad[[key]][6L] <- NA
    DBI::dbWriteTable(con, "u", bad, overwrite = TRUE)
    Du <- design_matrix(~x, con, table = "u")
    for (which in c("gram", "rhs", "both")) {
        expect_error(products(design_groups(Du, "g"), design_groups(Du, "h"), with(Du, w), Du, which), "missing values")
    }
}
DBI::dbDisconnect(con)

if (requireNamespace("RSQLite", quietly = TRUE)) {
    db <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
    DBI::dbWriteTable(db, "t", df)
    Ds <- design_matrix(~x, db, table = "t")
    gs <- design_groups(Ds, "g")
    hs <- design_groups(Ds, "h")
    expect_equal(products(gs, hs, with(Ds, w), Ds), ref)
    DBI::dbDisconnect(db)
}
