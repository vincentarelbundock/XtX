if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
d <- data.frame(x = 1:4, z = c(-3, 5, 0, 7))
D <- design_matrix(~ 0 + x + z, d)
X <- as.matrix(D)
attr(X, "assign") <- NULL
offset <- c(2, 4)
for (op in c("-", "+", "*", "/")) {
    expected <- sweep(X, 2L, offset, op)
    expect_equal(design_sweep(D, offset, op), expected)
    expect_equal(design_sweep(X, offset, op), expected)
}
expect_error(design_sweep(D, 1), "one value per column")
expect_error(design_sweep(D, offset, "^"), "must be one of")
expect_error(design_sweep(D, "x"), "numeric vector")
centered <- function(A) {
    design_fuse({
        Z <- design_sweep(A, colMeans(A))
        W <- design_sweep(Z, offset, "/")
        crossprod(W)
    })
}
ref <- crossprod(scale(X, center = TRUE, scale = offset))
expect_equal(centered(D), ref)

if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb())
    d$f <- c("a", "b", "a", "b")
    DBI::dbWriteTable(con, "d", d)
    D <- design_matrix(~ 0 + x + z, con, table = "d")
    log <- new.env()
    opts <- options(xtx.sql_log = log)
    for (op in c("-", "+", "*", "/")) {
        n <- length(log$sql)
        Z <- design_sweep(D, offset, op)
        expect_identical(length(log$sql), n)
        expect_equal(crossprod(Z), crossprod(sweep(X, 2L, offset, op)))
    }
    expect_equal(centered(D), ref)
    E <- design_matrix(~ x * f, con, table = "d")
    Y <- model.matrix(~ x * f, d)
    shifts <- seq_len(ncol(Y))
    expect_equal(crossprod(design_sweep(E, shifts)), crossprod(sweep(Y, 2L, shifts)))
    options(opts)
    DBI::dbDisconnect(con)
}
