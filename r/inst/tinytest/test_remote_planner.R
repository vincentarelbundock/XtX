if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
library(XtX)
source("helpers.R")
con <- test_con()
old <- options(xtx.remote_compress = FALSE)
for (e in c(600, -600)) {
    DBI::dbWriteTable(con, "interact", data.frame(x = 2^e, z = 2^(-e)), overwrite = TRUE)
    d <- design_matrix(~ 0 + x:z, con, table = "interact")
    expect_equal(as.numeric(crossprod(d)), 1)
}
## The combined code needs more bits than either factor's own ENUM.
for (n in 16:17) {
    x <- factor(seq_len(n), levels = seq_len(n))
    DBI::dbWriteTable(con, "pairs", data.frame(f = x, h = x), overwrite = TRUE)
    d <- design_matrix(~ 0 + f:h, con, table = "pairs")
    y <- as.data.frame(d %*% seq_len(n * n))[[1L]]
    expect_equal(sort(y), 1 + (n + 1) * (seq_len(n) - 1))
}

## Sparse grouping sets have NULL placeholders, including some in the
## first branch. Only the owning set may supply a given item's values.
set.seed(17)
dat <- data.frame(matrix(rnorm(7000), 700))
for (i in 1:5) dat[[paste0("g", i)]] <- sample(letters[seq_len(8 - i)], 700, TRUE)
f <- reformulate(names(dat))
dat$w <- runif(700)
dat[1, 1] <- NA_real_
DBI::dbWriteTable(con, "sparse", dat)
D <- design_matrix(f, con, table = "sparse", na.action = na.omit)
M <- model.matrix(f, dat)
gram <- record_queries(crossprod(D))
weighted <- record_queries(crossprod(D, weights = "w"))
expect_true(any(grepl("UNION ALL BY NAME", gram$log$sql, fixed = TRUE)))
expect_true(any(grepl("UNION ALL BY NAME", weighted$log$sql, fixed = TRUE)))
expect_equal(gram$value, crossprod(M), tolerance = 1e-10)
expect_equal(weighted$value, crossprod(M, dat$w[-1L] * M), tolerance = 1e-10)
options(old)
test_con_done(con)
