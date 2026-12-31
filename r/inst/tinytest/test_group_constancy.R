if (!at_home()) exit_file("not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
d <- data.frame(x = 1:6, g = rep(1:3, each = 2), h = rep(1:2, 3))
DBI::dbWriteTable(con, "d", d)
D <- design_matrix(~ 0 + x, con, table = "d")
g <- design_groups(D, "g")
h <- design_groups(D, "h")
a <- design_fuse({
    m <- g %*% design_statistic(D, "mean", by = g)
    b <- m * 2 + 1
    same <- design_statistic(b, "varying", by = g)
    other <- design_statistic(b, "varying", by = h)
    mixed <- design_statistic(b - D, "varying", by = g)
    list(same = same, other = other, mixed = mixed,
         plan = design_explain(same, analyze = TRUE),
         other_plan = design_explain(other, details = TRUE),
         mixed_plan = design_explain(mixed, details = TRUE))
})
expect_identical(as.logical(a$same), FALSE)
expect_identical(as.logical(a$other), TRUE)
expect_identical(as.logical(a$mixed), TRUE)
expect_true("within-group constancy" %in% a$plan$optimizations)
expect_false("within-group constancy" %in% a$other_plan$optimizations)
expect_false("within-group constancy" %in% a$mixed_plan$optimizations)
## A constant lookup can still be missing.
zero <- with(D, x * 0)
a <- design_fuse({
    m <- g %*% design_statistic(D, "mean", by = g, weights = zero)
    design_statistic(m, "varying", by = g)
})
expect_true(is.na(a[[1L]]))
DBI::dbDisconnect(con)
