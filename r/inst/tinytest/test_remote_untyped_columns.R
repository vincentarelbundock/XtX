## SQLite: an expression in a view or in CREATE TABLE AS makes a column
## without a declared type. Its type is that of its first value.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("RSQLite", quietly = TRUE)) {
    exit_file("RSQLite is not installed")
}
library(XtX)
con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
d <- data.frame(
    id = 1:8,
    x = c(NA, NA, 1.5, -2, 3, 0, 1, 1),
    k = c(NA, 1:7),
    f = c(NA, NA, "b", "a", "A", "b", "1", "a"),
    y = 1:8 / 4
)
DBI::dbWriteTable(con, "typed", d)
## (half: whole numbers first, then others)
select <- paste(
    "SELECT id, x * 1.0 AS x, k + 0 AS k, f || '' AS f, y > 1 AS big, y,",
    "CASE WHEN id > 5 THEN 0.5 ELSE 1 END AS half, NULL AS none, CAST(f AS BLOB) AS raw FROM typed"
)
DBI::dbExecute(con, paste("CREATE TABLE copy AS", select))
DBI::dbExecute(con, paste("CREATE VIEW sight AS", select))
d$big <- as.integer(d$y > 1)
d$half <- ifelse(d$id > 5, 0.5, 1)

for (table in c("typed", "copy", "sight")) {
    for (f in c(~x, ~k, ~f, ~ x * f + k, if (table != "typed") c(~ big + half, ~ f:half))) {
        info <- paste(table, deparse(f))
        D <- design_matrix(f, con, table = table, na.action = na.omit)
        M <- design_matrix(f, d, na.action = na.omit)
        keep <- stats::complete.cases(d[all.vars(f)])
        expect_identical(colnames(D), colnames(M), info = info)
        expect_equal(crossprod(D), crossprod(M), info = info)
        expect_equal(c(crossprod(D, "y")), c(crossprod(M, d$y[keep])), info = info)
    }
    ## text without a type as the key of a group
    k <- d[!is.na(d$f), ]
    D <- design_matrix(~ f + y, con, table = table, na.action = na.omit)
    s <- design_statistic(D, "sum", by = "f")
    m <- design_statistic(design_matrix(~ f + y, k), "sum", by = k$f)
    expect_equal(s[rownames(m), ], m, info = table)
}
## no value, no type: numeric, and no row is complete
expect_equal(nrow(design_matrix(~none, con, table = "copy", na.action = na.omit)), 0)
expect_error(design_matrix(~raw, con, table = "copy", na.action = na.omit))
DBI::dbDisconnect(con)
