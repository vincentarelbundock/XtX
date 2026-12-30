## Sums and products of remote designs with missing or extreme weights.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
source("helpers.R")
library(XtX)

con <- test_con()
same <- function(a, b, tol = 1e-9) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))

## a missing weight (NULL or NaN) makes only the sums and means of its own
## group missing (xtx#zjkm); the weights of group b sum to zero, which is
## not missing.
dz <- data.frame(
    id = 0:17,
    g = rep(c("c", "b", "a"), 6),
    x = rep(c(1, 1, 1, 2, 2, 2), 3),
    f = rep(c("u", "v"), each = 9)
)
dz$w <- dz$id %% 4 + 1
dz$w[17L] <- -12
DBI::dbWriteTable(con, "dz0", dz)
cases <- list(
    list("CASE WHEN id = 4 THEN NULL ELSE w END", 1, 5L),
    list("CASE WHEN id IN (0, 6) THEN 'NaN'::DOUBLE ELSE w END", 1, c(1L, 7L)),
    list("CASE WHEN id IN (2, 4) THEN NULL ELSE w END", 1, c(3L, 5L)),
    list("w * 2", 2, integer())
)
for (fz in list(~x, ~ x + f)) {
    for (cs in cases) {
        DBI::dbExecute(
            con,
            sprintf("CREATE OR REPLACE TABLE dz AS SELECT id, g, x, f, %s AS w2, w FROM dz0 ORDER BY x DESC", cs[[1]])
        )
        Dz <- suppressMessages(design_matrix(fz, con, table = "dz"))
        Lz <- design_matrix(fz, dz)
        wv <- dz$w * cs[[2]]
        wv[cs[[3]]] <- NA
        bad <- unique(dz$g[cs[[3]]])
        for (wz in list(DBI::SQL(cs[[1]]), "w2")) {
            info <- paste(deparse(fz), cs[[1]], wz)
            for (stat in c("sum", "mean")) {
                r <- design_statistic(Dz, stat, by = "g", weights = wz)
                e <- design_statistic(Lz, stat, by = dz$g, weights = wv)
                expect_equal(rownames(r), rownames(e), info = info)
                expect_true(same(r, e), info = info)
                if (stat == "sum") expect_equal(unname(apply(is.na(r), 1L, any)), rownames(r) %in% bad, info = info)
            }
            u <- design_statistic(Dz, "sum", weights = wz)
            expect_equal(all(is.na(u)), length(cs[[3]]) > 0, info = info)
        }
    }
}

## (xtx#sdv5) two equal rows, x = 1e-200, w = 1e308: a cell's weight sum is
## Inf, the rows' products are not
dv <- data.frame(x = c(1e-200, 1e-200), w = c(1e308, 1e308), y = c(1, 1))
DBI::dbWriteTable(con, "dv", dv, overwrite = TRUE)
Mv <- design_matrix(y ~ 0 + x, dv)
Dv <- design_matrix(y ~ 0 + x, con, table = "dv")
wv <- design_column(Dv, "w")
g <- crossprod(Dv, wv * Dv)
expect_true(same(g, crossprod(Mv, dv$w * Mv), 1e-14))
expect_true(same(as.vector(g), 2e-92, 1e-14))
s <- colSums(wv * Dv)
expect_true(same(s, colSums(dv$w * Mv), 1e-14) && all(is.finite(s)))

## (Roborev 1320) a row's product that overflows where the cell's sum does
## not: x = 4 with w = 1e308 and -8e307 (one cell) gives opposite infinities
## by rows (NaN) and 8e307 by the cell; x = 1e-100, w = 1e220 and
## y = +-1e100 give w y = +-Inf by the cell (NaN) and X'Wy = 0 by rows.
d5 <- data.frame(x = c(4, 4), w = c(1e308, -8e307), g = c("a", "a"), y = c(1, 2))
d6 <- data.frame(x = c(1e-100, 1e-100), w = c(1e220, 1e220), y = c(1e100, -1e100))
DBI::dbWriteTable(con, "d5", d5, overwrite = TRUE)
DBI::dbWriteTable(con, "d6", d6, overwrite = TRUE)
D5 <- design_matrix(y ~ 0 + x, con, table = "d5")
w5 <- design_column(D5, "w")
r <- c(
    colSums(w5 * D5),
    design_statistic(D5, "sum", by = "g", weights = w5),
    design_statistic(D5, "mean", by = "g", weights = w5)
)
expect_true(all(is.nan(r)))
D6 <- design_matrix(y ~ 0 + x, con, table = "d6")
w6 <- design_column(D6, "w")
xy <- crossprod(w6 * D6, design_column(D6, "y"))
expect_identical(as.vector(xy), 0)
expect_true(all(is.nan(colSums(d5$w * design_matrix(y ~ 0 + x, d5)))))

## Scale and weight overflow as a pair, but each weighted column is finite.
DBI::dbExecute(con, "CREATE TABLE triple AS SELECT 1e-200 AS x, 1e200 AS s, 1e200 AS w, 1 AS g")
E <- design_matrix(~ 0 + x, con, table = "triple")
S <- design_column(E, "s") * E
for (by in list(NULL, "g")) {
    expect_equal(as.vector(design_statistic(S, "sum", by = by, weights = "w")), 1e200)
    expect_equal(as.vector(design_statistic(S, "mean", by = by, weights = "w")), 1)
}
test_con_done(con)
