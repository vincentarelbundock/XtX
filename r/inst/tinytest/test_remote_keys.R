if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
library(XtX)
cell_gram <- function(D) {
    cells <- design_cells(D)
    crossprod(cells$X, cells$n * cells$X)
}
source("helpers.R")
con <- test_con()
DBI::dbExecute(con, "CREATE TABLE d(f VARCHAR COLLATE NOCASE, x INTEGER)")
DBI::dbExecute(con, "INSERT INTO d VALUES ('A',1),('a',2),('b',3),('a',4),('b ',5)")
df <- DBI::dbGetQuery(con, "SELECT * FROM d")
expect_equal(nrow(design_matrices(~ x, con, table = "d", subset = f == "A")$x), 1L)
expect_equal(nrow(design_matrices(~ x, con, table = "d", subset = f %in% c("A", "b"))$x), 2L)
X <- design_matrix(~ x, con, table = "d")
expect_equal(sum(with(X, f == "A")), 1)
expect_equal(sum(with(X, f %in% c("A", "b"))), 2)
D <- design_matrix(~ 0 + f, con, table = "d", na.action = na.omit)
M <- model.matrix(~ 0 + f, df)
expect_identical(colnames(D), colnames(M))
expect_equal(crossprod(D), crossprod(M))
g <- design_groups(D, "f")
expect_identical(g$levels$f, c("A", "a", "b", "b "))
expect_equal(c(crossprod(g, "x")), c(1, 6, 3, 5))
expect_equal(nrow(design_statistic(D, "sum", by = "f")), 4L)
beta <- seq_len(ncol(M))
expect_equal(sum(D %*% beta), sum(M %*% beta))
expect_equal(cell_gram(D), crossprod(M))

## a scale named as a column of a lookup
DBI::dbExecute(con, "CREATE TABLE v AS SELECT ['a', 'b'][i % 2 + 1] AS f, i::DOUBLE AS v1 FROM range(6) AS t(i)")
F <- design_matrix(~ f, con, table = "v")
expect_equal(sum(quadratic_diagonal("v1" * F, diag(2))), 90)
test_con_done(con)

## ---- the groups of every statistic: the same values, in the same order ----
## Text in the C locale, an ENUM as its type declares it, numbers by value, whole numbers past 2^53 apart. The rows i, i + 3,
## i + 6, ... of the table have the same key, and `keys` gives the labels of the groups with i = 0, 1 and 2.
keys <- list(
    s = c("b", "A", "a"),
    en = c("lo", "mid", "hi"),
    big = paste0("900719925474099", 2:4),
    ub = paste0("1844674407370955100", 0:2),
    neg = paste0("-900719925474099", 2:4),
    small = c("-1", "0", "1"),
    dec = c("-1.5", "-0.5", "0.5"),
    dbl = as.character(0:2 / 3),
    tm = c("10:00:00", "10:01:00", "10:02:00")
)
sorted <- list(s = c(2L, 3L, 1L), neg = 3:1)
i <- 0:59
y <- i %% 7
collate <- Sys.getlocale("LC_COLLATE")
suppressWarnings(Sys.setlocale("LC_COLLATE", "en_US.UTF-8"))
for (bigint in c("numeric", "integer64")) {
    if (bigint == "integer64" && !requireNamespace("bit64", quietly = TRUE)) next
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE), bigint = bigint)
    DBI::dbExecute(con, "CREATE TYPE mood AS ENUM ('lo', 'mid', 'hi')")
    DBI::dbExecute(con, paste(
        "CREATE TABLE d AS SELECT i AS id, (i % 7)::DOUBLE AS y, i::DOUBLE AS v1, (['b', 'A', 'a'])[i % 3 + 1] AS s,",
        "(['lo', 'mid', 'hi'])[i % 3 + 1]::mood AS en, 9007199254740992 + i % 3 AS big,",
        "18446744073709551000 + (i % 3)::UBIGINT AS ub, -(9007199254740992 + i % 3) AS neg,",
        "(i % 3)::DECIMAL(38, 0) - 1 AS small, (i % 3 - 1.5)::DECIMAL(20, 7) AS dec, (i % 3) / 3::DOUBLE AS dbl,",
        "TIME '10:00:00' + to_minutes(CAST(i % 3 AS BIGINT)) AS tm, i % 5 AS g FROM range(60) AS t(i)"
    ))
    D <- design_matrix(~ y, con, table = "d")
    Y <- with(D, y)
    for (k in names(keys)) {
        info <- paste(bigint, k)
        o <- sorted[[k]] %||% 1:3
        z <- match(i %% 3 + 1, o)
        labels <- keys[[k]][o]
        for (stat in c("sum", "mean", "min", "max", "var", "sd", "nobs")) {
            r <- design_statistic(D, stat, by = k)
            expect_identical(rownames(r), labels, info = paste(info, stat))
            expect_equal(unname(r), unname(design_statistic(cbind(one = 1, y = y), stat, by = z)), info = paste(info, stat))
        }
        expect_equal(
            unname(design_statistic(D, "mean", by = k, weights = "v1")),
            unname(design_statistic(cbind(one = 1, y = y), "mean", by = z, weights = i)),
            info = info
        )
        ## a grouping, whose keys are joined to the rows: one row for each
        g <- design_groups(D, k)
        expect_equal(c(crossprod(g, "y")), c(rowsum(y, z)), info = info)
        expect_equal(as.character(g$levels[[1L]]), labels, info = info)
        expect_equal(unname(design_statistic(g, "counts")), rep(20, 3), info = info)
        e <- as.data.frame(Y - g %*% design_statistic(Y, "mean", by = g), keep = "id")
        expect_equal(e[order(e$id), 2L], y - ave(y, z), info = info)
        ## Two groupings, with the sparse table scaled by the group counts.
        N <- unname(unclass(table(i %% 5, z)))
        expect_equal(c(as.matrix(crossprod(design_groups(D, "g"), g))), c(N), info = info)
        S <- local({
            h <- design_groups(D, "g")
            N <- crossprod(h, design_groups(D, k))
            Matrix::crossprod(N, Matrix::Diagonal(x = 1 / design_statistic(h, "counts")) %*% N)
        })
        expect_equal(c(as.matrix(S)), c(crossprod(N, N / 12)), info = info)
    }
    DBI::dbDisconnect(con, shutdown = TRUE)
}
suppressWarnings(Sys.setlocale("LC_COLLATE", collate))

## ---- logical keys: labels FALSE and TRUE for a bare key, 0 and 1 for a grouping, as in memory ----
con <- test_con()
DBI::dbExecute(con, "CREATE TABLE d AS SELECT i::DOUBLE AS x, i % 3 = 0 AS l, 1 + i % 2 AS w FROM range(10) AS t(i)")
d <- DBI::dbReadTable(con, "d")
D <- design_matrix(~ x, con, table = "d")
M <- design_matrix(~ x, d)
for (stat in c("sum", "mean", "min", "max", "var", "sd", "nobs")) {
    expect_equal(design_statistic(D, stat, by = "l"), design_statistic(M, stat, by = d$l), info = stat)
    expect_equal(
        design_statistic(D, stat, by = design_groups(D, "l")),
        design_statistic(M, stat, by = design_groups(M, d["l"])),
        info = stat
    )
}
expect_equal(design_statistic(D, "mean", by = "l", weights = "w"), design_statistic(M, "mean", by = d$l, weights = d$w))
expect_identical(design_groups(D, "l")$levels, design_groups(M, d["l"])$levels)
test_con_done(con)

## The groups of a text key sort in the C locale and those of a logical key
## are 0 and 1, by every route to a design and its key.
local({
    con <- test_con()
    d <- data.frame(y = c(1, 2, 3, 4, 5, 6), s = c("b", "A", "a", "b", "A", "a"), on = c(TRUE, FALSE, TRUE, FALSE, TRUE, TRUE))
    d$e <- factor(d$s, levels = c("b", "a", "A"))
    DBI::dbWriteTable(con, "d", d)
    fml <- y ~ s + on + e
    D <- design_matrix(fml, d)
    R <- design_matrix(fml, con, table = "d")
    designs <- list(memory = D, database = R, `memory to memory` = design_matrix(D, d), `database to memory` = design_matrix(R, d),
                    `memory to database` = design_matrix(D, con, table = "d"), subset = D[1:6, ])
    for (nm in names(designs)) {
        level <- function(key) design_groups(designs[[nm]], key)$levels[[1L]]
        expect_identical(level("s"), c("A", "a", "b"), info = nm)
        expect_identical(level("on"), 0:1, info = nm)
        expect_identical(level("e"), c("b", "a", "A"), info = nm)
    }
    expect_identical(design_groups(D, d["on"])$levels[[1L]], 0:1)
    expect_identical(design_groups(D, d["s"])$levels[[1L]], c("A", "a", "b"))
    ## (new data of another type is still an error)
    expect_error(suppressWarnings(design_matrix(R, transform(d, s = 1))), "different type|factor|fitted with type")
    DBI::dbDisconnect(con, shutdown = TRUE)
})
