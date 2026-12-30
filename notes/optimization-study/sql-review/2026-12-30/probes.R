## Run against an installation of the checkout. Keep each discrepancy visible.
library(XtX)

check <- function(label, value, expected) {
    got <- tryCatch(value, error = function(e) conditionMessage(e))
    ok <- isTRUE(all.equal(got, expected, tolerance = 1e-12))
    cat(if (ok) "PASS" else "DIFF", label, "observed", got, "expected", expected, "\n")
}

probe <- function() {
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbExecute(con, "SET threads=1")
    print(c(XtX = as.character(packageVersion("XtX")), duckdb = as.character(packageVersion("duckdb"))))

    d <- data.frame(k = 1:3, u = 1:3, y = c(1, 2, NA), g = letters[1:3], z = c(FALSE, TRUE, NA))
    DBI::dbWriteTable(con, "d", d)
    v <- 1:3
    positional <- function(f) {
        tryCatch({
            suppressMessages(design_matrices(f, con, table = "d"))
            "accepted"
        }, error = function(e) conditionMessage(e))
    }
    cat("External vector in first response", positional(cbind(round(k + v), round(k)) ~ u), "\n")
    cat("External vector in second response", positional(cbind(round(k), round(k + v)) ~ u), "\n")
    check("fit columns", colnames(design_matrices(y ~ factor(g), con, table = "d")$x),
          colnames(design_matrices(y ~ factor(g), d)$x))
    check("standalone columns", colnames(design_matrix(y ~ factor(g), con, table = "d", na.action = na.omit)),
          colnames(design_matrix(y ~ factor(g), d, na.action = na.omit)))

    DBI::dbExecute(con, "CREATE TABLE texts(f VARCHAR COLLATE NOCASE, x INTEGER)")
    DBI::dbExecute(con, "INSERT INTO texts VALUES ('A',1),('a',2),('b',3),('a',4),('b ',5)")
    check("case-sensitive equality", nrow(design_matrices(~ x, con, table = "texts", subset = f == "A")$x), 1)
    check("case-sensitive membership",
          nrow(design_matrices(~ x, con, table = "texts", subset = f %in% c("A", "b"))$x), 2)

    DBI::dbExecute(con, "CREATE TABLE large AS SELECT 1e308 AS x")
    check("finite log1p", unname(colSums(design_matrix(~ 0 + log1p(x), con, table = "large"))), log1p(1e308))
    D <- design_matrix(~ k, con, table = "d")
    flag <- as.data.frame(with(D, z | NaN), keep = "k")
    check("logical OR", as.logical(flag[order(flag$k), 2]), d$z | NaN)

    ## Measure both expressions and execute the direct call.
    bytes <- function(s) nchar(s, type = "bytes")
    args <- rep(list(with(D, y)), 12)
    current <- do.call(XtX:::xtx_with_functions()$pmin, args)
    short <- XtX:::xtx_sql_text(NULL, "fn", "least", vapply(args, XtX:::xtx_column_arith, ""))
    cat("pmin bytes, with() and direct call", bytes(unclass(current)$sql), bytes(short), "\n")
    check("n-ary pmin", DBI::dbGetQuery(con, paste("SELECT", short, "FROM d AS s ORDER BY k"))[[1]], d$y)
    x <- with(D, k)
    e <- quote(k)
    for (i in 1:6) {
        x <- log1p(x)
        e <- call("log1p", e)
    }
    cat("log1p bytes, column and formula", bytes(unclass(x)$sql),
        bytes(XtX:::xtx_sql_num(e, D$src$types, con)$sql), "\n")
}

probe()
