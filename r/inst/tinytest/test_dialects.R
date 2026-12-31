if (!at_home()) exit_file("at home only: not run on CRAN")
## Remote designs on databases other than DuckDB: the results are those of the
## same rows in memory. SQLite runs where RSQLite is installed. The others need
## a server, named by an environment variable with the arguments of
## DBI::dbConnect() as R code:
##   XTX_TEST_R_POSTGRES='host = "localhost", user = "postgres"'
##   XTX_TEST_R_MYSQL, XTX_TEST_R_MARIADB='host = "127.0.0.1", user = "root", dbname = "test"'
if (!requireNamespace("DBI", quietly = TRUE)) {
    exit_file("DBI is not installed")
}
source("helpers.R")
library(XtX)

n <- 400L
set.seed(1)
d <- data.frame(
    id = seq_len(n),
    y = rnorm(n),
    x = rnorm(n),
    w = runif(n, 0.5, 2),
    Big = rnorm(n) * 1e3,
    i = sample(0:3, n, TRUE),
    b = sample(c(TRUE, FALSE), n, TRUE),
    f = sample(c("a", "A", "it's", "q\"\\`"), n, TRUE),
    g = sample(c("u", "v", "w", "z"), n, TRUE),
    j = rep_len(1:103, n),
    l = rep_len(1:101, n)
)
d$x[1:5] <- NA
d$f[11:13] <- NA

## The names of the next tables that XtX makes
next_names <- function(prefix, k) {
    XtX:::xtx_tmp_name(prefix)
    sprintf("%s_%08x%s", prefix, as.integer(XtX:::xtx_tmp$i + k), XtX:::xtx_tmp$token)
}

server <- function(package, driver, variable) {
    args <- Sys.getenv(variable)
    if (nzchar(args)) {
        ## (a server that is named must be tested: without its driver, an error)
        eval(str2lang(sprintf("DBI::dbConnect(getExportedValue(\"%s\", \"%s\")(), %s)", package, driver, args)))
    }
}
cons <- list(
    sqlite = if (requireNamespace("RSQLite", quietly = TRUE)) DBI::dbConnect(RSQLite::SQLite(), ":memory:"),
    postgres = server("RPostgres", "Postgres", "XTX_TEST_R_POSTGRES"),
    mysql = server("RMariaDB", "MariaDB", "XTX_TEST_R_MYSQL"),
    mariadb = server("RMariaDB", "MariaDB", "XTX_TEST_R_MARIADB")
)

for (db in names(cons)) {
    con <- cons[[db]]
    if (is.null(con)) {
        next
    }
    if (DBI::dbExistsTable(con, "xtx_r")) {
        DBI::dbRemoveTable(con, "xtx_r")
    }
    DBI::dbWriteTable(con, "xtx_r", d)
    ## (SQLite and MySQL have no Booleans: 0 and 1)
    m <- if (db == "postgres") d else transform(d, b = as.integer(b))
    for (fml in list(
        y ~ x * f,
        y ~ f * g + log(w),
        y ~ factor(i) + b + Big,
        y ~ 0 + g:x + i,
        y ~ 1,
        y ~ x + f + g + factor(i),
        y ~ I(x^2) + sqrt(w) + exp(x)
    )) {
        info <- paste(db, deparse(fml))
        R <- design_matrix(fml, con, table = "xtx_r", na.action = na.omit)
        D <- design_matrix(fml, m, na.action = na.omit)
        k <- m[complete.cases(m[all.vars(fml)]), ]
        expect_identical(colnames(R), colnames(D), info = info)
        expect_equal(nrow(R), nrow(D), info = info)
        expect_equal(crossprod(R), crossprod(D), info = info)
        expect_equal(crossprod(R, design_column(R, "w") * R), crossprod(D, k$w * D), info = info)
        expect_equal(c(crossprod(R, design_column(R, "y"))), c(crossprod(D, k$y)), info = info)
        expect_equal(colMeans(R), colMeans(D), info = info)
        beta <- seq_len(ncol(D))
        e <- design_column(R, "y") - R %*% beta
        u <- k$y - c(D %*% beta)
        expect_equal(c(crossprod(R, e^2 * R)), c(crossprod(D, u^2 * D)), info = info)
        expect_equal(sum(e^2), sum(u^2), info = info)
    }
    R <- design_matrix(y ~ f * g + factor(i), con, table = "xtx_r", na.action = na.omit)
    D <- design_matrix(y ~ f * g + factor(i), m, na.action = na.omit)
    expect_equal(crossprod(R), crossprod(D), info = db)
    R <- design_matrix(~ x + f, con, table = "xtx_r", na.action = na.omit)
    k <- m[complete.cases(m[c("x", "f")]), ]
    D <- design_matrix(~ x + f, k)
    a <- design_statistic(R, "sum", by = design_groups(R, "g"))
    b <- rowsum(as.matrix(D), k$g)
    expect_equal(unname(as.matrix(a)[order(rownames(a)), ]), unname(b), info = db)
    ## qr()
    for (fml in list(~ x + f, ~ I(x + 1000) * g, ~ x + I(2 * x) + factor(i))) {
        R1 <- design_matrix(fml, con, table = "xtx_r", na.action = na.omit)
        k1 <- m[complete.cases(m[all.vars(fml)]), ]
        q <- qr(R1)
        q1 <- qr(design_matrix(fml, k1))
        info <- paste(db, deparse(fml))
        expect_equal(q$pivot, q1$pivot, info = info)
        expect_equal(as.vector(qr.coef(q, "y")), as.vector(qr.coef(q1, k1$y)), info = info)
    }
    ## Named operations execute in the same order on every dialect.
    y <- design_column(R, "y")
    w <- design_column(R, "w")
    gr <- design_groups(R, "g", lazy = FALSE)
    ops <- expression(
        xtx = crossprod(R),
        xty = crossprod(R, y),
        xtwx = crossprod(R, w * R),
        ss = sum(y^2),
        r = range(y),
        cs = colSums(R),
        g1 = design_statistic(R, "sum", by = gr),
        g2 = design_statistic(R, "mean", by = gr, weights = w),
        g3 = design_statistic(cbind(y, w), "sum", by = gr)
    )
    log <- new.env()
    op <- options(xtx.sql_log = log)
    fused <- do.call(design_fuse, as.list(ops))
    sent <- log$sql
    log$sql <- NULL
    direct <- lapply(ops, function(e) eval(e))
    options(op)
    expect_equal(fused, direct, info = paste(db, "fused"))
    expect_identical(sent, log$sql, info = paste(db, "statement order"))
    ## the within transformation, by hand
    within <- function(D, col, g) {
        Z <- cbind(D[, "x"], y = col("y"))
        Z <- Z - g %*% design_statistic(Z, "mean", by = g)
        Z <- cbind(Z, col("w"))
        list(crossprod(Z), crossprod(Z, col("w") * Z), crossprod(D, Z), colSums(Z %*% diag(3)))
    }
    twice <- function(Z, g, h) {
        for (k in list(g, h)) Z <- Z - k %*% design_statistic(Z, "mean", by = k)
        crossprod(Z)
    }
    hr <- design_groups(R, "i")
    ## In each branch of a translated GROUPING SETS, only the active
    ## group code can be present. Test both the values and their order.
    both <- design_statistic(y, "sum", by = list(gr, hr))
    expect_equal(both, list(design_statistic(y, "sum", by = gr),
                            design_statistic(y, "sum", by = hr)), info = paste(db, "two groupings"))
    expect_equal(design_fuse({twice(R, gr, hr)}), twice(R, gr, hr), info = db)
    for (key in c("g", "i", "f")) {
        lazy <- design_groups(R, key, lazy = TRUE)
        expect_equal(within(R, function(v) design_column(R, v), lazy),
                     within(D, function(v) k[[v]], design_groups(D, k[key])), info = paste(db, key))
        expect_equal(crossprod(crossprod(lazy, y)), crossprod(crossprod(design_groups(R, key), y)))
        expect_equal(
            within(R, function(v) design_column(R, v), design_groups(R, key)),
            within(D, function(v) k[[v]], design_groups(D, k[key])),
            info = paste(db, key)
        )
    }
    ## groups by a time, to the microsecond
    if (db != "sqlite") {
        if (DBI::dbExistsTable(con, "xtx_t")) DBI::dbRemoveTable(con, "xtx_t")
        DBI::dbExecute(con, sprintf(
            "CREATE TABLE xtx_t (x INTEGER, s %s, d DATE, h TIME(6))", if (db == "postgres") "TIMESTAMP" else "DATETIME(6)"
        ))
        i <- 0:299
        DBI::dbExecute(con, paste("INSERT INTO xtx_t VALUES", paste(sprintf(
            "(%d, '2024-03-01 10:00:00.%06d', '2024-03-0%d', '10:00:00.%06d')", i %% 7L, i %% 150L, i %% 5L + 1L, i %% 3L
        ), collapse = ", ")))
        Rt <- design_matrix(~x, con, table = "xtx_t")
        for (key in c("s", "d", "h")) {
            g <- design_groups(Rt, key)
            codes <- i %% c(s = 150L, d = 5L, h = 3L)[[key]] + 1
            want <- c(crossprod(cbind(1, i %% 7), codes))
            expect_equal(c(crossprod(Rt, g %*% seq_len(g$G))), want, info = paste(db, key))
            expect_equal(c(crossprod(Rt, design_groups(Rt, key, levels = g$levels) %*% seq_len(g$G))), want, info = paste(db, key))
        }
        DBI::dbRemoveTable(con, "xtx_t")
    }
    expect_true(is.na(crossprod(design_column(R, "w"), with(R, ifelse(y > 0, y, NA)))[1L]), info = db)
    expect_equal(crossprod(cbind(a = y > 0, b = y)), crossprod(cbind(a = k$y > 0, b = k$y)), info = db)
    ## Tables that XtX makes: MySQL refuses a statement that names a temporary
    ## one twice, as a UNION in place of GROUPING SETS would.
    wide <- design_matrix(~ x + factor(i) + factor(j) + factor(l), con, table = "xtx_r", na.action = na.omit)
    km <- m[!is.na(m$x), ]
    Dw <- design_matrix(~ x + factor(i) + factor(j) + factor(l), km)
    lookup <- design_groups(wide, "j") %*% (1:103 / 10)
    log <- new.env()
    op <- options(xtx.sql_log = log)
    expect_equal(crossprod(wide, lookup * wide), crossprod(Dw, km$j / 10 * Dw), info = paste(db, "lookup"))
    options(op)
    expect_true(any(grepl("GROUPING SETS", unlist(log$sql))), info = paste(db, "lookup"))
    stored <- with(wide, y^2, compute = TRUE)
    expect_equal(crossprod(wide, stored * wide), crossprod(Dw, km$y^2 * Dw), info = paste(db, "stored"))
    fitted_table <- qr.fitted(qr(R), y)
    fitted <- as.data.frame(fitted_table)
    ## (a view on the table, which PostgreSQL then does not drop)
    DBI::dbExecute(con, sprintf("DROP %s %s", if (startsWith(db, "m")) "TABLE" else "VIEW", unclass(fitted_table)[1L]))
    expect_equal(sort(fitted$.fitted), sort(unname(qr.fitted(qr(D), k$y))), info = paste(db, "qr.fitted"))
    for (e in list(quote(y), quote(y * 2))) {
        kept <- eval(bquote(with(R, .(e), compute = "xtx_kept", overwrite = TRUE, nm = "value")))
        expect_equal(sum(kept), sum(eval(e, k)), info = paste(db, "overwrite"))
        expect_identical(names(DBI::dbReadTable(con, "xtx_kept")), c(names(d), "value"), info = paste(db, "overwrite"))
    }
    expect_error(with(R, y, compute = "xtx_kept"), "already exists", info = db)
    ## A replacement that fails at any step leaves the table, and nothing else.
    ## A view on the table: SQLite does not rename the new one, PostgreSQL
    ## does not drop the old one.
    old <- DBI::dbReadTable(con, "xtx_kept")
    tables <- sort(DBI::dbListTables(con))
    again <- function(D, to = "xtx_kept") with(D, y * 3, compute = to, overwrite = TRUE, nm = "value")
    same <- function(step) {
        expect_equal(DBI::dbReadTable(con, "xtx_kept"), old, info = paste(db, step))
        expect_identical(sort(DBI::dbListTables(con)), tables, info = paste(db, step))
    }
    transactions <- db %in% c("sqlite", "postgres")
    DBI::dbExecute(con, "CREATE VIEW xtx_view AS SELECT * FROM xtx_kept")
    tables <- sort(DBI::dbListTables(con))
    if (transactions) {
        expect_error(again(R), "xtx_view", info = db)
        same("view")
        DBI::dbExecute(con, "CREATE TABLE xtx_other (a INTEGER)")
        DBI::dbExecute(con, "DROP TABLE xtx_other")
        ## in a transaction of the user, which goes on
        DBI::dbBegin(con)
        DBI::dbExecute(con, "CREATE TABLE xtx_other (a INTEGER)")
        expect_error(again(R), "xtx_view", info = db)
        DBI::dbExecute(con, "INSERT INTO xtx_other VALUES (1)")
        DBI::dbCommit(con)
        expect_equal(DBI::dbReadTable(con, "xtx_other")$a, 1, info = db)
        DBI::dbRemoveTable(con, "xtx_other")
        same("view in a transaction")
        DBI::dbExecute(con, "DROP VIEW xtx_view")
        tables <- sort(DBI::dbListTables(con))
        DBI::dbBegin(con)
        expect_equal(sum(again(R)), 3 * sum(k$y), info = db)
        DBI::dbRollback(con)
        same("rollback of the user")
    } else {
        ## (a view is renamed like a table, and then not dropped as one)
        expect_error(again(R, "xtx_view"), info = db)
        expect_equal(DBI::dbReadTable(con, "xtx_view"), old, info = db)
        same("view")
        DBI::dbExecute(con, "DROP VIEW xtx_view")
        tables <- sort(DBI::dbListTables(con))
    }
    ## each step, by the statement that starts with a text
    steps <- if (transactions) c("CREATE TABLE", "DROP TABLE", "ALTER TABLE") else c("CREATE TABLE", "RENAME TABLE", "DROP TABLE")
    execute <- XtX:::xtx_db_execute
    fail <- function(con, sql) {
        if (startsWith(sql, step) && !grepl("IF EXISTS", sql)) stop("stopped at ", step)
        execute(con, sql)
    }
    for (step in steps) {
        utils::assignInNamespace("xtx_db_execute", fail, "XtX")
        tryCatch(expect_error(again(R), "stopped at", info = paste(db, step)),
                 finally = utils::assignInNamespace("xtx_db_execute", execute, "XtX"))
        same(step)
    }
    ## a table that has the name of the one to make is not ours to drop
    taken <- next_names("xtx_new", 1:9)
    for (nm in taken) DBI::dbWriteTable(con, nm, data.frame(a = 1L))
    tables <- sort(DBI::dbListTables(con))
    expect_error(again(R), "exists", info = db)
    same("name taken")
    for (nm in taken) DBI::dbRemoveTable(con, nm)
    tables <- setdiff(tables, taken)
    expect_equal(sum(again(R)), 3 * sum(k$y), info = db)
    expect_identical(sort(DBI::dbListTables(con)), tables, info = db)
    DBI::dbRemoveTable(con, "xtx_kept")
    ## the sum of no rows, and a sum that is not a number (an error without infinity)
    none <- R[with(R, y > 1e6), ]
    expect_equal(sum(design_column(none, "y")), 0, info = db)
    expect_equal(crossprod(none), 0 * crossprod(D), info = db)
    if (db == "sqlite") {
        big <- 1e200 * 1e200 * design_column(R, "y")
        expect_true(is.nan(sum(big)), info = db)
        expect_true(is.nan(crossprod(big, abs(y))), info = db)
    }
    expect_error(design_matrix(~ cumsum(x), con, table = "xtx_r", na.action = na.omit), "DuckDB", info = db)
    DBI::dbRemoveTable(con, "xtx_r")
    DBI::dbDisconnect(con)
}

## The replacement of a table by statements that are not in one transaction, on
## DuckDB: a table that has the name of one of the two that it makes stays.
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb())
    db <- structure(list(con = con, dialect = "trino", state = list2env(list(cols = "a", kinds = "n"))), class = "xtx_db")
    x <- list(src = list(holder = list(con = db)))
    replace_table <- function() XtX:::xtx_replace_table(x, "kept", function(new) {
        XtX:::xtx_execute(x, XtX:::xtx_sql_text(NULL, "store", 1, new, "SELECT 2 AS a", "TRUE", NULL))
    })
    DBI::dbWriteTable(con, "kept", data.frame(a = 1))
    replace_table()
    expect_identical(DBI::dbListTables(con), "kept")
    expect_equal(DBI::dbReadTable(con, "kept")$a, 2)
    DBI::dbWriteTable(con, "kept", data.frame(a = 1), overwrite = TRUE)
    for (kind in c("xtx_new", "xtx_old")) {
        nm <- next_names(kind, if (kind == "xtx_new") 1 else 2)
        DBI::dbWriteTable(con, nm, data.frame(b = 7))
        expect_error(replace_table(), "already exists")
        expect_identical(sort(DBI::dbListTables(con)), sort(c("kept", nm)))
        expect_equal(DBI::dbReadTable(con, nm)$b, 7)
        expect_equal(DBI::dbReadTable(con, "kept")$a, 1)
        DBI::dbRemoveTable(con, nm)
    }
    DBI::dbDisconnect(con, shutdown = TRUE)
}

expect_error(design_matrix(~x, structure(list(), class = "nothing"), table = "d"), info = "no connection")

## A level that appears after the levels were read is an error, not a row
## left out of the products.
if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb())
    DBI::dbWriteTable(con, "d", data.frame(y = c(1, 2, 3), k = c("a", "b", "a")))
    R <- design_matrix(~k, con, table = "d")
    expect_equal(unname(crossprod(R)), matrix(c(3, 1, 1, 1), 2L))
    DBI::dbExecute(con, "INSERT INTO d VALUES (4, 'new')")
    expect_error(crossprod(R, design_column(R, "y")), "\"new\", which is not one of its levels")
    expect_error(crossprod(R, design_column(R, "y") * R), "\"new\", which is not one of its levels")
    DBI::dbDisconnect(con, shutdown = TRUE)
}

## SQL Server, as odbc describes it
methods::setClass("XtXFakeOdbc", contains = "DBIConnection")
methods::setMethod(DBI::dbGetInfo, "XtXFakeOdbc", function(dbObj, ...) list(dbms.name = "Microsoft SQL Server"))
expect_error(design_matrix(~x, methods::new("XtXFakeOdbc"), table = "d"), "do not support SQL Server")
methods::removeMethod(DBI::dbGetInfo, "XtXFakeOdbc")
methods::removeClass("XtXFakeOdbc")

## The root of a negative number drops the row (some builds of SQLite stop there).
if (requireNamespace("RSQLite", quietly = TRUE)) local({
    con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
    on.exit(DBI::dbDisconnect(con))
    DBI::dbWriteTable(con, "d", data.frame(x = c(-1, 0, 4, 9)))
    expect_equal(unname(crossprod(design_matrix(~ sqrt(x), con, table = "d"))), crossprod(cbind(1, c(0, 2, 3))))
})

## Text in a numeric column of SQLite is an error: a cell has any type there,
## and CAST reads "NA" and "" as 0, and a date as its year.
if (requireNamespace("RSQLite", quietly = TRUE)) local({
    con <- DBI::dbConnect(RSQLite::SQLite(), ":memory:")
    on.exit(DBI::dbDisconnect(con))
    i <- 1:12
    d <- data.frame(x = replace(i + 0, 2L, NA), k = i %% 4L, y = (i * 7) %% 5, w = 1 + i %% 2, g = i %% 3L,
        f = c("a", "b")[1L + i %% 2L])
    fill <- function(column, value) {
        DBI::dbExecute(con, "DROP TABLE IF EXISTS t")
        DBI::dbExecute(con, "CREATE TABLE t (x REAL, k INTEGER, y REAL, w REAL, g INTEGER, f TEXT)")
        DBI::dbExecute(con, "INSERT INTO t VALUES (?, ?, ?, ?, ?, ?)", params = unname(as.list(d)))
        DBI::dbExecute(con, sprintf("UPDATE t SET %s = ? WHERE rowid = 5", column), params = list(value))
        design_matrix(~ x + k + f, con, table = "t")
    }
    y <- function(D) design_column(D, "y")
    w <- function(D) design_column(D, "w")
    roles <- list(
        list("xk", function(D) crossprod(D)),
        list("xkw", function(D) crossprod(D, w(D) * D)),
        list("xky", function(D) crossprod(D, y(D))),
        list("xkyw", function(D) crossprod(w(D) * D, y(D))),
        list("xkw", function(D) unclass(design_statistic(D, "mean", by = "g", weights = "w"))),
        list("xky", function(D) crossprod(design_groups(D, "g"), y(D))),
        list("xkyw", function(D) sum(with(D, log(y + 1) * w))),
        list("xky", function(D) qr.coef(qr(D), y(D))),
        list("xk", function(D) design_reduce(D, function(X) crossprod(X)))
    )
    for (role in roles) {
        expected <- role[[2L]](fill("x", 5))
        for (column in c("x", "k", "y", "w")) {
            for (value in c("NA", "", "2024-01-01")) {
                info <- paste(deparse1(body(role[[2L]])), column, value)
                if (grepl(column, role[[1L]])) {
                    message <- sprintf("Column `%s` has the text \"%s\" where a number is read: store NULL for a missing value.", column, value)
                    expect_error(role[[2L]](fill(column, value)), message, fixed = TRUE, info = info)
                } else {
                    expect_equal(role[[2L]](fill(column, value)), expected, info = info)
                }
            }
        }
    }
    ## (a row that the design does not use can have any text)
    fill("w", 2)
    DBI::dbExecute(con, "UPDATE t SET x = 'NA' WHERE rowid = 5")
    D <- design_matrix(~x, con, table = "t")
    expect_equal(crossprod(D[with(D, w == 1), ])[1L, 1L], 5)
    expect_error(crossprod(D[with(D, w == 2), ]), "Column `x` has the text")
    ## (but a text that decides which rows the design uses is an error)
    expect_error(crossprod(design_matrices(~w, con, table = "t", subset = x > 6)$x), "Column `x` has the text")
    expect_error(crossprod(design_matrices(~w, con, table = "t", subset = x > 6 & w == 2)$x), "Column `x` has the text")
    expect_equal(nrow(design_matrices(~w, con, table = "t", subset = x > 6 & w == 1)$x), 3)

    ## In the SQL of a user, the check is at the operands: a value that the
    ## user compares with a text first is a number again.
    D <- fill("y", "NA")
    for (sql in c("y * 2", "w - Y", "-y", "(y) / 2", "exp(\"y\")", "round(w + 1, y)", "y > 2", "2 >= y", "w + coalesce(y, 0)",
                  "CAST(y AS REAL)", "s.\"y\" * 2", "\"s\".\"Y\" + w", "abs(s.\"y\")", "s.\"y\" > 2",
                  "CASE WHEN s.\"w\" > 0 THEN s.\"y\" ELSE 0 END * 2", "CASE WHEN w > 0 THEN y END * 2", "CASE WHEN w > 0 THEN y * 2 END", "NULLIF(y, 'none') * 2")) {
        expect_error(crossprod(D, DBI::SQL(sql)), "Column `y` has the text \"NA\"", ignore.case = TRUE, info = sql)
        expect_error(crossprod(D, weights = DBI::SQL(sql)), "Column `y` has the text \"NA\"", ignore.case = TRUE, info = sql)
    }
    v <- replace(d$y, 5L, 0)
    for (e in list(
        list("coalesce(NULLIF(y, 'NA'), 0) * 2", 2 * v), list("CASE WHEN y <> 'NA' THEN y * 2 ELSE 0 END", 2 * v),
        list("CASE typeof(y) WHEN 'text' THEN 0 ELSE y + 1 END", replace(v + 1, 5L, 0)),
        list("length(f || y) * 0 + w", d$w), list("(y = 'NA') + 0", replace(0 * v, 5L, 1)), list("w * 2", 2 * d$w)
    )) {
        used <- stats::complete.cases(d[c("x", "k")])
        expect_equal(crossprod(D, DBI::SQL(e[[1L]]))[1L], sum(e[[2L]][used]), info = e[[1L]])
    }
})
