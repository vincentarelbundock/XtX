## The SQL corpus shared with Python (inst/sql-corpus, test_sql_corpus.py): checked by results, never by the text of the SQL.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
library(XtX)
dir <- system.file("sql-corpus", package = "XtX")
if (!nzchar(dir)) {
    dir <- file.path("..", "sql-corpus")
}
lines <- function(file) {
    x <- readLines(file.path(dir, file), encoding = "UTF-8")
    x[nzchar(x) & !startsWith(x, "# ")]
}
cases <- function(file) strsplit(lines(file), " | ", fixed = TRUE)
source("helpers.R")
con <- test_con()
query <- function(sql) DBI::dbGetQuery(con, sql)
attempt <- function(x) tryCatch(x, error = function(e) data.frame(error = conditionMessage(e)))
for (x in lines("data.sql")) {
    DBI::dbExecute(con, x)
}

## the rows in one order, with 11 digits (NaN and NULL are both missing: SQLite has only one of them)
rows <- function(d) {
    cell <- function(v) ifelse(is.na(v), "NULL", if (is.character(v)) enc2utf8(v) else sprintf("%.11g", as.numeric(v)))
    sort(do.call(paste, c(lapply(unname(as.list(d)), cell), sep = "|")), method = "radix")
}

## xtx_sql_fuse(), xtx_sql_fusible(): a statement and its part of a shared one hold the same rows. A shared statement that
## fails is a failure here: xtx_fuse_send() would hide it, and run the parts one by one.
fuse <- function(sql, levels = integer()) .Call(XtX:::C_xtx_c_sql_fuse, sql, rep(list(levels), length(sql)), NULL)
x <- lines("fuse.txt")
for (g in split(x, cumsum(startsWith(x, "= ")))) {
    n <- as.integer(sub("^= ([0-9]+) .*", "\\1", g[1L]))
    lev <- if (startsWith(g[2L], "levels")) as.integer(strsplit(g[2L], " ")[[1L]][-1L]) else integer()
    sql <- g[startsWith(g, "SELECT") | startsWith(g, "WITH")]
    plan <- fuse(sql, lev)
    expect_identical(sum(!is.na(plan[[1L]])), n, info = g[1L])
    for (i in seq_along(sql)) {
        part <- plan[[2L]][[i]]
        if (!is.null(part)) {
            got <- attempt(XtX:::xtx_fuse_part(query(plan[[1L]][part[[1L]]]), part))
            expect_identical(rows(got), rows(query(sql[i])), info = g[1L])
        }
    }
}
for (x in cases("refuse.txt")) {
    expect_identical(.Call(XtX:::C_xtx_c_sql_fusible, x[2L], FALSE), x[1L] == "ok", info = x[1L])
    ## the check of a scan at the time it is queued reads only its base: the fusion must refuse the rest
    expect_identical(!all(is.na(fuse(rep(x[2L], 2L))[[1L]])), x[1L] == "ok", info = x[1L])
}

## The hosts: a request gives what it gives in memory. A call runs on a remote design, or (without `con`) on the same rows in memory.
run <- function(call, formula, frame, con = NULL, table = NULL) {
    remote <- !is.null(con)
    D <- if (remote) design_matrix(formula, con, table = table) else design_matrix(formula, frame)
    p <- length(colnames(D))
    f <- new.env()
    f$D <- D
    f$gram <- function(D, w = NULL) if (is.null(w)) crossprod(D) else crossprod(D, D * w)
    f$dot <- function(a, b) crossprod(a, b)
    f$sums <- function(D) colSums(D)
    f$statistic <- function(D, what, by, w = NULL) {
        design_statistic(D, what, by = if (remote) by else frame[[by]], weights = w)
    }
    f$mean <- function(y, by = NULL) design_statistic(if (remote) y else cbind(y), "mean", by = by)
    f$groups <- function(D, name) design_groups(D, if (remote) name else frame[name])
    f$cross <- function(D, a, b) as.matrix(crossprod(f$groups(D, a), f$groups(D, b)))
    f$within <- function(y, g) y - (if (remote) identity else drop)(g %*% f$mean(y, g))
    f$fitted <- function(D) D %*% (seq_len(p) / 8)
    f$quad <- function(D) quadratic_diagonal(D, diag(p) + 0.5)
    f$filter <- function(D, keep) D[keep, ]
    f$rows <- function(x) {
        if (remote) {
            x <- as.data.frame(x, keep = "id")
            x <- x[order(x$id), ncol(x)]
        }
        x
    }
    call <- str2lang(call)
    for (x in setdiff(all.vars(call), "D")) {
        assign(x, if (remote) eval(bquote(with(D, .(as.name(x))))) else as.numeric(frame[[x]]), envir = f)
    }
    eval(call, f)
}
## How many of the statements that were sent read a table, and whether that is allowed: at least one, and at most `limit`.
## The fixture's table is in an attached database: "xtx_test_1"."main"."obs".
reads <- function(sent, table) {
    sum(grepl(sprintf("FROM (\"[^\"]+\"[.])*\"?%s\\b", table), sent) & !grepl("LIMIT 0$|^DESCRIBE", sent))
}
allowed <- function(sent, table, limit) reads(sent, table) %in% seq_len(limit)
for (r in cases("requests.txt")) {
    table <- r[2L]
    formula <- as.formula(r[3L])
    ## (in memory, the keys that a double would round are text)
    frame <- query(sprintf("SELECT * REPLACE (CAST(big AS VARCHAR) AS big, CAST(dec AS DOUBLE) AS dec) FROM %s", table))
    want <- tryCatch(run(r[4L], formula, frame), error = conditionMessage)
    sent <- record_queries(got <- tryCatch(run(r[4L], formula, frame, con, table), error = conditionMessage))$log$sql
    same <- if (is.character(want)) {
        all(grepl("has missing values", c(got, want), fixed = TRUE))
    } else {
        is.numeric(got) &&
            identical(dim(as.matrix(got)), dim(as.matrix(want))) &&
            all(near_each(got, want, 1e-10)) &&
            (startsWith(r[4L], "rows(") || identical(rownames(got), rownames(want)))
    }
    if (length(r) == 6L && grepl("R", sub(":.*", "", r[6L]), fixed = TRUE)) {
        expect_false(same, info = paste(r[1L], "- it is right now: delete the known difference of R in requests.txt"))
    } else {
        expect_true(same, info = paste(c(r[1L], format(got)), collapse = " "))
    }
    limit <- as.integer(sub("/.*", "", r[5L]))
    expect_true(allowed(sent, table, limit), info = paste(c(r[1L], sent), collapse = "\n"))
}
## The count itself: nothing sent is not within a limit, and the same request twice is twice as many scans
twice <- record_queries({
    colSums(design_matrix(~x, con, table = "obs"))
    colSums(design_matrix(~x, con, table = "obs"))
})$log$sql
expect_identical(reads(twice, "obs"), 2L)
expect_false(allowed(twice, "obs", 1L))
expect_false(allowed(character(), "obs", 1L))
expect_false(allowed('SELECT 1 FROM "xtx_test_1"."main"."other"', "obs", 1L))

## Every name of a column is that column: odd names, and the keywords of DuckDB
words <- lines("names.txt")
words <- c(words, setdiff(query("SELECT DISTINCT keyword_name FROM duckdb_keywords() ORDER BY 1")[[1L]], tolower(words)))
i <- seq_along(words)
columns <- paste0(i, '::DOUBLE AS "', gsub('"', '""', words), '"', collapse = ", ")
DBI::dbExecute(con, paste("CREATE TABLE names AS SELECT", columns))
D <- design_matrix(reformulate(sprintf("`%s`", words), intercept = FALSE), con, table = "names")
expect_equal(unname(colSums(D)), as.numeric(i))
expect_identical(gsub("`", "", colnames(D)), words)

## xtx_sql_translate(): DuckDB and another database give the same rows (the servers: see test_dialects.R)
server <- function(package, driver, variable) {
    args <- Sys.getenv(variable)
    if (nzchar(args)) {
        ## (a server that is named must be tested: without its driver, an error)
        eval(str2lang(sprintf("DBI::dbConnect(getExportedValue(\"%s\", \"%s\")(), %s)", package, driver, args)))
    }
}
others <- list(
    sqlite = if (requireNamespace("RSQLite", quietly = TRUE)) DBI::dbConnect(RSQLite::SQLite(), ":memory:"),
    postgres = server("RPostgres", "Postgres", "XTX_TEST_R_POSTGRES"),
    mysql = server("RMariaDB", "MariaDB", "XTX_TEST_R_MYSQL"),
    mariadb = server("RMariaDB", "MariaDB", "XTX_TEST_R_MARIADB")
)
for (db in names(others)) {
    other <- others[[db]]
    if (is.null(other)) {
        next
    }
    DBI::dbWriteTable(other, "xtx_t", query("SELECT * FROM xtx_t"), overwrite = TRUE)
    for (x in cases("translate.txt")) {
        if (grepl("Infinity", x[2L]) && db %in% c("mysql", "mariadb")) {
            next
        }
        text <- .Call(XtX:::C_xtx_c_sql_translate, db, enc2utf8(x[2L]), c("b", "f", "flag"), "btb")
        got <- attempt(DBI::dbGetQuery(other, text))
        expect_identical(rows(got), rows(query(x[2L])), info = paste(db, x[1L], text))
    }
    DBI::dbRemoveTable(other, "xtx_t")
    DBI::dbDisconnect(other)
}
test_con_done(con)
