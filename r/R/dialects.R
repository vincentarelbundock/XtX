## Remote designs on databases other than DuckDB (the R side of
## core/dialect.c). Every statement is written in DuckDB's SQL. The
## connection of another database is held as an `xtx_db`, a list with the DBI
## connection (`con`), the name of its SQL (`dialect`) and the names of its
## Boolean, text and numeric columns (`state$cols`, with "b", "t" or "n" for
## each in `state$kinds`), and the functions below, which stand for
## those of DBI everywhere in the package, translate each statement just
## before it is sent. With a DuckDB connection they are DBI's functions.

xtx_db_dialect <- function(con) {
    classes <- c(
        PqConnection = "postgres", PostgreSQLConnection = "postgres", RedshiftConnection = "postgres",
        SQLiteConnection = "sqlite", AthenaConnection = "trino", PrestoConnection = "trino",
        BigQueryConnection = "bigquery", spark_connection = "spark"
    )
    known <- classes[inherits(con, names(classes), which = TRUE) > 0L]
    if (length(known)) {
        return(known[[1L]])
    }
    if (inherits(con, c("MariaDBConnection", "MySQLConnection"))) {
        version <- DBI::dbGetQuery(con, "SELECT VERSION() AS v")$v
        return(if (grepl("mariadb", version, ignore.case = TRUE)) "mariadb" else "mysql")
    }
    if (!inherits(con, "DBIConnection")) {
        stop("Remote designs need a DBI connection or paths of Parquet files.", call. = FALSE)
    }
    ## odbc and others give the name of the database
    info <- tryCatch(DBI::dbGetInfo(con), error = function(e) NULL)
    dbms <- tolower(paste(info[["dbms.name"]], collapse = " "))
    if (grepl("sql server", dbms, fixed = TRUE)) {
        stop("Remote designs do not support SQL Server.", call. = FALSE)
    }
    names <- c(
        postgres = "postgres", redshift = "postgres", sqlite = "sqlite",
        mariadb = "mariadb", mysql = "mysql", spark = "spark", databricks = "spark", athena = "trino",
        trino = "trino", presto = "trino", bigquery = "bigquery"
    )
    for (nm in names(names)) {
        if (grepl(nm, dbms, fixed = TRUE)) {
            return(names[[nm]])
        }
    }
    stop(sprintf("Remote designs do not know the SQL of a connection of class `%s`.", class(con)[1L]), call. = FALSE)
}

xtx_db <- function(con) {
    if (inherits(con, "duckdb_connection")) {
        return(con)
    }
    state <- new.env(parent = emptyenv())
    state$cols <- character()
    state$kinds <- ""
    structure(list(con = con, dialect = xtx_db_dialect(con), state = state), class = "xtx_db")
}

xtx_is_db <- function(con) inherits(con, "xtx_db")

## The connection of the user.
xtx_db_raw <- function(con) if (xtx_is_db(con)) con$con else con

xtx_db_sql <- function(con, sql) {
    if (!xtx_is_db(con)) {
        return(sql)
    }
    .Call(C_xtx_c_sql_translate, con$dialect, enc2utf8(as.character(sql)), con$state$cols, con$state$kinds)
}

## 64-bit integers (counts, in most databases) as doubles, as from DuckDB.
xtx_db_columns <- function(d) {
    for (j in which(vapply(d, inherits, NA, "integer64"))) {
        d[[j]] <- if (nrow(d)) as.double(as.character(d[[j]])) else double()
    }
    d
}

## The database refuses a missing group key that only it reads, in a join or a
## product: the error of the other statements, from the name in its message.
## SQLite refuses text in a numeric column (put_from() in core/dialect.c). And
## D %*% b refuses a level that the design does not know (xtx_sqlpred_strict()
## in core/xtx_core.h); MySQL and MariaDB have no error with a text of ours.
## A driver only says that a closed connection is not valid.
xtx_db_run <- function(con, expr) {
    withCallingHandlers(expr, error = function(e) {
        if (!isTRUE(tryCatch(xtx_db_valid(con), error = function(e) FALSE))) {
            stop("The connection of this remote data is closed, or comes from another R session (readRDS()): ",
                 "make the design again on an open connection.", call. = FALSE)
        }
        found <- function(pattern) regmatches(conditionMessage(e), regexec(pattern, conditionMessage(e)))[[1L]]
        key <- found("the grouping variable `(.*)` has missing values")
        if (length(key)) stop(xtx_groups_na_msg(key[2L]), call. = FALSE)
        text <- found("Column `.* for a missing value")
        if (length(text)) stop(text, ".", call. = FALSE)
        new <- found("new level of `([^`]*)`: ([^\n]*)") # (some databases quote the message)
        if (length(new)) stop(xtx_changed_msg(new[2L], sub("[\"'] *$", "", new[3L])), call. = FALSE)
        if (grepl("exp\\(1001\\)", conditionMessage(e), ignore.case = TRUE)) {
            stop("A factor has a value that is not one of its levels: the data changed after the design read them. ",
                 "Make the design again.", call. = FALSE)
        }
    })
}

xtx_db_get <- function(con, sql) {
    trace <- xtx_graph_context$inspect
    if (!is.null(trace) && !trace$analyze) stop("Preview requires metadata.", call. = FALSE)
    stmt <- xtx_db_sql(con, sql)
    ## A driver's error formatter may ask for the shape of a lazy argument
    ## while this same connection is still executing the failed query.
    previous <- xtx_graph_context$busy
    xtx_graph_context$busy <- con
    on.exit(xtx_graph_context$busy <- previous)
    result <- xtx_db_run(con, DBI::dbGetQuery(xtx_db_raw(con), stmt))
    if (!is.null(trace)) xtx_trace_statement(trace, stmt, result)
    if (xtx_is_db(con)) xtx_db_columns(result) else result
}

xtx_db_execute <- function(con, sql) {
    trace <- xtx_graph_context$inspect
    if (!is.null(trace) && !trace$analyze) stop("Cannot write in a preview.", call. = FALSE)
    stmt <- xtx_db_sql(con, sql)
    result <- xtx_db_run(con, DBI::dbExecute(xtx_db_raw(con), stmt))
    if (!is.null(trace)) xtx_trace_statement(trace, stmt)
    result
}

xtx_db_quote <- function(con, x) {
    if (inherits(x, "SQL")) return(x)
    DBI::SQL(if (inherits(x, "Id")) paste(xtx_qi(con, x@name), collapse = ".") else xtx_qi(con, x))
}

## Keep literal dots inside the components of DBI::Id(). For a plain
## string, schema.table is shorthand on translated connections.
xtx_db_table <- function(con, table) {
    if (!xtx_is_db(con)) return(as.character(xtx_db_quote(con, table)))
    parts <- if (inherits(table, "Id")) unname(table@name) else strsplit(table, ".", fixed = TRUE)[[1L]]
    if (con$dialect == "sqlite" && length(parts) == 1L) {
        ## Even a quoted table name can be shadowed by a CTE. Follow
        ## SQLite's search order: temp, main, then attached databases.
        sql <- sprintf(
            paste(
                "SELECT d.name AS db FROM pragma_database_list AS d",
                "WHERE EXISTS (SELECT 1 FROM pragma_table_info(%s, d.name))",
                "ORDER BY d.seq = 1 DESC, d.seq LIMIT 1"
            ),
            xtx_db_string(con, parts)
        )
        schema <- xtx_db_get(con, sql)$db
        if (length(schema)) parts <- c(schema, parts)
    }
    paste(xtx_db_quote(con, parts), collapse = ".")
}

xtx_db_string <- function(con, x) {
    if (!xtx_is_db(con)) {
        return(DBI::dbQuoteString(con, x))
    }
    DBI::SQL(ifelse(is.na(x), "NULL", paste0("'", gsub("'", "''", enc2utf8(x), fixed = TRUE), "'")))
}

xtx_db_valid <- function(con) DBI::dbIsValid(xtx_db_raw(con))

## For what only DuckDB has.
xtx_db_only <- function(con, what) {
    if (xtx_is_db(con)) {
        stop(sprintf("%s needs a DuckDB connection.", what), call. = FALSE)
    }
}

## The source of a remote design on a table or view ("table", "schema.table")
## of another database: the prototype (no rows), as xtx_source() makes it.
xtx_db_proto <- function(con, select) {
    proto <- xtx_db_get(con, xtx_sql_fn("schema", select))
    if (con$dialect == "sqlite") {
        ## An expression in a view or in CREATE TABLE AS makes a column without
        ## a declared type, logical in a result with no rows. Its type is that
        ## of its first value, as in Python.
        for (x in names(proto)[vapply(proto, is.logical, NA)]) {
            type <- xtx_db_get(con, .Call(C_xtx_c_sql_text, "first_type", list(select, x)))$type
            proto[[x]] <- switch(if (length(type)) type else "real",
                                 text = character(), integer = integer(), blob = I(list()), double())
        }
    }
    kind <- function(v) if (is.logical(v)) "b" else if (is.character(v)) "t" else if (is.numeric(v)) "n" else ""
    kinds <- vapply(proto, kind, "")
    con$state$cols <- names(proto)[nzchar(kinds)]
    con$state$kinds <- paste(kinds, collapse = "")
    proto
}
