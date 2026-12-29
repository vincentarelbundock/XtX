## Diagnostic probes, run against an installed checkout. Report each divergence
## independently so one known failure does not hide the others.
library(XtX)

check <- function(label, result, want) {
    got <- tryCatch(as.numeric(result), error = function(e) conditionMessage(e))
    ok <- is.numeric(got) && isTRUE(all.equal(got, want, tolerance = 1e-12, scale = 1))
    cat(if (ok) "PASS" else "DIFF", label, "observed", got, "expected", want, "\n")
}

probe <- function() {
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    old <- options(xtx.remote_compress = FALSE)
    on.exit(options(old), add = TRUE)
    print(packageVersion("duckdb"))

    d <- data.frame(x = 1:4, rowid = c(1, NA, 3, 4))
    DBI::dbWriteTable(con, "batch", d)
    shift <- function(x) x + 1
    check("batch row count", nrow(design_matrix(~ shift(x), con, table = "batch")), 4)
    local({
        log <- shift
        check("masked log", crossprod(design_matrix(~ log(x), con, table = "batch"))[1, 2], 14)
    })

    fn <- function(x) cbind(x, suppressWarnings(log(x)))
    fit <- design_matrix(~ fn(x), d)
    DBI::dbWriteTable(con, "score", data.frame(x = c(1L, -1L, 3L, 4L)))
    D <- design_matrix(fit, con, table = "score")
    check("unaffected Gram entry", crossprod(D)[2, 2], 27)
    check("unaffected sum", colSums(D)[2], 7)

    DBI::dbWriteTable(con, "powers", data.frame(x = c(1, NaN, NA, -1)))
    check("zero exponent", nrow(design_matrix(~ I(x^0), con, table = "powers", na.action = na.omit)), 4)

    DBI::dbWriteTable(con, "magnitudes", data.frame(a = rep(1e200, 5), b = 1e-200))
    DBI::dbWriteTable(con, "pairs", data.frame(x = rep(1e200, 2), z = 1e-200, w = 1e-200))
    for (mode in c(FALSE, TRUE)) {
        options(xtx.remote_compress = mode)
        X <- design_matrix(~ 0 + a, con, table = "magnitudes")
        Y <- design_matrix(~ 0 + a:b, con, table = "magnitudes")
        check(paste("interaction, compression", mode), crossprod(Y), 5)
        check(paste("weighted response / 1e-200, compression", mode), crossprod("b" * X, "b") / 1e-200, 5)
        check(paste("scaled Gram, compression", mode), crossprod("b" * X), 5)
        Z <- design_matrix(~ 0 + x + z, con, table = "pairs")
        gram <- crossprod(Z, "w" * Z)
        check(paste("off-diagonals / 1e-200, compression", mode), c(gram[1, 2], gram[2, 1]) / 1e-200, c(2, 2))
    }
}
probe()

## Measure expansion without submitting the query.
e <- quote(x)
for (depth in 1:5) {
    e <- call("log1p", e)
    sql <- XtX:::xtx_sql_num(e, c(x = "double"), DBI::ANSI())$sql
    cat(depth, "nested log1p calls,", nchar(sql, type = "bytes"), "SQL bytes\n")
}
