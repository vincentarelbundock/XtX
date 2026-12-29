## The cases of the remote golden corpus (see README.md): sourced by make.R
## (which writes the corpus) and by inst/tinytest/test_remote_golden.R (which
## compares with it). Needs XtX, DBI and duckdb.

## The data, from integer arithmetic only (no random numbers, so the same on
## every platform); every value is exact in binary floating point.
golden_data <- function(n = 24L) {
    i <- seq_len(n) - 1L
    x1 <- (i * 7L) %% 4L + 1
    d <- data.frame(
        y = 0.25 * ((i * 13L) %% 17L) + x1,
        y2 = 0.5 * ((i * 11L) %% 7L),
        x1 = x1,
        x2 = 0.5 + ((i * 5L) %% 9L) / 2,
        f1 = c("a", "b", "c")[i %% 3L + 1L],
        f2 = c("u", "v")[(i %/% 3L) %% 2L + 1L],
        f3 = c("p", "q", "r", "s")[(i %/% 2L + i) %% 4L + 1L],
        f4 = c("k", "l", "m", "n", "o")[(i * 3L) %% 5L + 1L],
        lg = (i %% 5L) < 2L,
        w = 0.5 + (i %% 4L) / 2,
        g = i %% 4L,
        stringsAsFactors = FALSE
    )
    d
}

## The table `d` of the corpus, in the DuckDB connection `con`, from data.csv
## (the Python prototype reads the same file).
golden_table <- function(con, dir) {
    DBI::dbExecute(con, "DROP TABLE IF EXISTS d")
    DBI::dbExecute(
        con,
        sprintf(
            paste(
                "CREATE TABLE d AS SELECT * FROM read_csv('%s', header = true, columns = {'y': 'DOUBLE', 'y2': 'DOUBLE',",
                "'x1': 'DOUBLE', 'x2': 'DOUBLE', 'f1': 'VARCHAR', 'f2': 'VARCHAR', 'f3': 'VARCHAR', 'f4': 'VARCHAR', 'lg': 'BOOLEAN',",
                "'w': 'DOUBLE', 'g': 'INTEGER'})"
            ),
            file.path(dir, "data.csv")
        )
    )
}

## name, formula, operation, arguments. Operations: "moments"
## (xtx_sql_moments(): ys, w, wy, compress) and "colsums" (xtx_sql_colsums():
## group, w, mean, compress). compress = TRUE asks for the compressed scan.
golden_cases <- list(
    list(name = "numeric", formula = y ~ x1 + x2, op = "moments", ys = "s.y"),
    list(name = "one_factor", formula = y ~ f1 + x1, op = "moments", ys = "s.y"),
    list(name = "interaction", formula = y ~ f1 * f2, op = "moments", ys = "s.y"),
    list(name = "three_factors", formula = y ~ f1 + f2 + f3 + x1, op = "moments", ys = "s.y"),
    list(name = "grouping_sets", formula = y ~ f1 + f2 + f3 + f4, op = "moments", ys = "s.y"),
    list(name = "factor_x_num", formula = y ~ f1 * x1, op = "moments", ys = "s.y"),
    list(name = "logical", formula = y ~ lg + x2, op = "moments", ys = "s.y"),
    list(name = "expressions", formula = y ~ log(x2) + I(x1^2) + sqrt(x2), op = "moments", ys = "s.y"),
    list(name = "weights", formula = y ~ f1 + x1, op = "moments", ys = "s.y", w = "s.w"),
    list(name = "two_responses", formula = y ~ f1 + x1, op = "moments", ys = c("s.y", "s.y2")),
    list(name = "wy", formula = y ~ f1 * x1, op = "moments", ys = "s.y", w = "s.w", wy = "s.w"),
    list(name = "compressed", formula = y ~ f1 + x1, op = "moments", ys = "s.y", compress = TRUE),
    list(
        name = "compressed_w",
        formula = y ~ f1 * f2 + x1,
        op = "moments",
        ys = c("s.y", "s.y2"),
        w = "s.w",
        compress = TRUE
    ),
    list(name = "colsums_group", formula = y ~ f1 + x1, op = "colsums", group = "s.g"),
    list(name = "colsums_mean_w", formula = y ~ f1 * x1, op = "colsums", w = "s.w", mean = TRUE)
)

## Runs a case on `con` (the table d loaded): returns the spec and request
## (lists), the statements sent while building the design (`setup`) and by
## the product (`scan`), and the products (`values`: a list of matrices).
golden_run <- function(case, con) {
    log <- new.env()
    op <- options(xtx.sql_log = log, xtx.remote_compress = FALSE, xtx.threads = 1L)
    on.exit(options(op))
    D <- suppressMessages(design_matrix(case$formula, con, table = "d", engine = "sql"))
    ## Separate deferred level discovery and forced compression sizing
    ## from the scans that a design rebuilt from its spec will execute.
    colnames(D)
    if (isTRUE(case$compress)) nrow(D)
    setup <- as.character(log$sql)
    log$sql <- character()
    compress <- isTRUE(case$compress)
    options(xtx.remote_compress = if (compress) TRUE else FALSE)
    cap <- if (compress) XtX:::xtx_compress_cap(D, op = "products")
    if (case$op == "moments") {
        req <- XtX:::xtx_remote_request("moments", ys = case$ys, w = case$w, wy = case$wy, cap = cap)
        m <- XtX:::xtx_remote_moments(D, case$ys, case$w, wy = case$wy)
        values <- list(xtx = m$xtx, xty = m$xty, yty = m$yty, n = m$n, sumw = m$sumw)
    } else {
        req <- XtX:::xtx_remote_request("colsums", group = case$group, w = case$w, mean = isTRUE(case$mean), cap = cap)
        s <- XtX:::xtx_sql_colsums(D, case$group, case$w, isTRUE(case$mean), cap = cap)
        values <- if (is.list(s)) list(sums = s$sums, keys = s$keys) else list(sums = s)
    }
    list(spec = XtX:::xtx_remote_describe(D), request = req, setup = setup, scan = log$sql, values = values, D = D)
}
