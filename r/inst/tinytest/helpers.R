# Shared helpers for the tests (sourced by each test file).
#
# Test tiers. On CRAN only test_cran.R runs (every exported function once,
# in memory, on one thread): every other file starts with
#   if (!at_home()) exit_file("at home only: not run on CRAN")
# and tests/tinytest.R (R CMD check) runs the files at home only when
# R_NOT_CRAN (or NOT_CRAN) is "true" or XTX_TESTS is set. tinytest's
# run_test_dir() and run_test_file() are at home by default; test_package()
# is not: tinytest::test_package("XtX", at_home = TRUE).
# At home (quick iterations, CI) the suite runs a fast tier by default:
# every feature in memory and on a DuckDB table (the SQL
# backend). XTX_TESTS=full runs the full tier: also on Parquet
# files, every case of the parity loops remotely (all fixed-effect cases), the random-formula sweeps at full length and the
# slow regression tests. Run it before every merge, the files in parallel
# (4 worker processes, each limited to a share of the threads):
#   XTX_TESTS=full Rscript -e 'cl <- parallel::makeCluster(4); invisible(parallel::clusterEvalQ(cl, { library(XtX); options(xtx.threads = max(1L, parallel::detectCores() %/% 4L)) })); tinytest::run_test_dir(normalizePath("inst/tinytest"), cluster = cl)'
# or one file after another (slower):
#   XTX_TESTS=full Rscript -e 'tinytest::run_test_dir("inst/tinytest")'
# tests/tinytest.R (R CMD check, at home) runs the files in parallel the same way;
# see there for the number of processes (XTX_TEST_NCPU).
# Files shorten their loops with `full_tests` and `remote_modes`; a file
# that only belongs to the full tier starts with
#   if (!full_tests) exit_file("full tier only: set XTX_TESTS=full")
full_tests <- identical(Sys.getenv("XTX_TESTS"), "full")
# remote data sources a test runs on: a DuckDB table, plus Parquet in full
remote_modes <- if (full_tests) c("sql", "parquet") else "sql"

# The output of R code in a new process, with the packages of this one. `env`: environment variables, set here for the
# call (the argument of system2() for them does nothing on Windows).
new_process <- function(code, env = character()) {
    env <- c(env, R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep))
    old <- Sys.getenv(names(env), NA)
    on.exit(for (nm in names(old)) if (is.na(old[[nm]])) Sys.unsetenv(nm) else do.call(Sys.setenv, as.list(old[nm])))
    do.call(Sys.setenv, as.list(env))
    file <- tempfile(fileext = ".R")
    on.exit(unlink(file), add = TRUE)
    writeLines(code, file)
    suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), shQuote(file), stdout = TRUE, stderr = TRUE))
}

# Shared DuckDB fixture. test_con() returns the one in-memory DuckDB
# connection of this R process (opened on first use, closed when the process
# exits), switched to a new, empty database (ATTACH ':memory:'; USE), so the
# tables a file writes (d, nd, ...) never meet those of another file run
# earlier in the same process. Each call starts a new database and drops the
# previous one, also when a file stopped before test_con_done(con), which
# switches back and drops it, with the temporary tables (the package's, named
# per process, in the connection's temp catalog). A
# file that needs a connection of its own (test_query_counts.R counts every
# statement) opens one with DBI::dbConnect().
if (!exists(".xtx_test_db", envir = globalenv(), inherits = FALSE)) {
    assign(".xtx_test_db", new.env(), envir = globalenv())
    reg.finalizer(
        get(".xtx_test_db", envir = globalenv()),
        function(e) {
            if (!is.null(e$con) && DBI::dbIsValid(e$con)) DBI::dbDisconnect(e$con)
        },
        onexit = TRUE
    )
}
test_con <- function() {
    st <- get(".xtx_test_db", envir = globalenv())
    if (is.null(st$con) || !DBI::dbIsValid(st$con)) {
        st$con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
        st$home <- DBI::dbGetQuery(st$con, "SELECT current_database() AS db")$db
        st$db <- NULL
        st$i <- 0L
    }
    test_con_done(st$con)
    st$i <- st$i + 1L
    st$db <- sprintf("xtx_test_%d", st$i)
    DBI::dbExecute(st$con, sprintf("ATTACH ':memory:' AS %s", st$db))
    DBI::dbExecute(st$con, sprintf("USE %s", st$db))
    st$con
}
test_con_done <- function(con) {
    st <- get(".xtx_test_db", envir = globalenv())
    if (is.null(st$db)) {
        return(invisible())
    }
    DBI::dbExecute(con, sprintf("USE %s", DBI::dbQuoteIdentifier(con, st$home)))
    DBI::dbExecute(con, sprintf("DETACH DATABASE IF EXISTS %s", st$db))
    st$db <- NULL
    ## temporary tables hold data: drop the file's (temporary views are only
    ## queries; data frames registered with duckdb_register() stay)
    tmp <- DBI::dbGetQuery(con, "SELECT table_name FROM duckdb_tables() WHERE temporary")$table_name
    for (tn in tmp) {
        DBI::dbExecute(con, sprintf("DROP TABLE IF EXISTS temp.main.%s", DBI::dbQuoteIdentifier(con, tn)))
    }
    invisible()
}

# Exact values, including the sign of zero. The defaults of identical()
# distinguish NA from NaN but ignore their payloads and attribute storage
# order. Attribute names and values, including ordered dimnames, still count.
strict_identical <- function(a, b) {
    identical(a, b, num.eq = FALSE)
}

# Compare independently accumulated sums for ordinary-range fixtures.
# Each path has error at most gamma(k) M, where M sums absolute terms,
# gamma(k) = ku/(1-ku) and u is unit roundoff. Allow four more operations
# per term for products and a final division. M is itself rounded, so use
# 2 gamma(k) / (1 - gamma(k)) times its estimate. A structural zero still
# requires zero. Severe cancellation and range limits need known answers.
within_roundoff <- function(got, ref) {
    if (!identical(dim(got), dim(ref$value)) || length(got) != length(ref$value)) return(FALSE)
    a <- as.vector(got)
    b <- as.vector(ref$value)
    bad <- !is.finite(a) | !is.finite(b)
    either <- if (is.null(ref$either)) logical(length(b)) else as.vector(ref$either)
    if (!all(is.na(a[either]) & is.na(b[either]))) return(FALSE)
    known <- bad & !either
    if (any(known) && !identical(a[known], b[known])) return(FALSE)
    M <- as.vector(ref$absolute)
    t <- (ref$terms + 4) * (.Machine$double.eps / 2)
    length(t) == 1L && ref$terms >= 0 && t < 0.5 &&
        length(M) == length(b) && all(is.finite(M[!bad]) & M[!bad] >= 0) &&
        all(abs(a[!bad] - b[!bad]) <= (2 * t / (1 - 2 * t)) * M[!bad])
}

# Whether `got` has the attributes of the exact sums `want`, and each finite cell lies within the bound of its class in
# notes/architecture/ARITHMETIC.md. `mass`: the sums of the magnitudes of the terms. `c`: 520 for numeric by numeric,
# 2 for a level or a group by a numeric, 0 for levels and sums of one operand, the additions of a row for a projection
# (ncol(X)) and for a quadratic form (2 * ncol(X)). `n` and `largest`: the rows of the pass and its largest term, for the
# second-order error (a projection has none: n = 0). `under`: what partial products that are subnormal can lose. A cell
# that is not finite must be that of `want`, also one whose bound overflows, and a cell without mass must be zero.
within_contract <- function(got, want, mass, c = 520, n = 0, largest = max(mass), under = 0) {
    u <- 2^-53
    if (!identical(attributes(got), attributes(want)) || length(got) != length(want)) return(FALSE)
    got <- as.vector(got)
    want <- as.vector(want)
    second <- if (n > 0) 16 * n^3 * u^2 * largest else 0
    bound <- u * abs(want) + c * u * as.vector(mass) + second + under
    exact <- !is.finite(want) | !is.finite(bound)
    identical(got[exact], want[exact]) && isTRUE(all(abs(got[!exact] - want[!exact]) <= bound[!exact]))
}

product_reference <- function(X, B) {
    list(value = X %*% B, absolute = abs(X) %*% abs(B), terms = ncol(X))
}

quad_reference <- function(X, V) {
    list(value = rowSums((X %*% V) * X),
         absolute = rowSums((abs(X) %*% abs(V)) * abs(X)), terms = ncol(X)^2)
}

# Which values of `got` are those of `want`: within `tol` times the larger of |want| and `least` for the finite ones, and
# the same infinity or a missing value (NA or NaN) for the others. FALSE when the lengths differ. (A tolerance that is
# a multiple of an infinite value would accept any number.)
near_each <- function(got, want, tol, least = 0) {
    got <- as.numeric(got)
    want <- as.numeric(want)
    if (length(got) != length(want)) {
        return(FALSE)
    }
    ok <- abs(got - want) <= tol * pmax(least, abs(want))
    infinite <- is.infinite(got) | is.infinite(want)
    ok[infinite] <- (got == want)[infinite]
    missing <- is.na(got) | is.na(want)
    ok[missing] <- (is.na(got) & is.na(want))[missing]
    ok
}

# Ordinary local algebra follows base R even when NA and NaN occur
# together. near_each checks the missing positions and signed infinities.
same_numbers <- function(got, want, tol = 1e-10) {
    identical(dim(got), dim(want)) &&
        identical(is.nan(as.numeric(got)), is.nan(as.numeric(want))) &&
        all(near_each(got, want, tol, least = 1))
}

# For observed keys in sorted order. Entries already include row scales.
# `either`: sums of both NA and NaN (or Inf - Inf), where R does not say which
# is left (?NA). On Windows rowsum() itself gives one for a plain vector and the
# other for the same numbers in one of R's wrappers.
group_reference <- function(X, key, mean = FALSE) {
    some <- function(at) rowsum(array(as.numeric(at), dim(X)), key) > 0
    either <- some(is.na(X) & !is.nan(X)) & (some(is.nan(X)) | (some(X %in% Inf) & some(X %in% -Inf)))
    counts <- as.vector(table(key))
    divisor <- if (mean) counts else 1
    list(value = rowsum(X, key) / divisor, absolute = rowsum(abs(X), key) / divisor,
         terms = max(counts), either = either)
}

# Run f(), collecting warnings and the error message, if any.
capture <- function(f) {
    w <- character()
    v <- withCallingHandlers(
        tryCatch(f(), error = function(e) structure(list(msg = conditionMessage(e)), class = "captured_error")),
        warning = function(cond) {
            w <<- c(w, conditionMessage(cond))
            invokeRestart("muffleWarning")
        }
    )
    list(value = v, warnings = w)
}

same_outcome <- function(a, b) {
    if (inherits(a$value, "captured_error") || inherits(b$value, "captured_error")) {
        return(
            inherits(a$value, "captured_error") &&
                inherits(b$value, "captured_error") &&
                identical(a$value$msg, b$value$msg) &&
                identical(a$warnings, b$warnings)
        )
    }
    strict_identical(a$value, b$value) && identical(a$warnings, b$warnings)
}

# Random data with awkward values.
fuzz_data <- function(n, special = TRUE, na = FALSE) {
    num <- function() {
        x <- rnorm(n)
        if (special && n >= 6) {
            x[sample(n, 4)] <- sample(c(-0, Inf, -Inf, 0, 1e300, -1e-300), 4)
        }
        if (na && n >= 3) {
            x[sample(n, 1)] <- sample(c(NA, NaN), 1)
        }
        x
    }
    fac <- function(k) {
        lev <- letters[seq_len(k)]
        x <- sample(lev, n, TRUE)
        ## level order that is not alphabetical, and sometimes a level
        ## that never occurs (the bugs found in Rfast and mdl)
        if (stats::runif(1) < 0.5) {
            lev <- sample(lev)
        }
        if (stats::runif(1) < 0.3) {
            lev <- append(lev, "zz", after = sample(0:k, 1))
        }
        f <- factor(x, levels = lev)
        if (na && n >= 3) {
            f[sample(n, 1)] <- NA
        }
        f
    }
    d <- data.frame(
        y = rnorm(n),
        x1 = num(),
        x2 = num(),
        i1 = sample(-3:3, n, TRUE),
        f1 = fac(3),
        f2 = fac(4),
        o1 = factor(sample(c("lo", "mid", "hi"), n, TRUE), levels = c("lo", "mid", "hi"), ordered = TRUE),
        ch = sample(c("u", "v", "w"), n, TRUE),
        lg = sample(c(TRUE, FALSE), n, TRUE),
        stringsAsFactors = FALSE
    )
    if (na && n >= 3) {
        d$lg[sample(n, 1)] <- NA
    }
    d$m <- I(matrix(rnorm(2 * n), n, 2, dimnames = list(NULL, c("a", "b"))))
    d$z <- runif(n, 1, 2)
    if (stats::runif(1) < 0.3) {
        rownames(d) <- paste0("r", sample(1e6, n))
    }
    d
}

fuzz_terms <- c(
    "x1",
    "x2",
    "i1",
    "f1",
    "f2",
    "o1",
    "ch",
    "lg",
    "m",
    "poly(z, 2)",
    "I(x2^2)",
    "log(z)",
    "splines::ns(z, 3)",
    "y"
)

fuzz_formula <- function(response = TRUE) {
    k <- sample(1:3, 1)
    tm <- sample(fuzz_terms, k)
    ops <- sample(c(" + ", " * ", ":", " + ", " %in% "), max(0, k - 1), TRUE)
    rhs <- tm[1]
    if (k > 1) {
        for (j in 2:k) {
            rhs <- paste0(rhs, ops[j - 1], tm[j])
        }
    }
    if (stats::runif(1) < 0.15) {
        rhs <- paste0("(", rhs, ")^2")
    }
    if (stats::runif(1) < 0.25) {
        rhs <- paste0("0 + ", rhs)
    }
    if (stats::runif(1) < 0.05) {
        rhs <- sample(c("1", "0 + f1", "-1 + x1"), 1)
    }
    stats::as.formula(paste(if (response) "y" else "", "~", rhs), env = globalenv())
}

fuzz_contrasts <- function(d) {
    if (stats::runif(1) < 0.6) {
        return(NULL)
    }
    pool <- list(
        f1 = "contr.sum",
        f2 = sample(c("contr.helmert", "contr.sum"), 1),
        o1 = "contr.treatment",
        ch = "contr.SAS",
        lg = "contr.sum"
    )
    keep <- sample(names(pool), sample(1:3, 1))
    out <- pool[keep]
    if ("f2" %in% keep && stats::runif(1) < 0.5) {
        out$f2 <- stats::contr.poly(nlevels(d$f2))
    }
    out
}


# What an expression sends to the database and what comes back: every call
# of DBI::dbGetQuery, dbExecute, dbSendQuery, dbSendStatement, dbWriteTable,
# dbAppendTable and duckdb::duckdb_register, wherever it comes from (the
# package's xtx_query() and xtx_execute() end in the first two; the option
# xtx.remote_debug only sees those). A call made while another traced call
# runs (a DBI method built on another generic) is not recorded again.
# Returns list(value, count = statements, log = one row per statement: `fn`,
# `sql` (the statement, or the name of the table written), `rows` and `cols`
# of the result fetched (0 for a statement that returns none) and
# `up_rows`, `up_cols` of the data sent (dbWriteTable, dbAppendTable,
# duckdb_register), fetched = sum(rows * cols), max_rows = the most rows
# of one result). The functions are untraced on exit, even on error.
record_queries <- function(expr) {
    state <- new.env()
    state$depth <- 0L
    state$log <- list()
    enter <- function() state$depth <- state$depth + 1L
    leave <- function(fn, frame, value) {
        state$depth <- state$depth - 1L
        if (state$depth > 0L) {
            return(invisible())
        }
        arg <- function(nm) tryCatch(get(nm, envir = frame, inherits = FALSE), error = function(e) NULL)
        sql <- arg("statement") %||% arg("name")
        sql <- if (is.character(sql) || inherits(sql, "SQL")) {
            paste(as.character(sql), collapse = " ")
        } else {
            NA_character_
        }
        up <- if (fn %in% c("dbWriteTable", "dbAppendTable")) {
            arg("value")
        } else if (fn == "duckdb_register") {
            arg("df")
        }
        got <- if (fn == "dbGetQuery" && is.data.frame(value)) dim(value) else c(0L, 0L)
        state$log[[length(state$log) + 1L]] <- data.frame(
            fn = fn,
            sql = sql,
            rows = got[1L],
            cols = got[2L],
            up_rows = if (is.data.frame(up)) nrow(up) else 0L,
            up_cols = if (is.data.frame(up)) ncol(up) else 0L,
            stringsAsFactors = FALSE
        )
        invisible()
    }
    `%||%` <- function(a, b) if (is.null(a)) b else a
    fns <- list(
        DBI = c("dbGetQuery", "dbExecute", "dbSendQuery", "dbSendStatement", "dbWriteTable", "dbAppendTable"),
        duckdb = "duckdb_register"
    )
    traced <- list()
    on.exit(
        for (t in traced) {
            suppressMessages(untrace(t[[2]], where = asNamespace(t[[1]])))
        }
    )
    for (pkg in names(fns)) {
        for (f in fns[[pkg]]) {
            ## (the exit call is evaluated in the frame of the traced function:
            ## its arguments and its value)
            suppressMessages(trace(
                f,
                tracer = as.call(list(enter)),
                exit = as.call(list(leave, f, quote(environment()), quote(returnValue()))),
                print = FALSE,
                where = asNamespace(pkg)
            ))
            traced[[length(traced) + 1L]] <- list(pkg, f)
        }
    }
    value <- expr
    log <- if (length(state$log)) {
        do.call(rbind, state$log)
    } else {
        data.frame(
            fn = character(),
            sql = character(),
            rows = integer(),
            cols = integer(),
            up_rows = integer(),
            up_cols = integer(),
            stringsAsFactors = FALSE
        )
    }
    list(
        value = value,
        count = nrow(log),
        log = log,
        fetched = sum(as.numeric(log$rows) * log$cols),
        max_rows = if (nrow(log)) max(log$rows) else 0L
    )
}

# The plan of a formula and training data, or of a fitted model (internal
# to XtX; users reach plans through design_matrix(, output = "plan")).
plan_of <- function(...) get("xtx_plan_of", asNamespace("XtX"))(...)

# X'WX, X'Wy and y'Wy, computed together as a fit does: from vectors in
# memory, or from remote columns, names of columns or SQL in SQL.
moments <- function(D, y, w = NULL) {
    if (is.character(y)) y <- design_column(D, y)
    if (is.character(w)) w <- design_column(D, w)
    if (is.null(w)) {
        list(xtx = crossprod(D), xty = crossprod(D, y), yty = crossprod(y))
    } else {
        list(xtx = crossprod(D, weights = w), xty = crossprod(w * D, y), yty = crossprod(y, w * y))
    }
}

# Functions that are internal, and that the tests exercise directly.
for (.xtx_nm in c(
    "as_design",
    "col_compute",
    "col_ifelse",
    "design_column",
    "design_frame",
    "design_replace",
    "xtx_c_freeze",
    "xtx_design_columns",
    "xtx_frame_remote",
    "xtx_p_center",
    "design_threads",
    "group_crosstab",
    "group_lookup",
    "group_nested",
    "design_parts"
)) {
    assign(.xtx_nm, getFromNamespace(.xtx_nm, "XtX"))
}
rm(.xtx_nm)

# Columns of the data of a remote design, of any type, side by side.
key_columns <- function(D, vars) {
    XtX:::xtx_column(D, XtX:::xtx_sql_fn("column", vars), type = unname(D$src$types[vars]))
}
