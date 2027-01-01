#' Build a design without forming the model matrix
#'
#' `design_matrix()` takes the same arguments as [stats::model.matrix()] and
#' by default returns an in-memory design (`xtx_matrix`) for a data frame.
#' It stores the prepared variables and everything
#' needed to build the matrix (column names, contrasts, term layout). The
#' dense matrix is built by [as.matrix()], and algebra such as
#' `design %*% beta` runs directly on the variables.
#'
#' Use [design_matrices()] to get the design, response, weights and
#' offset on the same rows. With numeric columns and group codes already
#' in hand, [design_blocks()] builds a local design without a formula.
#' Use [design_prepare()] to compute several products together.
#'
#' @param object A model formula or `terms` object, a reusable design, or a
#'   fitted model of a class that has a [design_parts()] method: any other
#'   model is an error.
#'   A numeric matrix (its column names, if any, unique) is wrapped as a
#'   design backed by that dense matrix: every operation of a design works on
#'   it, through the dense computation, so that code can hold a design in
#'   every case, structured when a formula allows it and dense otherwise.
#' @param n_chunks For a replayable reader supplied as `data`, the number of
#'   batches. With a one-sided formula, [design_reduce()] calls the reader
#'   with each index from 1 to `n_chunks` on every pass. Return the same
#'   data frames on each pass. The resulting stream has unknown row count.
#' @param prototype Data frame defining the schema, contrasts and factor levels
#'   for a reader or an Arrow stream. Supply representative training rows
#'   if the formula learns transformations from the prototype.
#' @param data An Arrow Table, RecordBatch or Dataset with `prototype` for
#'   [design_reduce()] (optionally set `chunk_size` in `...`), a replayable
#'   reader function (see `n_chunks`), or a data frame as in
#'   [stats::model.matrix()]. For a design or plan, the
#'   new data to apply it to: `design_matrix(D, data)`. For a fitted model,
#'   the same as `newdata`. A database connection (with
#'   `table`) or Parquet paths give a remote design: see the section
#'   *Remote data*.
#' @param newdata For a fitted model only, a new batch of observations:
#'   `design_matrix(fit, newdata = batch)` uses its training encoding, as
#'   [stats::predict()] does. With a formula, a design or a plan it is an
#'   error: their data is `data`.
#'   Omitting both data arguments for a fitted model gives the design of the
#'   rows it was fit to, from the model frame it stores (see the section
#'   *The design of a fitted model*).
#' @param table With a database connection as the data, the rows of the
#'   design: the name of a table or view (a character string or a
#'   [DBI::Id()]), given by name. With Parquet paths, or data in memory, it
#'   is an error. See the section *Remote data*.
#' @param contrasts.arg,xlev As in [stats::model.matrix()].
#' @param na.action How the model frame treats missing values, as in
#'   [stats::model.frame()]. For new data (a design, a plan or a fitted
#'   model), the default is [stats::na.pass()], so the output has one row per
#'   row of `data`. For a formula, the default is `getOption("na.action")`,
#'   as in [stats::model.matrix()], usually [stats::na.omit()].
#' @param output What to return: `"design"` (the default), a design matrix
#'   object; `"plan"`, the compiled specification that builds the designs of
#'   new data (see the section *Reusing a design or a fitted model on new
#'   data*), without applying it to any rows; or `"matrix"`, the dense model
#'   matrix, a base R matrix.
#' @param fallback When `TRUE` and the design cannot be built (with
#'   `output = "design"`), return the dense model matrix that stats builds
#'   for the same request, wrapped as a design (as `design_matrix()` wraps a
#'   numeric matrix), instead of an error. A
#'   design, a plan or a fitted model with new data follows
#'   [stats::predict.lm()]. The error is raised if stats fails as well. A new
#'   level of a factor and an unsupported model remain errors.
#' @param ... With a fitted model, arguments of its [design_parts()] method,
#'   such as `component = "precision"` for a beta regression; otherwise ignored, as in `model.matrix.default()`. For remote data,
#'   `engine` and `chunk_size` (see the section *Remote data*); any other argument
#'   is then an error, unless `object` is a fitted model.
#'
#' @return With a reader or Arrow input, a replayable stream for [design_reduce()].
#'   For other inputs, `output = "design"` gives a design object,
#'   `"plan"` gives a reusable specification and `"matrix"` gives a base R
#'   matrix. For a formula design, `terms()` gives the terms with the
#'   `predvars` attribute that fixes transformations such as [stats::poly()]
#'   to the training data.
#'
#' @section Storage in memory:
#' XtX keeps private copies of model-frame vectors. A matrix or row scale
#' can share storage with its source. This includes matrix-valued terms
#' and matrices supplied to `cbind()`. An in-place change to a shared source can
#' affect later products. Keep each source stable during a call.
#'
#' A local QR factorization, [gram_operator()] or [design_prepare()] keeps
#' the values it needs for future calls. It can share private columns and
#' copies borrowed values. Use [design_own()] to take a single snapshot
#' for several prepared functions.
#'
#' @section Reusing a design or a fitted model on new data:
#' `design_matrix(fit, newdata = batch)` builds the model matrix of new data
#' the way [stats::predict.lm()] does, from the pieces the model stores: the terms, with the parameters of transformations such
#' as [stats::poly()] or [splines::ns()] fixed by the training data, the
#' factor levels and the contrasts. `design_matrix(D, batch)` does
#' the same from a design `D` built on training data. Its dense matrix is
#' identical to
#' ```
#' model.matrix(tt, model.frame(tt, batch, xlev = xlevels, na.action = na.action),
#'              contrasts.arg = contrasts)
#' ```
#' with `tt` the training terms without the response.
#'
#' `design_matrix(fit, output = "plan")` returns that compiled specification
#' (a plan) without applying it, for repeated use: `design_matrix(plan,
#' batch)`. For a formula, `design_matrix(f, data, output = "plan")` is the
#' plan learned from the training data `data`, and `design_matrix(f, output
#' = "plan")` a specification that learns its encoding from the first data
#' it is applied to; for a design, the plan it was built with. When a batch is a data frame whose variables have the same
#' types, levels and column names as the first one, the plan skips
#' [stats::model.frame()] and the contrast set-up, which makes small calls
#' much faster; anything else takes the general path, so results never
#' depend on the path taken. Plans of fitted models are cached: two models
#' with identical terms, levels and contrasts share one.
#'
#' @section The design of a fitted model:
#' `design_matrix(fit)` is the design of the rows the model was fit to: its
#' dense matrix is identical to `model.matrix(fit)`. It is built from the
#' model frame the model stores (the `model` element of `lm`, `glm` and most
#' fits, the `frame` of `glmmTMB` and `merMod` fits), whose variables are
#' already evaluated, so that transformations such as [splines::ns()] are
#' not computed again, with the terms, levels and contrasts of the model. A model that
#' does not store its frame (fitted with `model = FALSE`, say) is an error:
#' give the data with `newdata`. The design keeps its plan, so that it can
#' be reused on new data and given new values of its variables with
#' `within()` (see [design_methods]).
#'
#' Only the models of the classes listed in [design_parts()] are supported. For
#' any other model, such as a `gam` or a `fixest`, and for the variables whose
#' levels a model does not store, start from the training data:
#' `design_matrix(design_matrix(formula, train), batch)`.
#'
#' @details
#' For a formula, `as.matrix(design_matrix(f, d))` is identical to
#' `stats::model.matrix(f, d)` in the strict sense of
#' `identical(a, b, num.eq = FALSE, single.NA = FALSE, attrib.as.set = FALSE)`:
#' same values bit for bit (including signed zeros and the payloads of `NA`
#' and `NaN`), same names and attributes in the same order. The C routine is
#' a port of the one in R's stats package; its fill visits rows in chunks,
#' optionally on several threads (see the option `xtx.threads` in [XtX-package]), and performs exactly
#' the same floating point operations as R for every cell.
#'
#' The options of the package (`xtx.threads`, `xtx.dedup`, `xtx.structured`
#' and those of remote designs) are listed, with their defaults, in the
#' section Options of [XtX-package].
#'
#' @section Remote data:
#' With a DBI connection to a database, or the path of Parquet files, as `data`,
#' [design_matrix()] returns a *remote design*: the rows stay in the
#' database, and products with the design run there, so that data larger
#' than memory can be used.
#'
#' ```
#' design_matrix(formula, con, table = "flights")
#' design_matrix(formula, "path/to/*.parquet")
#' design_matrix(spec, con, table = "new_flights")   # fit in R, score in the database
#' ```
#'
#' With remote data, [design_matrix()] takes `table` (the remote rows of a
#' connection: the name of a table or view; not with Parquet paths) and,
#' through `...`, `engine`
#' (`"auto"`, or `"sql"` to refuse variables that must be evaluated in R)
#' and `chunk_size` (rows per batch when variables are evaluated in R in
#' batches, default `getOption("xtx.chunk_size", 250000)`). The private DuckDB
#' connection for local Parquet files uses XtX's resolved thread count
#' and disables file caching and Parquet prefetching when supported to
#' limit memory during planning. Supplied connections keep their settings.
#' See [design_reduce()] for direct Arrow reads.
#'
#' `con` must be a [DBI][DBI::dbConnect()] connection, to DuckDB (packages
#' DBI and duckdb) or to another database (see *Other databases*), and `table` the name of a table or view (a character
#' string or a [DBI::Id()]). For the rows of a query, make a view of it, a
#' temporary one for instance (which a read-only database allows), and
#' give its name:
#'
#' ```
#' DBI::dbExecute(con, "CREATE TEMP VIEW recent AS SELECT * FROM flights WHERE year > 2000")
#' design_matrix(formula, con, table = "recent")
#' ```
#'
#' Each product reads the rows again, so that they must stay the same. A
#' DuckDB view that draws a sample or calls a random function is an error:
#' store its rows in a table first. So is a DuckDB view when a temporary table
#' or view made later hides a table that it reads. A product whose scan counts another
#' number of rows than an earlier one is an error too. Other changes are not
#' seen: rows modified in place, or a random view of another database.
#'
#' A character vector of Parquet paths (globs allowed) opens a private
#' in-memory DuckDB connection that reads them with `read_parquet()`; it is
#' closed when the design is garbage collected.
#'
#' **Trusted input.** A character string given where a column or table is
#' expected (`table`, `"w" * D`, `by = "g"`, `keep`) is a name: it is quoted
#' as an SQL identifier, whatever characters it holds, and is never read as
#' SQL (in a formula, write such a name in backticks). SQL comes only from
#' `DBI::SQL()` expressions, and runs as given. Formulas and
#' `with()` expressions are R code, translated to SQL or evaluated in R, as
#' [stats::model.frame()] evaluates a formula. Pass these only from sources
#' you trust.
#'
#' @section Other databases:
#' Besides DuckDB, `con` can be a DBI connection to PostgreSQL or Redshift,
#' MySQL, MariaDB, SQLite, Spark or Databricks, Trino, Presto or Athena, or
#' BigQuery. SQL Server is not supported. XtX writes its statements for
#' DuckDB and translates them. The results are tested on SQLite, PostgreSQL,
#' MySQL and MariaDB from R, and also on Spark and Trino from the Python
#' package, which shares the translator. The SQL for BigQuery is only checked
#' for its syntax: compare a first result with the same rows in memory.
#'
#' What differs from DuckDB:
#' * A variable that SQL does not compute, such as [stats::poly()], is an
#'   error: R evaluates it only for DuckDB data.
#' * SQLite, MySQL and MariaDB have no `NaN`, and MySQL and MariaDB have no
#'   infinity: a column of a design that is infinite, such as a division by
#'   zero, is an error there.
#' * SQLite, MySQL and MariaDB have no logical columns: `TRUE` is the number 1.
#' * SQLite: a column without a declared type, such as an expression in a view,
#'   is numeric or text according to its first value. Text in a numeric column,
#'   such as `"NA"` or `""` from a CSV file, is an error: store `NULL` for a
#'   missing value.
#' * MySQL cannot read a temporary table twice in one statement. On a table
#'   that you made with `CREATE TEMPORARY TABLE`, a product that groups by
#'   several sets of factors can stop with "Can't reopen table": use an
#'   ordinary table.
#' * MySQL before 8.0.19 lacks a statement that XtX uses (`VALUES`).
#' * SQL that you give as `DBI::SQL()` is read as DuckDB's, then translated.
#'
#' @section Levels, rows and new data of remote data:
#' For a standalone formula, construction reads the schema. SQL terms can
#' use the schema alone when their column layout is known. The first use
#' of a design with text factors discovers their levels on the complete
#' rows. Standard polynomial, spline and scaling terms with a single input
#' column and literal arguments also wait until first use on DuckDB.
#' The design caches the resulting layout. Keep the source unchanged
#' while using the design.
#'
#' The first product or request for dimensions supplies the row count.
#' Numeric designs may have zero complete rows. Fits that need observations
#' still reject empty data. Explicit plans and user-defined transformations
#' are validated at construction.
#'
#' With a formula, the design is learned from the remote data, as
#' `design_matrix(formula, data)` learns it from a data frame:
#' * Levels: those of an `ENUM` column (a factor in R) are its declared
#'   levels; those of a character column are its distinct values in the rows
#'   used, sorted as [base::factor()] sorts them in R.
#'   Logical columns are factors with levels `FALSE` and `TRUE`.
#' * Rows: rows with a missing value (SQL `NULL`, or `NaN`) in any model
#'   variable, response included, are dropped, as [stats::na.omit()] drops
#'   them, unless `na.action` or `getOption("na.action")` says otherwise.
#' * Transformations whose parameters depend on the data, such as
#'   [stats::poly()], [splines::ns()] or [scale()], are fitted as
#'   [stats::model.frame()] fits them, on the whole of their input columns:
#'   those columns (only those) are read into R once. To avoid this, fit
#'   the specification in R, on a sample or on other data, and pass it
#'   instead of the formula.
#' * Variables computed by an R expression that yields a factor, such as
#'   `factor(cyl)` or `interaction(a, b)`, take the levels that the
#'   expression gives on the distinct values of its input columns.
#'
#' With a specification (a design, a plan, a fitted model or another remote
#' design), the levels, contrasts and transformation parameters come from
#' it, and the remote data is only scored. Levels absent from the
#' specification raise the error that [stats::model.frame()] raises, and
#' columns of another type than in training (a numeric variable stored as
#' text, say) the error of [stats::predict.lm()]. As in memory, the rows
#' with missing values are kept by default (`na.action = na.pass`): their
#' predictions are `NULL`, and products involving their columns are `NA`.
#' With `na.action = na.omit`, they are dropped.
#'
#' @section What SQL computes for remote data:
#' Products with a remote design are computed in the database. SQL computes
#' factors, character and logical columns, numeric columns, interactions,
#' `factor(x)`, `as.factor(x)` and `as.character(x)` of a text or factor
#' column, or of a column of whole numbers of any type (with the levels R
#' gives them: in numeric order for `factor()` of numbers, sorted as text
#' for `as.character()`; as in memory, `factor(x)` drops the unused levels
#' of a factor column),
#' and numeric expressions built from `+`, `-`, `*`, `/`, `^`, [I()], [log()]
#' (with base 2, 10 or a number), [log2()], [log10()], [exp()], [sqrt()] and
#' [abs()]. Any other variable, such as [stats::poly()], [splines::ns()],
#' [stats::C()], `factor()` of a numeric expression or with `levels`, or a
#' function of yours, is evaluated in R once. R reads only the columns that
#' the expression uses, and its values are written to a temporary table with
#' a copy of the remote data, whose columns the design then reads like any
#' others; a message names the first such term. A term that pairs several
#' values in R with the rows, such as `I(x * v)` with a vector `v`, is an error,
#' since remote rows have no order. Lookups and parameters work, as in
#' `cut(x, breaks = v)`. Once the design
#' and its columns are garbage collected, the next remote design on the
#' connection drops the table.
#'
#' The variable is that of [stats::model.matrix()]: the expression sees
#' every row of the table, in its order, with its missing values, so that
#' `x - mean(x)`, `rank(x)`, `cut(x, 4)`, `C(g, contr.sum)` and
#' `ifelse(is.na(x), 0, x)` give what they give in memory, and a row where
#' it gives `NA` is a row with a missing value. An expression that stops on
#' missing values, as [stats::poly()] does, is evaluated on the rows where
#' its input columns are present. The columns that the expression uses are
#' read whole into memory. Only operators, functions of base R such as
#' [round()] or [is.na()] that work element by element on numbers, strings
#' and logical values, and `poly()`, `scale()`, `ns()` and `bs()` once their
#' parameters are known, are evaluated in batches of `chunk_size` rows. A
#' level for missing values ([addNA()]) is an error. With `engine = "sql"`, such a formula is
#' refused instead. `summary(D)` shows, for each term, whether SQL computes
#' it, and `summary(D, sql = TRUE)` the generated SQL.
#'
#' A term whose factors have more than about eight million combined
#' level-column cells is refused; for a factor with many levels, use a
#' grouping instead (see [design_groups()]).
#'
#' @examples
#' d <- data.frame(y = rnorm(10), x = rnorm(10), f = gl(2, 5))
#' X <- as.matrix(design_matrix(y ~ x * f, d))
#' identical(X, model.matrix(y ~ x * f, d))
#'
#' D <- design_matrix(y ~ x * f, d)
#' D %*% c(1, 2, 3, 4)
#' D_new <- design_matrix(D, d[1:3, ])
#' as.matrix(D_new)
#'
#' # a dense matrix, as a design
#' M <- design_matrix(X)
#' M %*% c(1, 2, 3, 4)
#'
#' # a remote design: the rows stay in the database
#' if (requireNamespace("DBI", quietly = TRUE) && requireNamespace("duckdb", quietly = TRUE)) {
#'     con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
#'     d <- data.frame(y = rnorm(100), x = rnorm(100), f = gl(4, 25))
#'     DBI::dbWriteTable(con, "d", d)
#'     D <- design_matrix(y ~ x * f, con, table = "d")
#'     D
#'     beta <- solve(crossprod(D), crossprod(D, "y"))
#'     p <- D %*% beta
#'     p
#'     head(as.vector(p))
#'     r <- with(D, y - p)
#'     head(as.data.frame(r, nm = "resid"))
#'     summary(D)
#'     DBI::dbDisconnect(con)
#' }
#' @export
design_matrix <- function(
    object,
    data = environment(object),
    contrasts.arg = NULL,
    xlev = NULL,
    na.action = stats::na.pass,
    ...,
    newdata = NULL,
    table = NULL,
    output = c("design", "plan", "matrix"),
    fallback = FALSE,
    n_chunks = NULL,
    prototype = NULL
) {
    output <- match.arg(output)
    if (!is.null(n_chunks) || !is.null(prototype) ||
        (!missing(data) && (is.function(data) || inherits(data, c("Dataset", "ArrowTabular"))))) {
        dots <- list(...)
        if (missing(data) || !is.null(newdata) || !is.null(table) || !is.null(xlev) ||
            !missing(na.action) || output != "design" || fallback ||
            (length(dots) && !identical(names(dots), "chunk_size")))
            stop("Use a formula, reader, n_chunks, prototype and optional contrasts.arg.")
        return(xtx_stream(object, data, n_chunks, prototype, contrasts.arg, dots$chunk_size))
    }
    checkmate::assert_flag(fallback)
    if (!missing(data)) xtx_refuse_lazy_table(data)
    xtx_refuse_lazy_table(newdata, "newdata")
    ## `table` goes with remote data only (xtx_source() checks it there)
    if (
        !is.null(table) &&
            !((!missing(data) && xtx_is_remote_source(data)) || xtx_is_remote_source(newdata))
    ) {
        stop("`table` needs a database connection.", call. = FALSE)
    }
    if (is.matrix(object) && is.numeric(object)) {
        if (!missing(data) || !is.null(newdata) || !identical(output, "design")) {
            stop("A numeric matrix is wrapped as a design as it is: no `data`, `newdata` or `output`.", call. = FALSE)
        }
        return(as_design(object))
    }
    ## `newdata` is the new rows of a fitted model, as in predict(); the data
    ## of anything else is `data` (checked here: not an error for `fallback`)
    if (
        !is.null(newdata) &&
            (xtx_is_sub(object) ||
                inherits(object, c("formula", "xtx_formula", "xtx_matrix", "xtx_plan", "xtx_remote")))
    ) {
        stop(
            "`newdata` is for a fitted model; with a formula, a design or a plan, give the data as `data`: ",
            "`design_matrix(D, data)`.",
            call. = FALSE
        )
    }
    ## a column subset: its design applied, then the same columns
    if (xtx_is_sub(object)) {
        if (identical(output, "plan")) {
            stop(
                "A column subset has no plan of its own: make the plan of its design, then select the columns of the designs it makes.",
                call. = FALSE
            )
        }
        call <- match.call()
        call$object <- xtx_sub_of(object)
        call$output <- "design"
        out <- xtx_sub(eval(call, parent.frame()), xtx_sub_cols(object))
        return(if (identical(output, "matrix")) as.matrix(out) else out)
    }
    ## (before `fallback`, whose dense matrix is that of a valid request)
    checkmate::qassert(contrasts.arg, c("0", "l"))
    checkmate::qassert(xlev, c("0", "l"))
    if (!missing(data) && !is.null(newdata)) {
        stop("Supply only one of `data` and `newdata`.", call. = FALSE)
    }
    if ((!is.null(contrasts.arg) || !is.null(xlev)) && !inherits(object, "xtx_remote") && xtx_is_fitted(object)) {
        stop("`contrasts.arg` and `xlev` apply only to a formula: a fitted model has its own.", call. = FALSE)
    }
    if (fallback && identical(output, "design")) {
        call <- match.call()
        call$fallback <- FALSE
        out <- tryCatch(eval(call, parent.frame()), error = function(e) e)
        if (!inherits(out, "error")) {
            return(out)
        }
        dense <- xtx_fallback_dense(
            object,
            data,
            contrasts.arg,
            xlev,
            if (missing(na.action) && inherits(object, c("formula", "xtx_formula"))) "" else na.action,
            newdata,
            missing(data),
            list(...),
            parent.frame()
        )
        if (inherits(dense, "error")) {
            stop(out)
        }
        return(as_design(dense))
    }
    has_data <- !missing(data)
    has_new <- !is.null(newdata)
    ## (the default, na.pass, is for new data: a formula alone follows
    ## options("na.action"), as in model.frame())
    has_na <- !missing(na.action)
    if (inherits(object, "xtx_remote")) {
        object <- object$plan
    }
    fitted <- xtx_is_fitted(object)
    if (fitted) {
        ## its new rows, by either name
        if (has_data) {
            return(design_matrix(
                object,
                newdata = data,
                na.action = na.action,
                table = table,
                output = output,
                ...
            ))
        }
    }

    if (identical(output, "plan")) {
        if (has_new) {
            stop("A plan is applied to no rows: drop the new data, then use design_matrix(plan, data).", call. = FALSE)
        }
        if (inherits(object, c("xtx_plan", "xtx_formula"))) {
            return(object)
        }
        if (inherits(object, "xtx_matrix")) {
            return(xtx_plan_for_design(object))
        }
        if (fitted) {
            return(xtx_plan_of(object, ...))
        }
        if (!has_data) {
            return(structure(list(formula = object, contrasts = contrasts.arg, xlevels = xlev), class = "xtx_formula"))
        }
        if (has_na) {
            return(xtx_plan_formula(object, data, contrasts.arg, xlev, na.action))
        }
        return(xtx_plan_formula(object, data, contrasts.arg, xlev))
    }

    if (identical(output, "matrix")) {
        args <- list(
            object,
            contrasts.arg = contrasts.arg,
            xlev = xlev,
            newdata = newdata,
            table = table
        )
        if (has_na) {
            args["na.action"] <- list(na.action)
        }
        if (has_data) {
            args$data <- data
        }
        return(as.matrix(do.call(design_matrix, c(args, list(...)))))
    }

    ## remote data (see remote.R)
    if (has_data && xtx_is_remote_source(data)) {
        if (inherits(object, c("formula", "xtx_formula"))) {
            ## (without the option, as model.frame())
            action <- if (has_na) na.action else getOption("na.action", stats::na.fail)
            return(xtx_remote_na_formula(object, data, contrasts.arg, xlev, table, action, ...))
        }
        return(xtx_remote(object, data, contrasts.arg, xlev, list(table = table, ...), na.action))
    }
    if (has_new && xtx_is_remote_source(newdata)) {
        return(xtx_remote(object, newdata, contrasts.arg, xlev, list(table = table, ...), na.action))
    }

    ## a fitted model alone: the design of its training rows
    if (fitted && !has_data && !has_new) {
        return(xtx_training_design(object, ...))
    }

    ## (`newdata`: of a fitted model)
    if (has_new) {
        object <- xtx_plan_of(object, ...)
        data <- newdata
    }
    if (inherits(object, "xtx_formula")) {
        if (missing(data)) {
            stop("Supply training data to apply a formula specification.", call. = FALSE)
        }
        args <- list(object$formula, data, contrasts.arg = object$contrasts, xlev = object$xlevels)
        if (has_na) {
            args["na.action"] <- list(na.action)
        }
        return(do.call(design_matrix, args))
    }
    if (inherits(object, "xtx_matrix")) {
        if (missing(data)) {
            stop("`data` is required when reusing a design.", call. = FALSE)
        }
        object <- xtx_plan_for_design(object)
    }
    if (inherits(object, "xtx_plan")) {
        if (missing(data)) {
            stop("`data` is required when `object` is a plan.", call. = FALSE)
        }
        design <- xtx_apply_plan(object, data, na.action)
        design$plan <- object
        design$data_inputs <- xtx_data_inputs(object$terms, data, object$inputs)
        return(design)
    }

    ## Formula subclasses with their own model.matrix() method go to stats,
    ## with exactly the arguments the caller supplied.
    supplied <- list()
    if (!missing(data)) {
        supplied["data"] <- list(data)
    }
    if (!missing(contrasts.arg)) {
        supplied["contrasts.arg"] <- list(contrasts.arg)
    }
    if (!missing(xlev)) {
        supplied["xlev"] <- list(xlev)
    }
    if (!xtx_uses_default_method(object, parent.frame())) {
        return(xtx_dense_design(xtx_call_stats(object, supplied, list(...), parent.frame())))
    }

    prep <- if (has_na) {
        xtx_prepare_na(object, data, contrasts.arg, xlev, missing(data), na.action)
    } else {
        xtx_prepare(object, data, contrasts.arg, xlev, missing(data))
    }
    if (is.null(prep)) {
        ## This version of R's model.matrix.default() is not understood: use
        ## it directly.
        if (has_na) {
            supplied$data <- xtx_frame_na(object, data, xlev, missing(data), na.action)
            supplied$xlev <- NULL
            object <- attr(supplied$data, "terms")
        }
        return(xtx_dense_design(xtx_call_stats(object, supplied, list(...), parent.frame())))
    }
    design <- xtx_new_design(prep$t, prep$data, prep$contrasts, rho = prep$rho)
    design$training_terms <- prep$t
    if (!missing(data)) {
        design$data_inputs <- xtx_data_inputs(prep$t, data)
    }
    ## Subsetting a supplied model frame can discard its trained predvars.
    if (is.null(attr(prep$data, "terms")) && !missing(data)) {
        design$frame_terms <- attr(data, "terms")
    }
    design
}

## The columns of a data frame (or list) `data` that are inputs of the
## variables of the terms `tt`: NA, or for a matrix list(ncol, colnames).
## within() reads them from no other place. NULL for other data. `inputs`:
## xtx_term_inputs(tt) when the caller holds it (a plan does: this runs on
## each application of a plan, where finding the names again would cost
## more than applying the plan to a small batch). The columns are read as
## stored, by .subset(): no method of `[` or `[[` (`[` of a data.table
## selects rows; `[[` of a data frame costs several times the reading).
xtx_data_inputs <- function(tt, data, inputs = NULL) {
    if (!is.list(data) || is.null(names(data)) || !is.null(attr(data, "terms"))) {
        return(NULL)
    }
    if (is.null(inputs)) {
        inputs <- xtx_term_inputs(tt)
    }
    lapply(.subset(data, inputs[inputs %in% names(data)]), function(v) {
        if (is.matrix(v)) list(ncol = ncol(v), colnames = colnames(v)) else NA
    })
}

## The names that the variables of the terms `tt` are computed from.
xtx_term_inputs <- function(tt) {
    unique(c(all.vars(attr(tt, "variables")), all.vars(attr(tt, "predvars"))))
}

## Is `object` a fitted model, or something that design_matrix() does not
## know? design_parts() has the error for both.
xtx_is_fitted <- function(object) {
    !inherits(object, c("formula", "xtx_matrix", "xtx_formula", "xtx_plan"))
}

## A formula on remote data with an `na.action`. The design is learned from
## the complete rows. With na.pass it is then that of every row, where a level
## that only an incomplete row has is an error; with na.fail, every row must be
## complete.
xtx_remote_na_formula <- function(object, data, contrasts.arg, xlev, table, na.action, ...) {
    ## (NULL: no action, as in model.frame())
    kind <- if (is.null(na.action)) "pass" else xtx_frame_na_kind(na.action)
    dots <- list(table = table, ...)
    D <- xtx_remote(object, data, contrasts.arg, xlev, dots)
    if (kind %in% c("omit", "exclude")) {
        return(D)
    }
    if (kind == "pass") {
        return(xtx_remote(D$plan, data, NULL, NULL, dots, stats::na.pass))
    }
    if (nrow(xtx_remote(~1, data, NULL, NULL, dots)) > nrow(D)) {
        stop("missing values in object", call. = FALSE)
    }
    D
}

## The dense model matrix stats builds for the same request, or the error it
## raises: for design_matrix(fallback = TRUE). New data for a plan, a design
## or a fitted model follow stats::predict.lm(), with the checks of
## xtx_apply_general(); a formula goes to stats::model.matrix().
## `na.action`: "" for a formula given without it.
xtx_fallback_dense <- function(object, data, contrasts.arg, xlev, na.action, newdata, no_data, dots, env) {
    tryCatch(
        {
            if (xtx_is_fitted(object)) {
                if (!is.null(newdata)) data <- newdata
                object <- do.call(xtx_plan_of, c(list(object), dots))
            }
            if (inherits(object, "xtx_matrix")) {
                object <- xtx_plan_for_design(object)
            }
            if (inherits(object, "xtx_plan")) {
                mf <- stats::model.frame(object$terms, data, na.action = na.action, xlev = object$xlevels)
                if (!is.null(object$data_classes)) {
                    stats::.checkMFClasses(object$data_classes, mf)
                }
                if (!is.null(object$model)) {
                    xtx_check_levels(object, mf)
                }
                d <- as_design(stats::model.matrix(object$terms, mf, contrasts.arg = object$contrasts))
                if (object$drop_intercept) {
                    d <- xtx_drop_intercept(d)
                }
                xtx_check_columns(object, d)
                d$dense
            } else {
                supplied <- list()
                if (inherits(object, "formula") && !identical(na.action, "")) {
                    data <- xtx_frame_na(object, data, xlev, no_data, na.action)
                    object <- attr(data, "terms")
                    no_data <- FALSE
                    xlev <- NULL
                }
                if (!no_data) {
                    supplied["data"] <- list(data)
                }
                if (!is.null(contrasts.arg)) {
                    supplied["contrasts.arg"] <- list(contrasts.arg)
                }
                if (!is.null(xlev)) {
                    supplied["xlev"] <- list(xlev)
                }
                xtx_call_stats(object, supplied, dots, env)
            }
        },
        error = identity
    )
}

## The design of the rows a fitted model was fit to, from the model frame it
## stores: its variables are already evaluated (a spline basis, say), so the
## plan's predvars are not evaluated again.
xtx_training_design <- function(object, ...) {
    plan <- xtx_plan_of(object, ...)
    frame <- xtx_training_frame(object)
    vnames <- vapply(as.list(attr(plan$terms, "variables"))[-1L], deparse2, "")
    idx <- match(vnames, names(frame))
    if (anyNA(idx)) {
        stop(
            "The model frame the model stores lacks variables of its terms (",
            paste0("`", vnames[is.na(idx)], "`", collapse = ", "),
            "): give the data with `newdata`.",
            call. = FALSE
        )
    }
    vals <- lapply(idx, function(i) .subset2(frame, i))
    design <- xtx_apply_general(plan, frame, stats::na.pass, vals = vals)
    design$plan <- plan
    design
}

## The model frame a fitted model stores, or an error.
xtx_training_frame <- function(object) {
    frame <- NULL
    if (isS4(object)) {
        if (methods::.hasSlot(object, "frame")) frame <- methods::slot(object, "frame")
    } else if (is.list(object)) {
        frame <- object[["model"]]
        if (!is.data.frame(frame)) frame <- object[["frame"]]
    }
    if (!is.data.frame(frame) || !inherits(attr(frame, "terms"), "terms")) {
        stop(
            "The model does not store its model frame (was it fitted with ",
            "`model = FALSE`?): give the data with `newdata`.",
            call. = FALSE
        )
    }
    frame
}

## Would stats::model.matrix(), called from `env`, dispatch to its default
## method? UseMethod() looks for a method in the calling environment, then
## in the S3 methods table of stats; so do we (getS3method() is ~10x slower).
xtx_uses_default_method <- function(object, env) {
    if (!inherits(object, c("formula", "terms"))) {
        return(FALSE)
    }
    tbl <- asNamespace("stats")[[".__S3MethodsTable__."]]
    for (cl in class(object)) {
        nm <- paste0("model.matrix.", cl)
        if (
            !is.null(get0(nm, envir = env, mode = "function")) ||
                !is.null(get0(nm, envir = tbl, inherits = FALSE))
        ) {
            return(FALSE)
        }
    }
    TRUE
}

## Call stats::model.matrix() with the values design_matrix() received.
## `supplied` holds only the arguments the caller gave, so omitted ones stay
## omitted, and nothing the caller wrote is evaluated a second time: the
## values are bound in a fresh environment whose parent is the caller's.
xtx_call_stats <- function(object, supplied, dots, env) {
    e <- new.env(parent = env)
    e$object <- object
    args <- list(quote(object))
    for (nm in names(supplied)) {
        assign(nm, supplied[[nm]], envir = e)
        args[[nm]] <- as.name(nm)
    }
    if (length(dots)) {
        e$.xtx_dots <- dots
        nms <- names(dots)
        if (is.null(nms)) {
            nms <- rep("", length(dots))
        }
        extra <- lapply(seq_along(dots), function(k) call("[[", quote(.xtx_dots), k))
        names(extra) <- nms
        args <- c(args, extra)
    }
    eval(as.call(c(list(quote(stats::model.matrix)), args)), e)
}

deparse2 <- function(x) {
    paste(deparse(x, width.cutoff = 500L, backtick = !is.symbol(x) && is.language(x)), collapse = " ")
}

## Preserve the original contrast names and matrix attributes for
## design reuse, independently of the numeric setup used by the kernels.
xtx_own_contrasts <- function(x) {
    if (!is.list(x) || !any(vapply(x, is.matrix, NA))) return(x)
    .Call(C_xtx_unwrap_vars, x, NULL, TRUE)[[1L]]
}

## `vars` is the list given to R's C routine. xtx_setup() runs every check,
## contrast evaluation and warning of that routine, in the same order.
## `rho` is the frame of the prepared model.matrix.default() call, where R's
## C routine evaluates contrasts().
xtx_new_design <- function(t, vars, contrasts, setup = NULL, path = "general", rho = environment(),
                           owned = NULL, n = NROW(.subset2(vars, 1L))) {
    if (is.null(setup)) {
        setup <- xtx_layout_owner(.Call(C_xtx_setup, t, vars, rho))
    } else if (typeof(setup) != "externalptr") {
        setup <- xtx_layout_owner(.Call(C_xtx_snapshot, setup))
    }
    ## Run user-defined contrasts before taking ownership. A full
    ## numeric matrix may remain borrowed and be checked on use.
    storage <- .Call(C_xtx_unwrap_vars, vars, owned, NULL)
    out <- list(
        setup = setup,
        vars = NULL,
        contrasts = xtx_own_contrasts(contrasts),
        n = n,
        dense = NULL,
        path = path
    )
    out <- xtx_store_vars(out, storage[[1L]], storage, owned)
    class(out) <- "xtx_matrix"
    out
}

#' Wrap a dense matrix as a design
#'
#' `as_design()` returns a `design_matrix` backed by a dense numeric matrix:
#' every operation of a design ([design_methods]: products, arithmetic,
#' row subsetting, [design_statistic()]) works on it, through the dense
#' computation. Code can then hold a design in every case, structured when
#' [design_matrix()] can build one and dense otherwise, with one code path.
#'
#' @param x A numeric matrix (its column names, if any, must be unique), or a
#'   `design_matrix` (returned unchanged).
#' @return A `design_matrix`. `as.matrix()` gives back `x`.
#' @examples
#' X <- model.matrix(~ x, data.frame(x = 1:4))
#' D <- as_design(X)
#' D %*% c(1, 2)
#' crossprod(c(1, 1, 2, 2) * D)
#' @noRd
as_design <- function(x) {
    if (inherits(x, "xtx_matrix")) {
        return(x)
    }
    checkmate::assert_matrix(x, mode = "numeric")
    if (!is.null(colnames(x))) {
        checkmate::assert_matrix(x, col.names = "unique")
    }
    if (!is.double(x)) {
        storage.mode(x) <- "double"
    }
    xtx_dense_design(x)
}

xtx_dense_design <- function(X, alignment = xtx_row_source()) {
    ## Detach externally backed ALTREP storage, as for structured variables.
    X <- .Call(C_xtx_unwrap_vars, list(X), NULL, NULL)[[1L]][[1L]]
    out <- list(setup = NULL, vars = NULL, contrasts = xtx_own_contrasts(attr(X, "contrasts")), n = nrow(X), dense = X, path = "dense",
                cache = new.env(parent = emptyenv()), alignment = alignment)
    out["dense"] <- list(X) # keep the element even when X is NULL
    class(out) <- "xtx_matrix"
    out
}

#' @export
as.matrix.xtx_matrix <- function(x, ...) {
    if (xtx_is_comb(x)) {
        return(xtx_comb_dense(x))
    }
    if (identical(x$path, "dense")) {
        design_threads() # (in a forked process: one thread, also for the BLAS that reads this next)
        ans <- x$dense
        if (!identical(attr(ans, "contrasts"), x$contrasts)) attr(ans, "contrasts") <- x$contrasts
        return(ans)
    }
    contrasts <- x$contrasts
    vars <- xtx_vars(x)
    if (isTRUE(attr(vars, "xtx_repeated"))) {
        attr(vars, "row.names") <- xtx_row_names(vars)
        x <- list(setup = .subset2(x, "setup"), vars = vars)
    }
    ans <- .Call(C_xtx_fill, x, NULL, design_threads())
    if (!is.null(contrasts)) {
        attr(ans, "contrasts") <- contrasts
    }
    ans
}

#' @export
dim.xtx_matrix <- function(x) {
    if (xtx_is_comb(x)) {
        return(dim(x$design))
    }
    if (identical(x$path, "dense")) {
        return(dim(x$dense))
    }
    c(x$n, length(xtx_layout(x)$xnames))
}

#' @export
dimnames.xtx_matrix <- function(x) {
    if (xtx_is_comb(x)) {
        return(dimnames(x$design))
    }
    if (identical(x$path, "dense")) {
        return(dimnames(x$dense))
    }
    vars <- xtx_vars(x)
    rn <- if (isTRUE(attr(vars, "xtx_repeated"))) xtx_row_names(vars) else attr(vars, "row.names")
    list(if (length(rn)) as.character(rn), xtx_layout(x)$xnames)
}

## colnames() in this package. That of base R asks a design for its row names
## too, which are made only then and take far longer than a product.
colnames <- function(x, ...) {
    if (xtx_is_sub(x) && !xtx_is_remote(x)) {
        return(colnames(xtx_sub_of(x))[xtx_sub_cols(x)])
    }
    if (!inherits(x, "xtx_matrix")) {
        return(base::colnames(x, ...))
    }
    if (xtx_is_comb(x)) {
        x <- x$design
    }
    if (identical(x$path, "dense")) base::colnames(x$dense) else xtx_layout(x)$xnames
}

#' @export
print.xtx_matrix <- function(x, ...) {
    d <- dim(x)
    cat(sprintf("<design_matrix: %d rows x %d columns>\n", d[1L], d[2L]))
    if (xtx_is_comb(x)) {
        cat(if (is.null(x$design2)) "scaled rows of one design\n" else "combination of two designs\n")
    }
    xtx_print_columns(colnames(x))
    invisible(x)
}

## The first column names of a design, for print().
xtx_print_columns <- function(cn) {
    if (!length(cn)) {
        return(invisible())
    }
    shown <- utils::head(cn, 8L)
    more <- if (length(cn) > 8L) sprintf(" ... (%d more)", length(cn) - 8L) else ""
    cat("columns:", paste(shown, collapse = ", "), more, "\n")
}

## as.ts(): a dense time series, so that ar() (prewhitened HAC estimators:
## sandwich::NeweyWest(), kernHAC()) works on a design; ts() would treat the
## design, a list, as its columns.
#' @rdname design_methods
#' @export
as.ts.xtx_matrix <- function(x, ...) stats::as.ts(as.matrix(x), ...)
