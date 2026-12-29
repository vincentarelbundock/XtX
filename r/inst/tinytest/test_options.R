## The options of the package (xtx#nzb8). Every option that the code reads
## is a public one, listed in the section Options of ?XtX and nowhere else
## in full, or a developer switch, listed here and in CONTRIBUTING.md
## ("Developer options"); and every option listed is read.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
public <- c(
    "xtx.chunk_size",
    "xtx.dedup",
    "xtx.remote_compress",
    "xtx.remote_compress_max",
    "xtx.remote_compress_ratio",
    "xtx.remote_max_rows",
    "xtx.structured",
    "xtx.threads"
)
developer <- c(
    "xtx.fe_center",
    "xtx.fold",
    "xtx.graph_tiles",
    "xtx.qr_center",
    "xtx.remote_assemble_cap",
    "xtx.remote_center",
    "xtx.remote_debug",
    "xtx.sql_log"
)
## (one more developer switch, xtx.implicit_contrasts, is read in C,
## r/src/modelmatrix.c, so the R code below does not show it;
## test_implicit_contrasts.R sets it)
named <- function(x) sort(unique(unlist(regmatches(x, gregexpr("xtx\\.[a-z_]+", x)))))

## the options read: getOption("xtx.*") in the functions of the namespace
ns <- asNamespace("XtX")
code <- unlist(lapply(ls(ns, all.names = TRUE), function(nm) {
    f <- get(nm, envir = ns)
    if (is.function(f)) paste(deparse(f), collapse = " ")
}))
read <- named(unlist(regmatches(code, gregexpr("getOption\\(\\s*\"xtx\\.[a-z_]+", code))))
expect_identical(read, sort(c(public, developer)))

## the help pages: the page of the package lists the public options, all of
## them and no other; the other pages name options of that list only
db <- tryCatch(tools::Rd_db("XtX"), error = function(e) NULL)
if (length(db)) {
    text <- vapply(db, function(rd) paste(as.character(rd), collapse = ""), "")
    expect_identical(named(text[["XtX-package.Rd"]]), public)
    for (page in names(text)) {
        expect_true(all(named(text[[page]]) %in% public), info = page)
    }
}

## an invalid value is an error when the option is read
op <- options(xtx.threads = 1.5)
expect_error(XtX:::design_threads(), "number of threads")
options(xtx.threads = "2")
expect_error(XtX:::design_threads(), "number of threads")
options(op)
op <- options(xtx.remote_compress = "always")
expect_error(XtX:::xtx_compress_mode(), "xtx.remote_compress")
options(op)

## The defaults are read once when the shared library is loaded.
expect_identical(XtX:::the$table_cap, 2^23)
expect_identical(XtX:::the$compress_max, 1e6)
expect_identical(XtX:::xtx_compress_rule("products", 1000), list(numeric = 8L, ratio = 0.01, cap = 500))
