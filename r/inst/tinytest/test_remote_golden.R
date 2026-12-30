## The SQL the remote engine sends is frozen in inst/remote-golden (see its
## README.md): the statements of building each design and of its product,
## and the products. A change of the generated SQL shows up here; regenerate
## the corpus with inst/remote-golden/make.R when the change is intended.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
library(XtX)

dir <- system.file("remote-golden", package = "XtX")
if (!nzchar(dir)) {
    dir <- file.path("..", "remote-golden")
}
if (!file.exists(file.path(dir, "statements.txt"))) {
    exit_file("remote golden corpus not found")
}
source(file.path(dir, "cases.R"))

## statements.txt: "@ <case> <setup|scan> <count>" then that many lines
read_statements <- function(file) {
    lines <- readLines(file)
    out <- list()
    i <- 1L
    while (i <= length(lines)) {
        h <- strsplit(lines[i], " ")[[1L]]
        k <- as.integer(h[4L])
        out[[h[2L]]][[h[3L]]] <- lines[i + seq_len(k)]
        i <- i + k + 1L
    }
    out
}
## products.txt: "@ <case> <key> <nrow> <ncol>" then the hex floats, column-major
read_products <- function(file) {
    lines <- readLines(file)
    out <- list()
    for (i in seq(1L, length(lines), by = 2L)) {
        h <- strsplit(lines[i], " ")[[1L]]
        v <- if (nzchar(lines[i + 1L])) as.numeric(strsplit(lines[i + 1L], " ")[[1L]]) else numeric()
        out[[h[2L]]][[h[3L]]] <- matrix(v, as.integer(h[4L]), as.integer(h[5L]))
    }
    out
}
stmts <- read_statements(file.path(dir, "statements.txt"))
prods <- read_products(file.path(dir, "products.txt"))
close_enough <- function(a, b) {
    a <- unname(as.matrix(a))
    b <- unname(as.matrix(b))
    identical(dim(a), dim(b)) &&
        (all(a == b | (is.na(a) & is.na(b))) ||
            isTRUE(all.equal(a, b, tolerance = 1e-10)))
}

source("helpers.R")
con <- test_con()
golden_table(con, dir)

for (case in golden_cases) {
    info <- case$name
    r <- golden_run(case, con)
    expect_identical(r$setup, stmts[[case$name]]$setup, info = paste(info, "setup statements"))
    expect_identical(r$scan, stmts[[case$name]]$scan, info = paste(info, "scan statements"))
    for (key in names(r$values)) {
        v <- r$values[[key]]
        if (is.null(v)) {
            next
        }
        v <- if (is.matrix(v)) v else matrix(v, length(v), 1L)
        expect_true(close_enough(v, prods[[case$name]][[key]]), info = paste(info, key))
    }
}
test_con_done(con)

