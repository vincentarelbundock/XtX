# From the repository root, run Rscript notes/optimization-study/architecture/remote.R
library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
invisible(DBI::dbExecute(con, paste(
    "CREATE TABLE d AS SELECT i::DOUBLE x, sin(i) y, (i%4+1)::DOUBLE w,",
    "(i%3+1)::DOUBLE s FROM range(1000) t(i)")))
D <- design_matrix(~ x, con, table = "d")
y <- with(D, y)
w <- with(D, w)
s <- with(D, s)
invisible(crossprod(D)) # Exclude first-use metadata.
log <- new.env()
options(xtx.sql_log = log)
count <- function(label, expr) {
    log$sql <- NULL
    force(expr)
    cat(label, length(log$sql), "\n")
    invisible(expr)
}
three <- c("xtx", "xty", "yty")
six <- c(three, "xtwx", "xtwy", "ytwy")
products <- function(X, y, w) design_products(X, y = y, w = w, outputs = six)
for (X in list(D, s * D)) {
    cat(if (identical(X, D)) "D\n" else "s * D\n")
    count("three products", design_products(X, y = y, outputs = three))
    count("diagonal and X'y", design_products(X, y = y, outputs = c("diag_xtx", "xty")))
    count("lazy columns", design_products(X, b = c(1, 1), V = diag(2), outputs = c("xb", "eta", "diag_xvxt")))
    ref <- count("six products", products(X, y, w))
    graph <- count("six graph", design_fuse({
        list(xtx = crossprod(X), xty = crossprod(X, y), yty = sum(y^2),
             xtwx = crossprod(X, w * X), xtwy = crossprod(X, w * y), ytwy = sum(w * y^2))
    }))
    batches <- count("six streamed", design_reduce(X, products, y = y, w = w))
    for (result in list(graph, batches)) for (k in six)
        stopifnot(isTRUE(all.equal(as.numeric(ref[[k]]), as.numeric(result[[k]]))))
}
DBI::dbDisconnect(con)
