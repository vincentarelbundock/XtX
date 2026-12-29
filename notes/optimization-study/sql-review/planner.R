## Run once per build, keeping the baseline plans outside the checkout.
library(XtX)
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2, args[1] %in% c("save", "check"))
print(find.package("XtX"))
con <- DBI::dbConnect(duckdb::duckdb())
set.seed(219)
plans <- lapply(seq_len(200), function(i) {
    n <- sample(1:100, 1)
    cells <- sample(c(2L, 3L, 4L, 1000L), 8, replace = TRUE)
    U <- lapply(seq_len(n), function(j) sample(1:8, sample(0:3, 1), replace = TRUE))
    expr <- sample(letters, n, replace = TRUE)
    by <- if (i %% 5 == 0) "byvar" else character()
    .Call(XtX:::C_xtx_c_sql_scan, "SELECT 1", cells, by, NA_real_, 100, U, expr, rep(TRUE, n))
})
for (p in c(40L, 80L, 120L)) {
    vars <- paste0("x", seq_len(p))
    df <- as.data.frame(matrix(0, 1, p, dimnames = list(NULL, vars)))
    DBI::dbWriteTable(con, "d", df, overwrite = TRUE)
    D <- design_matrix(reformulate(vars, intercept = FALSE), con, table = "d")
    for (w in list(NULL, "1.0")) {
        plan <- function() XtX:::xtx_sql_request(D, "moments", list(w = w, bad = XtX:::xtx_sql_na_parts(D)))
        plans[[length(plans) + 1]] <- plan()
        stopifnot(identical(plan()$sql, XtX:::xtx_sql_moments(D, w = w, sql_only = TRUE)))
        reps <- if (p < 50) 12 else if (p < 100) 5 else 2
        ts <- replicate(3, system.time(for (i in seq_len(reps)) plan())["elapsed"]) * 1000 / reps
        cat(p, if (is.null(w)) "plain" else "weighted", "median", median(ts), "ms\n")
    }
}
DBI::dbDisconnect(con, shutdown = TRUE)
if (args[1] == "save") {
    saveRDS(plans, args[2])
} else {
    stopifnot(identical(plans, readRDS(args[2])))
    cat(length(plans), "identical plans\n")
}
