if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
library(XtX)
source("helpers.R")

local({
    con <- test_con()
    on.exit(test_con_done(con))
    d <- data.frame(id = 1:6, x = 1:6, f = rep(LETTERS[1:3], 2), g = rep(letters[1:2], 3))
    DBI::dbWriteTable(con, "d", d)
    ca <- list(f = "contr.sum", g = "contr.helmert")
    for (formula in list(~ x * f * g, ~ f * poly(x, 2) * g)) {
        D <- suppressMessages(design_matrix(formula, con, table = "d", contrasts.arg = ca))
        X <- model.matrix(formula, d, contrasts.arg = ca)
        expect_true(all(vapply(D$sql_terms, function(t) is.null(t$C), NA)))
        cells <- design_cells(D, by = "id")
        expect_equal(unname(cells$X[order(cells$by), ]), unname(X), check.attributes = FALSE)
        j <- c(ncol(X), 1L, ncol(X), 3L)
        selected <- as.data.frame(XtX:::xtx_design_columns(D[, j]), keep = "id")
        expect_equal(unname(as.matrix(selected[order(selected$id), -1L])), unname(X[, j]))
        b <- seq_len(ncol(X))
        fit <- as.data.frame(D %*% b, keep = "id")
        expect_equal(fit$.fitted[order(fit$id)], unname(drop(X %*% b)))
        expect_equal(unname(crossprod(D)), unname(crossprod(X)))
    }

    ## An unused label may alias an observed SQL key or turn equality
    ## into NULL. Both corrupt predictions before the rows reach R.
    for (extra in c("01", "1.0", "foo", "2.5")) {
        levels <- list("factor(id)" = c(as.character(d$id), extra))
        expect_error(design_matrix(~ factor(id), con, table = "d", xlev = levels), "whole-number levels")
    }

    ## A 55 x 55 interaction would have occupied 9,150,625 entries
    ## in the former joint table, beyond the grid fallback's budget.
    wide <- data.frame(f = sprintf("f%02d", 1:55), g = sprintf("g%02d", 1:55))
    DBI::dbWriteTable(con, "wide", wide)
    W <- design_matrix(~ 0 + f:g, con, table = "wide")
    expect_equal(ncol(W), 3025)
    expect_equal(sum(colSums(W)), 55)
})
