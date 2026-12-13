## Regenerates the remote golden corpus: run from anywhere with
##   Rscript inst/remote-golden/make.R   (from r/, XtX installed, DBI and duckdb)
## See README.md. Review the diff of the written files.

library(XtX)
here <- local({
    a <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
    if (length(a)) dirname(normalizePath(a)) else "inst/remote-golden"
})
source(file.path(here, "cases.R"))

## data.csv: decimal text; every value is exact in binary
d <- golden_data()
d$lg <- ifelse(d$lg, "true", "false")
write.table(d, file.path(here, "data.csv"), sep = ",", quote = FALSE, row.names = FALSE)

con <- DBI::dbConnect(duckdb::duckdb())
on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
invisible(golden_table(con, here))

hex <- function(x) sprintf("%a", as.numeric(x))
specs <- statements <- products <- character()
for (case in golden_cases) {
    r <- golden_run(case, con)
    specs <- c(
        specs,
        XtX:::xtx_json(list(name = case$name, formula = deparse(case$formula), spec = r$spec, request = r$request))
    )
    statements <- c(
        statements,
        sprintf("@ %s setup %d", case$name, length(r$setup)),
        r$setup,
        sprintf("@ %s scan %d", case$name, length(r$scan)),
        r$scan
    )
    for (key in names(r$values)) {
        v <- r$values[[key]]
        if (is.null(v)) {
            next
        }
        v <- if (is.matrix(v)) v else matrix(v, length(v), 1L)
        products <- c(
            products,
            sprintf("@ %s %s %d %d", case$name, key, nrow(v), ncol(v)),
            paste(hex(v), collapse = " ")
        )
    }
}
writeLines(specs, file.path(here, "specs.jsonl"))
writeLines(statements, file.path(here, "statements.txt"))
writeLines(products, file.path(here, "products.txt"))
cat(sprintf("%d cases, %d statements\n", length(golden_cases), sum(!grepl("^@ ", statements))))
