## SQL text belongs in the C core, once for R and Python: a new text is a line
## of the tables in c/src/sqltext.c. This counts the strings that look like
## SQL in the R code, except those of messages; test_sql_in_core.py counts
## those of Python. Some are regular expressions, or the macros of functions
## that only R has.
if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

strings <- function(x) {
    if (missing(x) || (is.call(x) && deparse(x[[1L]])[1L] %in% c("stop", "warning"))) return()
    if (is.character(x)) return(x)
    if (is.recursive(x) && !is.environment(x) && !is.primitive(x)) unlist(lapply(as.list(x), strings))
}
keywords <- "\\b(SELECT|FROM|WHERE|BY|CASE|WHEN|CAST|SUM|COUNT|MIN|MAX|COALESCE|NULLIF|JOIN|OVER|AS|AND|OR|NOT|NULL|CREATE|DROP|LIMIT)\\b"
calls <- "\\b(isnan|isinf|isfinite|abs|exp|ln|sqrt|floor|pow|greatest|least|lambda)\\b *\\(|[sl]\\.%s"
found <- strings(as.list(asNamespace("XtX"), all.names = TRUE))
found <- found[grepl(keywords, found) | grepl(calls, found)]
expect_identical(length(found), 92L, info = paste(c(
    "More SQL in R: write it in c/src/sqltext.c. Less: lower the number in this test.", found
), collapse = "\n"))
