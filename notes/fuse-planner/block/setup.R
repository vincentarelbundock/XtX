suppressMessages({library(XtX); library(DBI)})
set.seed(1)
n <- 500
d <- data.frame(id = seq_len(n), y = rnorm(n), x = rnorm(n), z = rnorm(n), f = sample(letters[1:4], n, TRUE), h = sample(LETTERS[1:6], n, TRUE), w = runif(n))
con <- dbConnect(duckdb::duckdb())
dbWriteTable(con, "d", d)
mk <- function() design_matrix(~ x + z + f, con, table = "d")
X <- model.matrix(~ x + z + f, d)
D <- mk(); M <- design_matrix(~ x + z + f, d)
show <- function(label, expr) { r <- tryCatch(withCallingHandlers(expr, warning=function(w){cat("  warning:", conditionMessage(w), "\n"); invokeRestart("muffleWarning")}), error = function(e) structure(list(m=conditionMessage(e)), class="ERR"))
  if (inherits(r, "ERR")) cat(label, "-> ERROR:", r$m, "\n") else { cat(label, "-> ", class(r)[1], " "); str(r, max.level=1, give.attr=FALSE) }; invisible(r) }
