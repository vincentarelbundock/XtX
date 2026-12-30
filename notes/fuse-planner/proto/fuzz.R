suppressMessages(library(XtX)); options(xtx.threads = 1, warn = -1); set.seed(1); n <- 300
source("newplan.R"); ns <- asNamespace("XtX"); unlockBinding("xtx_graph_tile_plans", ns); neu <- get("xtx_graph_tile_plans", ns); old <- xtx_graph_tile_plans_old
ran <- 0L; te <- get("xtx_graph_tile_eval", ns); unlockBinding("xtx_graph_tile_eval", ns); assign("xtx_graph_tile_eval", function(...) { z <- te(...); if (!is.null(z)) ran <<- ran + 1L; z }, ns)
d <- data.frame(x = rnorm(n), f = sample(letters[1:3], n, TRUE)); D <- design_matrix(~x+f, d); X <- design_matrix(~x, d); b <- rep(.1, 4); b2 <- rep(.2, 4); c0 <- c(.1, .3); y <- rnorm(n); w <- runif(n)+.1; i <- sample(0:2, n, TRUE); Y <- matrix(rnorm(n), dimnames = list(NULL, "yy")); t0 <- y > 0
s <- function(x) x[sample.int(length(x), 1L)]
make <- function(seed) { set.seed(seed); nm <- c("e","e","e","y","w","i","Y","t0","0.5","2","1L"); lines <- "e <- D %*% b"
  for (k in seq_len(sample(6, 1))) { a <- s(nm); z <- s(nm); r <- s(c(sprintf("%s %s %s", a, s(c("+","-","*","/")), z), sprintf("%s + e", a), sprintf("%s(e)", s(c("exp","abs","sign","sqrt","log1p","expm1","-"))), sprintf("plogis(%s)", s(c("e","y"))), sprintf("e < %s", z), "1 - 2 * (e < 0)", "D %*% b2", sprintf("%s^2", a), sprintf("exp(%s)", nm[length(nm)]))); lines <- c(lines, sprintf("v%d <- %s", k, r)); nm <- c(nm, sprintf("v%d", k)) }
  V <- c(grep("^v", nm, value = TRUE), "e"); o <- vapply(seq_len(sample(4, 1)), function(k) { v <- s(V); s(c(sprintf("crossprod(D, weights = %s)", v), sprintf("crossprod(D, %s * D)", v), sprintf("crossprod(D, %s)", v), sprintf("crossprod(D, %s)", v), sprintf("t(D) %%*%% %s", v), sprintf("sum(%s)", v), "crossprod(D)", if (runif(1) < .2) v)) }, "")
  sprintf("{ %s; list(%s) }", paste(lines, collapse = "; "), paste(o, collapse = ", ")) }
diff <- bad <- 0; cnt <- c(old = 0, new = 0)
for (k in seq.int(as.integer(commandArgs(TRUE)[1]), as.integer(commandArgs(TRUE)[2]))) { e <- str2lang(make(k)); r <- list()
  for (p in c("old", "new")) { assign("xtx_graph_tile_plans", if (p == "old") old else neu, ns); ran <- 0L; r[[p]] <- tryCatch(eval(bquote(design_fuse(.(e)))), error = function(x) "error"); cnt[p] <- cnt[p] + ran }
  if (identical(r$old, "error")) bad <- bad + 1
  if (!isTRUE(all.equal(r$old, r$new, tolerance = 1e-9))) { diff <- diff + 1; if (diff < 6) { cat(k, deparse(e), "\n"); print(all.equal(r$old, r$new)) } } }
cat("blocks", k, "raise", bad, "differences", diff, "row programs", names(cnt), cnt, "\n")
