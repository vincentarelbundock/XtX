source("setup.R")
suppressMessages(library(Matrix))
g <- design_groups(M, d["f"]); w <- d$w; y <- d$y; beta <- rep(.1, ncol(M)); V <- diag(ncol(M))
gr <- design_groups(D, "f"); gl <- design_groups(D, "f", lazy=TRUE); yr <- with(D, y); wr <- with(D, w)
s <- design_matrix(~ x, function(i) d[(100*i-99):(100*i), ], n_chunks = 5, prototype = d)
E <- alist(
 crossprod(M), crossprod(M, y), crossprod(M, weights = w), crossprod(w*M, y), M %*% beta, colSums(M), colMeans(M), rowSums(M), rowMeans(M),
 tcrossprod(t(M)), t(M) %*% y, qr(M)$rank, qr.coef(qr(M), y), qr.fitted(qr(M), y), quadratic_diagonal(M, V), gram_diagonal(M), gram_operator(M)$mult(beta),
 design_finite(M), rowsum(M, d$f), design_statistic(M, "mean", by = g), design_statistic(g, "counts"), g %*% design_statistic(y, "mean", by = g), crossprod(g, M),
 design_reduce(M, function(X, y) list(a = crossprod(X), b = crossprod(X, y)), y = y), design_reduce(s, function(X) crossprod(X)), design_reduce(M, compress=TRUE)$rows,
 as.matrix(M), M[1:10, ], crossprod(M[, 2:3]), solve(crossprod(M)), chol(crossprod(M)), diag(crossprod(M)), design_sweep(M, crossprod(M)), as(M, "CsparseMatrix"), as.ts(M),
 crossprod(M, by = d$f), with(M, x), cbind(M, y), dim(M), M - M, design_matrices(y ~ x, d)$response, sum(M %*% beta), max(M %*% beta), round(crossprod(M), 2), crossprod(M)[2, 2], crossprod(M) %*% beta, outer(colSums(M), colSums(M)), sweep(as.matrix(M), 2, colMeans(M)), eigen(crossprod(M))$values, det(crossprod(M)), names(colSums(M)), rownames(crossprod(M)), nrow(crossprod(M)), length(colSums(M)), is.numeric(crossprod(M)), rev(colSums(M)), colSums(M)[["x"]], unname(colSums(M)), rbind(colSums(M), colMeans(M)), pmax(colSums(M), 0), ifelse(colSums(M) > 0, 1, 0), apply(crossprod(M), 1, sum), var(M %*% beta), quantile(M %*% beta), all.equal(crossprod(M), crossprod(M)), identical(crossprod(M), crossprod(M)), isTRUE(sum(M %*% beta) > 0), as.numeric(crossprod(M)), max(abs(crossprod(M))), crossprod(M) == t(crossprod(M)), kappa(crossprod(M)), drop(crossprod(M, y)), sprintf("%f", sum(M %*% beta)), paste(sum(M %*% beta)), if (sum(M %*% beta) > 0) 1 else 2, seq_len(nrow(crossprod(M))),
 unlist(lapply(1:2, function(i) sum(M %*% beta))), c(a = sum(M %*% beta), b = 1))
 norm1 <- function(z) { if (inherits(z, c("xtx_matrix","xtx_sub","xtx_remote","xtx_column"))) z <- as.matrix(z); if (isS4(z)) z <- as.matrix(z); z }
 cl <- function(e) tryCatch(list(v = suppressWarnings(suppressMessages(e))), error = function(e) list(err = conditionMessage(e)))
 ok <- 0
 for (e in E) { a <- cl(norm1(eval(e))); b <- cl(norm1(eval(bquote(design_fuse({ .(e) })))))
  same <- if (!is.null(a$err)) !is.null(b$err) else is.null(b$err) && isTRUE(tryCatch(all.equal(a$v, b$v), error = function(e) FALSE))
  if (same) ok <- ok + 1 else cat(sprintf("%-55s alone: %-28s block: %s\n", substr(paste(deparse(e), collapse=""),1,55), if (!is.null(a$err)) "ERR" else paste(class(a$v), collapse="/"), if (!is.null(b$err)) paste("ERR", substr(b$err,1,90)) else paste("DIFFERENT", paste(class(b$v), collapse="/"), paste(utils::head(format(tryCatch(unlist(b$v), error=function(e) "?")),3), collapse=" "))))
 }
 cat(ok, "of", length(E), "the same\n")
