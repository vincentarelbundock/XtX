suppressMessages(library(XtX)); set.seed(1); M <- design_matrix(~x, data.frame(x=rnorm(50))); y <- rnorm(50); big <- function(D) { out <- NULL; for (j in 1:2) out <- c(out, sum(D %*% c(1, j))); out }
t1 <- function(l, e) cat(l, tryCatch({ v <- e; paste(class(v)[1], paste(format(unlist(lapply(v, function(z) if (inherits(z, "xtx_graph_node")) NA else as.numeric(z)))[1:3]), collapse=" ")) }, error = function(e) paste("ERROR", conditionMessage(e))), "\n")
t1("a <- NULL:", design_fuse({ a <- NULL; list(sum(y), crossprod(M, y)) }))
t1("helper that grows a vector:", design_fuse({ list(big(M)) })); t1("alone:", list(big(M)))
t1("tapply over groups:", design_fuse({ e <- M %*% c(1, 1); list(sapply(split(seq_along(y), y > 0), function(i) sum(y[i])), sum(e)) }))
t1("switch/repeat:", design_fuse({ k <- 0; repeat { k <- k + 1; if (k > 2) break }; list(k, sum(M %*% c(1, 1))) }))
