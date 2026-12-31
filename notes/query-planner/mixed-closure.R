## Does exact support closure occur with host QR and Cholesky factors?
## Derive the supports from the actual nonzeros in one row per group.
set.seed(705)
n <- 20000L
d <- data.frame(g = factor(sample.int(32, n, TRUE)), x = rnorm(n), y = rnorm(n))
cat("formula,method,p,groups,closed,max_abs\n")
for (f in list(~ g * (x+y), ~ 0+g+g:x+g:y)) {
    X <- model.matrix(f, d)
    fit <- qr(X)
    for (method in c("chol", "qr")) {
        U <- if (method == "chol") chol(crossprod(X)) else qr.R(fit)
        A <- if (method == "chol") X else X[, fit$pivot]
        h <- colSums(forwardsolve(t(U), t(A))^2)
        groups <- split(seq_len(n), d$g)
        ok <- 0
        err <- NA_real_
        for (i in groups) {
            j <- which(A[i[1], ] != 0)
            if (any(U[j, -j, drop = FALSE] != 0)) next
            ok <- ok + 1
            reduced <- colSums(forwardsolve(t(U[j, j, drop = FALSE]), t(A[i, j, drop = FALSE]))^2)
            stopifnot(isTRUE(all.equal(reduced, h[i], tolerance = 1e-12)))
            err <- max(err, abs(h[i] - reduced), na.rm = TRUE)
        }
        cat(deparse(f), method, ncol(X), length(groups), ok, err, sep = ",")
        cat("\n")
    }
}
