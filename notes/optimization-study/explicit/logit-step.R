# Compare the algebra of one regular, canonical logistic step. This does
# not include solver, initialization, step halving or final inference.
library(XtX)
options(xtx.threads = 1L)
n <- 65536L
X <- design_matrix(~ x, data.frame(x = seq(-2, 2, length.out = n)))
beta <- c(0.2, 0.7)
y <- rep(c(0, 1), n / 2)
stopifnot(isTRUE(all.equal(design_fuse({plogis(X %*% beta)}), stats::plogis(X %*% beta))))
normal <- design_fuse({
    eta <- X %*% beta
    mu <- plogis(eta)
    w <- mu * (1 - mu)
    z <- eta + (y - mu) / w
    list(A = crossprod(X, w * X), b = crossprod(X, w * z))
})
M <- as.matrix(X)
mu <- as.vector(plogis(M %*% beta))
out <- list(gradient = crossprod(M, mu - y), hessian = crossprod(M, (mu * (1 - mu)) * M))
errors <- c(gram = max(abs(normal$A - out$hessian)),
            rhs = max(abs(normal$b - (out$hessian %*% beta - out$gradient))))
print(errors)
stopifnot(all(errors < 1e-8))
