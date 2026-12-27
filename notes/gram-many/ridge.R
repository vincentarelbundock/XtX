# Solve several weighted ridge regressions using only the public XtX API.
# Columns follow independent PCG recurrences, sharing operator calls.
# Use a strictly positive penalty here so every system is positive definite.
ridge_many <- function(plan, Y, w, ridge, tol = 1e-9, maxit = 200L) {
    stopifnot(is.matrix(Y), length(w) == nrow(Y), length(ridge) == 1L,
              ridge > 0, tol > 0, maxit > 0)
    A <- XtX::gram_operator(plan, weights = w, ridge = ridge, rhs = w * Y)
    R <- A$transpose
    B <- R * 0
    target <- tol * sqrt(colSums(R^2))
    active <- which(target > 0)
    if (!length(active)) return(B)
    Z <- A$precondition(R)
    P <- Z
    rz <- colSums(R * Z)
    for (i in seq_len(maxit)) {
        j <- active
        direction <- P[, j, drop = FALSE]
        AP <- A$mult(direction)
        curvature <- colSums(direction * AP)
        if (any(!is.finite(curvature) | curvature <= 0)) stop("Nonpositive curvature")
        step <- rz[j] / curvature
        B[, j] <- B[, j, drop = FALSE] + sweep(direction, 2, step, "*")
        R[, j] <- R[, j, drop = FALSE] - sweep(AP, 2, step, "*")
        active <- which(sqrt(colSums(R^2)) > target)
        if (!length(active)) return(B)
        j <- active
        remaining <- R[, j, drop = FALSE]
        Z <- A$precondition(remaining)
        next_rz <- colSums(remaining * Z)
        P[, j] <- Z + sweep(P[, j, drop = FALSE], 2, next_rz / rz[j], "*")
        rz[j] <- next_rz
    }
    stop("PCG did not converge")
}

# Small verification only. The solver above never forms the full Gram.
set.seed(117)
d <- data.frame(g = gl(8, 100), h = gl(5, 20, 800), x = rnorm(800))
D <- XtX::design_matrix(~ (g + h) * x, d)
plan <- XtX::design_prepare(D)
Y <- cbind(first = d$x + rnorm(800), second = rnorm(800), zero = 0)
for (w in list(rep(1, 800), runif(800))) {
    B <- ridge_many(plan, Y, w, 0.5)
    X <- as.matrix(D)
    ref <- solve(crossprod(X, w * X) + diag(0.5, ncol(X)), crossprod(X, w * Y))
    stopifnot(max(abs(B - ref)) < 1e-7)
}
