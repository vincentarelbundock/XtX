lmXtX <- function(formula, data) {
    D <- design_matrix(formula, data)
    y <- with(D, eval(formula[[2]]))             # the response, rows as in D
    Q <- qr(D)                                   # Cholesky factor of X'X, pivoted as lm()
    b <- qr.coef(Q, y)                           # NA for aliased columns
    fitted <- qr.fitted(Q, y)
    e <- y - fitted
    r <- Q$rank
    df <- nrow(D) - r
    s <- sqrt(sum(e^2) / df)
    se <- b                                      # NA for aliased columns
    k <- seq_len(r)
    se[Q$pivot[k]] <- s * sqrt(diag(chol2inv(qr.R(Q)[k, k, drop = FALSE])))
    list(coefficients = b, se = se, rank = r, df.residual = df,
         residuals = e, s = s, fitted.values = fitted)
}
