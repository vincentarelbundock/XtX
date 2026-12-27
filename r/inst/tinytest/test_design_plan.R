if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(922)
n <- 12527
d <- data.frame(x = rnorm(n), g = factor(sample(1:6, n, TRUE)), f = factor(sample(1:6, n, TRUE)))
w <- runif(n)
w[seq(1,n,10)] <- 0
Y <- cbind(y = rnorm(n), z = runif(n))
by <- sample(letters[1:13], n, TRUE)
D <- design_matrix(~ x*g, d)
for (A in list(D, design_matrix(~ g*x, d), design_matrix(~g, d),
               design_matrix(~x + g + x:f, d), design_matrix(~g + f*x, d),
               design_matrix(~g*x, d, contrasts.arg = list(g = "contr.sum")),
               design_matrix(~poly(x, 3), d), design_matrix(~x, d),
               as.matrix(D), w*D, D[, 1:3], matrix(seq_len(3L), n, 3L, byrow = TRUE,
                   dimnames = list(NULL, letters[1:3])))) {
    P <- design_prepare(A)
    X <- as.matrix(A)
    p <- ncol(X)
    b <- rnorm(p)
    H <- crossprod(X, w * X)
    G <- rowsum(X * Y[,1L], by, reorder = FALSE)
    Z <- design_eval(P, rhs = Y, weights = w, outputs = c("transpose", "info", "diagonal", "scores"), by = by)
    expect_equal(Z$info, H)
    expect_equal(Z$transpose, crossprod(X,Y))
    expect_equal(Z$diagonal, diag(H))
    expect_equal(Z$scores, G)
    z <- design_eval(P, rhs = Y, weights = w, outputs = c("transpose", "diagonal", "scores"), by = by)
    expect_equal(z, Z[names(z)])
    expect_equal(design_eval(P, weights = w)$info, H)
    expect_equal(design_eval(P, outputs = "diagonal")$diagonal, diag(crossprod(X)))
    F <- function(eta, rows, order) {
        list(gradient = Y[rows,1L], hessian = w[rows])
    }
    z <- design_eval(P, b, F, outputs = c("gradient", "diagonal", "scores", "eta", "curvature"), by = by)
    expect_equal(z$gradient, drop(crossprod(X,Y[,1L])))
    expect_equal(z$diagonal, diag(H))
    expect_equal(z$scores, G)
    expect_equal(z$eta, as.vector(X%*%b))
    expect_equal(z$curvature, w)
    expect_equal(design_eval(P,b,F,outputs = "diagonal"), list(diagonal = diag(H)))
    expect_equal(design_eval(P,b,F,outputs = "info"), list(info = H))
    expect_equal(design_eval(P,b,F,outputs = "scores",by = by), list(scores = G))
    expect_equal(design_eval(P,b,F,outputs = c("curvature", "info", "scores"),by = by),
                 list(curvature = w, info = H, scores = G))
    ridge <- runif(p)
    op <- gram_operator(P, w, ridge, rhs = Y[,1L])
    expect_equal(op$transpose, drop(crossprod(X, Y[,1L])))
    expect_equal(op$diagonal, diag(H) + ridge)
    expect_equal(op$mult(b), drop(H %*% b) + ridge*b)
    expect_equal(gram_operator(P,w,ridge,FALSE)$precondition(b), b / (diag(H) + ridge))
    expect_equal(gram_operator(P)$mult(b), drop(crossprod(X, X %*% b)))
}
expect_true(gram_operator(D)$compact)
expect_true(gram_operator(design_matrix(~g,d))$compact)
expect_false(gram_operator(design_matrix(~x + g + x:f, d))$compact)
expect_true(gram_operator(design_matrix(~x + g + f, d))$compact)
P <- unserialize(serialize(design_prepare(D), NULL))
expect_equal(gram_operator(P)$mult(rep(1,ncol(D))), gram_operator(D)$mult(rep(1,ncol(D))))
expect_error(design_prepare(matrix(Inf)))
expect_error(gram_operator(P, -w)$precondition(numeric(ncol(D))))
expect_error(gram_operator(P, w, -1))
expect_error(gram_operator(P)$mult(1))
expect_error(design_eval(P, rep(1,ncol(D)), F, outputs = "scores"))
expect_error(design_eval(P, rep(1,ncol(D)), F, outputs = "bad"))
expect_error(design_eval(P, by = by))
expect_error(design_eval(P, rhs = Y, by = NA))
expect_error(design_eval(P, rhs = Y[-1, ]))
expect_error(design_eval(P, rhs = Y, weights = w[-1]))
for (form in list(~ g, ~ g*x, ~ x*g)) {
    A <- design_matrix(form, d)
    ridge <- runif(ncol(A))
    v <- rnorm(ncol(A))
    op <- gram_operator(A, w, ridge)
    expect_equal(op$precondition(v), solve(crossprod(A, weights = w) + diag(ridge), v))
    expect_equal(op$mult(op$precondition(v)), setNames(v, colnames(A)))
}
singular <- gram_operator(D, numeric(n))
expect_equal(singular$mult(rep(1,ncol(D))), setNames(numeric(ncol(D)),colnames(D)))
expect_true(all(is.finite(singular$precondition(rep(1,ncol(D))))))
expect_error(design_prepare(design_matrix(~ x, d, output = "plan")))
expect_equal(design_eval(P, rhs = Y[,1L], weights = w, outputs = c("transpose", "diagonal"))$transpose[,1L],
             drop(crossprod(as.matrix(D), Y[,1L])))

expect_error(design_eval(P, b, F, rhs = Y))
expect_error(design_eval(P, outputs = "transpose"))
expect_error(design_eval(P, rhs = Y, outputs = "gradient"))
expect_equal(design_eval(P, rhs = Y, by = by, outputs = "scores")$scores,
             rowsum(as.matrix(D) * Y[,1L], by, reorder = FALSE))
expect_equal(names(design_eval(P, rhs = Y, weights = w, outputs = c("info", "transpose"))),
             c("info", "transpose"))
