options(xtx.threads = 1L)
library(XtX)
folder <- commandArgs(TRUE)[1]
read <- function(name) as.matrix(read.table(file.path(folder, name)))
X <- read("X")
Z <- read("Z")
u <- drop(read("u"))
w <- drop(read("w"))
key <- drop(read("k"))
b <- drop(read("b"))
V <- read("V")
check <- function(got) {
    max(vapply(names(got), function(k) {
        ref <- read(k)
        x <- as.matrix(got[[k]])
        stopifnot(identical(dim(x), dim(ref)))
        if (k == "H") stopifnot(identical(unname(x), unname(t(x))))
        error <- max(abs(x - ref) / (1 + abs(ref)))
        stopifnot(is.finite(error), error < 2e-13)
        error
    }, 0))
}
products <- function(X, Z, u, w) {
    list(g = crossprod(X, u), H = crossprod(X, X * w), B = crossprod(X, Z * w))
}
finish <- function(g) list(meat = crossprod(g))
bind <- design_compile(products, designs = c("X", "Z"), rows = c("u", "w"), coefficients = NULL)
D <- design_matrix(~ x + f, data.frame(x = X[, 2], f = factor(X[, 3])))
stopifnot(all(as.matrix(D) == X))
cases <- list(dense = design_matrix(X), factor = D)
for (label in names(cases)) for (nt in c(1L, 4L)) {
    options(xtx.threads = nt)
    A <- cases[[label]]
    bound <- list(X = A, Z = Z)
    step <- bind(bound)
    got <- step(u = u, w = w)
    got$pred <- A %*% b
    got$diag <- quadratic_diagonal(A, V)
    got$scores <- bind(bound, by = key)(u = u, w = w, outputs = "g")$g
    got$meat <- bind(bound, by = key, then = finish)(u = u, w = w)$meat
    worst <- check(got)
    for (outputs in list("g", "H", "B", c("B", "H", "g"))) {
        one <- step(u = u, w = w, outputs = outputs)
        stopifnot(identical(one, step(u = u, w = w, outputs = outputs)))
        worst <- max(worst, check(one))
    }
    direct <- products(A, design_matrix(Z), u, w)
    block <- design_fuse({list(g = crossprod(A, u), H = crossprod(A, A * w))})
    cat("R", label, nt, max(worst, check(direct), check(block)), "\n")
}

options(xtx.threads = 1L)
near <- cbind(X, X[, 2] + 1e-4 * Z[, 2])
decomp <- qr(near)
stopifnot(identical(decomp$pivot, 1:4))
ref_b <- qr.coef(decomp, u)
ref_se <- sqrt(rowSums(solve(qr.R(decomp))^2) * sum(qr.resid(decomp, u)^2) / (length(u) - 4L))
fit <- bind(list(X = near, Z = Z))(u = u, w = rep(1, length(u)), outputs = c("H", "g"))
coef <- as.vector(solve(fit$H, fit$g))
se <- sqrt(diag(solve(fit$H)) * sum((u - near %*% coef)^2) / (length(u) - 4L))
gap <- max(abs(c(coef, se) - c(ref_b, ref_se)) / (1 + abs(c(ref_b, ref_se))))
cat("R near-collinear condition and scaled gap", kappa(near, exact = TRUE), gap, "\n")
stopifnot(gap < 5e-6)
