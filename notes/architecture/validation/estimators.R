## End-to-end checks on a small deterministic fixture. Run from the worktree root.
library(XtX)
options(xtx.threads = 1L)

moments <- function(X, y) list(G = crossprod(X), r = crossprod(X, y))
scores <- function(X, y, b) {
    e <- y - as.vector(X %*% b)
    list(score = crossprod(X, e), meat = crossprod(X, X * (e * e)))
}
meat <- function(score) list(V = crossprod(score))
logistic <- function(X, y, b) {
    eta <- as.vector(X %*% b)
    p <- plogis(eta)
    w <- p * plogis(-eta)
    list(loss = sum(log1p(exp(eta)) - y * eta), g = crossprod(X, p - y), H = crossprod(X, X * w))
}
poisson_loss <- function(X, y, b) {
    eta <- as.vector(X %*% b)
    mu <- exp(eta)
    list(loss = sum(mu - y * eta), g = crossprod(X, mu - y), H = crossprod(X, X * mu))
}
gaussian_loss <- function(X, Z, b, a, y) {
    log_sd <- as.vector(Z %*% a)
    e <- y - as.vector(X %*% b)
    w <- exp(-2 * log_sd)
    u <- w * e
    q <- u * e
    list(loss = sum(log_sd + 0.5 * q + 0.9189385332046727),
         g = crossprod(X, -u), h = crossprod(Z, 1 - q), A = crossprod(X, X * w),
         B = crossprod(X, Z * (2 * u)), C = crossprod(Z, Z * (2 * q)))
}

check <- function(got, ref, tol = 2e-9) {
    stopifnot(identical(dim(got), dim(ref)), length(got) == length(ref), all(is.finite(got)),
              all(abs(got - ref) <= tol * (1 + abs(ref))))
}
newton <- function(evaluate, size) {
    b <- numeric(size)
    for (i in 1:20) {
        val <- evaluate(b)
        stopifnot(is.finite(val$loss), identical(val$H, t(val$H)))
        if (max(abs(val$g)) < 1e-9) return(b)
        b <- b - solve(val$H, val$g)
    }
    stop("Newton did not converge")
}
regress <- function(step, X, y, penalty) {
    ## Reuse the same reductions over the entire path. Compare with augmented
    ## QR fits and the diagonal of the corresponding projection restricted to X.
    z <- step()
    for (lam in c(.05, .7, 5)) {
        A <- z$G + lam * crossprod(penalty)
        Q <- qr(rbind(X, sqrt(lam) * penalty))
        check(solve(A, z$r), qr.coef(Q, c(y, numeric(nrow(penalty)))))
        check(sum(diag(solve(A, z$G))), sum(qr.Q(Q)[seq_along(y), ]^2))
    }
    list(V = solve(z$G), b = solve(z$G, z$r))
}

validate <- function(con = NULL) {
    i <- 0:180
    x <- sin(1.71 * i)
    z <- cos(.51 * i)
    f <- letters[1 + i %% 3]
    y <- .4 + .3 * x + .15 * (f == "b") + exp(.2 * z) * sin(i * 7.31) * 1.4
    d <- data.frame(id = i, x, z, f, y, g = (i * 7) %% 13 - 3, binary = as.numeric(y > .3),
                    count = i %% 4, sq = x*x, cube = x^3, k1 = pmax(x+.35, 0)^3, k2 = pmax(x-.25, 0)^3)
    d$period <- i %% 5
    d$pair <- d$g * 5 + d$period
    remote <- !is.null(con)
    if (remote) DBI::dbWriteTable(con, "observations", d)
    design <- function(form) {
        if (remote) design_matrix(form, con, table = "observations") else design_matrix(form, d)
    }
    col <- function(k) if (remote) k else d[[k]]
    D <- design(~ x + f)
    E <- design(~ z)
    X <- model.matrix(~ x + f, d)
    Z <- model.matrix(~ z, d)
    n <- nrow(X)
    p <- ncol(X)
    P <- diag(p)[-1, ]
    bind <- design_compile(moments, fixed = "y", coefficients = NULL)
    fixed <- list(y = col("y"))
    fit <- regress(bind(D, fixed), X, y, P)
    V <- fit$V
    b <- fit$b
    Q <- qr(X)
    ref <- solve(qr.R(Q), t(qr.Q(Q)))
    check(b, drop(ref %*% y))
    e <- y - drop(X %*% (ref %*% y))
    hat <- quadratic_diagonal(D, V)
    if (remote) {
        out <- as.data.frame(hat, keep = "id")
        hat <- out[order(out$id), setdiff(names(out), "id")]
    }
    check(as.vector(hat), rowSums(qr.Q(Q)^2))

    corr <- n / (n - p)
    plan <- design_compile(scores, fixed = "y")
    hc1 <- plan(D, fixed)(b = b, outputs = "meat")$meat
    influences <- t(ref) * e
    check(corr * V %*% hc1 %*% V, corr * crossprod(influences))
    grouped <- plan(D, fixed, by = col("g"))(b = b, outputs = "score")
    check(grouped$keys, sort(unique(d$g)))
    check(grouped$score, rowsum(X * e, d$g))
    clustered <- function(key) {
        cr <- plan(D, fixed, by = col(key), then = meat)(b = b)$V
        V %*% cr %*% V
    }
    one <- clustered("g")
    check(one, crossprod(rowsum(influences, d$g)))
    check(one + clustered("period") - clustered("pair"),
          crossprod(rowsum(influences, d$g)) + crossprod(rowsum(influences, d$period)) -
              crossprod(rowsum(influences, interaction(d$g, d$period))))

    S <- design(~ x + f + sq + cube + k1 + k2)
    M <- model.matrix(~ x + f + sq + cube + k1 + k2, d)
    basis <- diag(ncol(M))[c(2, 5:8), ]
    regress(bind(S, fixed), M, y, diff(basis, differences = 2))

    for (name in c("binary", "count")) {
        binary <- name == "binary"
        fun <- if (binary) logistic else poisson_loss
        step <- design_prepare(fun, D, fixed = list(y = col(name)))
        target <- d[[name]]
        path <- if (binary) c(.05, .7, 5) else 0
        for (lam in path) {
            R <- lam * crossprod(P)
            objective <- function(t) {
                v <- step(b = t)
                list(loss = v$loss + .5 * sum(t * (R %*% t)), g = v$g + drop(R %*% t), H = v$H + R)
            }
            reference <- function(t) {
                eta <- drop(X %*% t)
                ll <- if (binary) dbinom(target, 1, plogis(eta), log = TRUE) else
                    dpois(target, exp(eta), log = TRUE) + lfactorial(target)
                -sum(ll) + .5 * sum(t * (R %*% t))
            }
            gradient <- function(t) {
                eta <- drop(X %*% t)
                mu <- if (binary) plogis(eta) else exp(eta)
                drop(crossprod(X, mu - target) + R %*% t)
            }
            answer <- newton(objective, p)
            opt <- optim(numeric(p), reference, gradient, method = "BFGS", control = list(reltol = 1e-16))
            stopifnot(opt$convergence == 0L)
            check(answer, opt$par, 1e-7)
            check(objective(answer)$loss, opt$value)
            check(gradient(answer), numeric(p))
        }
    }

    pair <- design_prepare(gaussian_loss, list(X = D, Z = E), fixed, coefficients = c("b", "a"))
    joint <- function(t) {
        r <- pair(b = t[seq_len(p)], a = t[-seq_len(p)])
        list(loss = r$loss, g = c(r$g, r$h), H = rbind(cbind(r$A, r$B), cbind(t(r$B), r$C)))
    }
    density <- function(t) {
        -sum(dnorm(y, X %*% t[seq_len(p)], exp(Z %*% t[-seq_len(p)]), log = TRUE))
    }
    origin <- numeric(p + 2)
    stopifnot(min(y) < 0, max(y) > 0)
    val <- joint(origin)
    check(val$loss, density(origin))
    h <- 1e-4
    axes <- asplit(h * diag(length(origin)), 2)
    check(val$g, as.vector(sapply(axes, function(u) (density(u) - density(-u)) / (2*h))), 2e-6)
    check(val$H, sapply(axes, function(u) sapply(axes, function(v) {
        (density(u+v) - density(u-v) - density(-u+v) + density(-u-v)) / (4*h*h)
    })), 1e-5)
    answer <- newton(joint, p + 2)
    opt <- optim(origin, density, method = "BFGS", control = list(reltol = 1e-14, ndeps = rep(1e-5, length(origin))))
    stopifnot(opt$convergence == 0L)
    check(answer, opt$par, 2e-6)
    check(joint(answer)$loss, opt$value)
    message("R passed ", if (remote) "DuckDB" else "memory")
}

validate()
local({
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbExecute(con, "SET threads = 1")
    validate(con)
})
