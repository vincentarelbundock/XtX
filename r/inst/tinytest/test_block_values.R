## An expression in a design_fuse() block has the value that it has outside of a block.
if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
attached <- "package:Matrix" %in% search()
suppressMessages(library(Matrix))

set.seed(1)
n <- 200
d <- data.frame(
    id = seq_len(n), y = rnorm(n), x = rnorm(n), z = rnorm(n), f = sample(letters[1:4], n, TRUE), w = runif(n)
)
M <- design_matrix(~ x + z + f, d)
N <- d
N$x[3] <- NA
N <- design_matrix(~ x + z + f, N, na.action = "na.pass")
s <- design_matrix(~x, function(i) d[(40 * i - 39):(40 * i), ], n_chunks = 5, prototype = d)
g <- design_groups(M, d["f"])
w <- d$w
y <- d$y
beta <- rep(0.1, ncol(M))
V <- diag(ncol(M))
i <- 3

ordinary <- function(z) {
    if (inherits(z, c("xtx_matrix", "xtx_sub", "xtx_remote", "xtx_column")) || isS4(z)) as.matrix(z) else z
}
guard <- function(expr) {
    tryCatch(suppressWarnings(suppressMessages(expr)), error = function(e) {
        structure(list(conditionMessage(e)), class = "failed")
    })
}
failed <- function(x) inherits(x, "failed")
## The value outside of a block and in it, with names and attributes, or an error in both
same <- function(e, env = parent.frame(), fuse = design_fuse) {
    want <- guard(ordinary(eval(e, new.env(parent = env))))
    block <- if (is.call(e) && identical(e[[1L]], quote(`{`))) e else call("{", e)
    got <- guard(ordinary(eval(bquote(design_fuse(.(block))), env)))
    problem <- if (failed(want) != failed(got)) {
        paste(c("alone:", "in a block:"), vapply(list(want, got), function(v) if (failed(v)) v[[1L]] else "no error", ""))
    } else if (!failed(want) && !isTRUE(equal <- all.equal(got, want))) {
        equal
    }
    expect_true(is.null(problem), info = paste(c(deparse(e), problem), collapse = "\n"))
}

## An index that comes through `...`, where `i` has another value
pick <- function(m, ...) {
    i <- 1
    m[...]
}
hc <- function(D, y) {
    A <- crossprod(D)
    b <- solve(A, crossprod(D, y))
    if (any(is.na(b))) stop("NA")
    setNames(drop(b), colnames(D))
}

expressions <- alist(
    crossprod(M),
    crossprod(M, y),
    crossprod(M, M * w),
    crossprod(w * M, y),
    M %*% beta,
    colSums(M),
    colMeans(M),
    rowSums(M),
    rowMeans(M),
    tcrossprod(t(M)),
    t(M) %*% y,
    qr(M)$rank,
    qr.coef(qr(M), y),
    qr.fitted(qr(M), y),
    quadratic_diagonal(M, V),
    gram_diagonal(M),
    gram_operator(M)$mult(beta),
    design_finite(M),
    rowsum(M, d$f),
    design_statistic(M, "mean", by = g),
    design_statistic(g, "counts"),
    g %*% design_statistic(y, "mean", by = g),
    crossprod(g, M),
    design_reduce(M, function(X, y) list(a = crossprod(X), b = crossprod(X, y)), y = y),
    design_reduce(s, function(X) crossprod(X)),
    design_reduce(M, compress = TRUE)$rows,
    as.matrix(M),
    M[1:10, ],
    crossprod(M[, 2:3]),
    solve(crossprod(M)),
    chol(crossprod(M)),
    diag(crossprod(M)),
    design_sweep(M, crossprod(M)),
    as(M, "CsparseMatrix"),
    as.ts(M),
    crossprod(M, by = d$f),
    with(M, x),
    cbind(M, y),
    dim(M),
    M - M,
    design_matrices(y ~ x, d)$response,
    sum(M %*% beta),
    max(M %*% beta),
    round(crossprod(M), 2),
    crossprod(M)[2, 2],
    crossprod(M) %*% beta,
    outer(colSums(M), colSums(M)),
    sweep(as.matrix(M), 2, colMeans(M)),
    eigen(crossprod(M))$values,
    det(crossprod(M)),
    names(colSums(M)),
    rownames(crossprod(M)),
    nrow(crossprod(M)),
    length(colSums(M)),
    is.numeric(crossprod(M)),
    rev(colSums(M)),
    colSums(M)[["x"]],
    unname(colSums(M)),
    rbind(colSums(M), colMeans(M)),
    pmax(colSums(M), 0),
    ifelse(colSums(M) > 0, 1, 0),
    apply(crossprod(M), 1, sum),
    var(M %*% beta),
    quantile(M %*% beta),
    all.equal(crossprod(M), crossprod(M)),
    identical(crossprod(M), crossprod(M)),
    isTRUE(sum(M %*% beta) > 0),
    as.numeric(crossprod(M)),
    max(abs(crossprod(M))),
    crossprod(M) == t(crossprod(M)),
    kappa(crossprod(M)),
    drop(crossprod(M, y)),
    sprintf("%f", sum(M %*% beta)),
    paste(sum(M %*% beta)),
    if (sum(M %*% beta) > 0) 1 else 2,
    seq_len(nrow(crossprod(M))),
    unlist(lapply(1:2, function(i) sum(M %*% beta))),
    c(a = sum(M %*% beta), b = 1),
    { s <- colSums(M); s[["x"]] <- 0; list(s) },
    { s <- colSums(M); s["x"] <- 0; list(s) },
    { A <- crossprod(M); A[1, 1] <- 0; list(A) },
    { A <- crossprod(M); diag(A) <- 1; list(A) },
    { A <- crossprod(M); dimnames(A) <- NULL; list(A) },
    { A <- crossprod(M); rownames(A) <- NULL; list(A) },
    { A <- crossprod(M); attr(A, "k") <- 1; list(attributes(A)$k, A) },
    { A <- crossprod(M); storage.mode(A) <- "integer"; list(A) },
    { b <- crossprod(M, y); dim(b) <- NULL; list(b) },
    { b <- colSums(M); class(b) <- "foo"; list(unclass(b)) },
    { A <- crossprod(M); A$x },
    { s <- colSums(M); s$x },
    pick(crossprod(M), i, i),
    any(is.na(colMeans(N))),
    anyNA(colMeans(N)),
    is.na(colSums(M)),
    is.finite(sum(M %*% beta)),
    all(is.finite(crossprod(M))),
    is.matrix(crossprod(M, y)),
    is.vector(colSums(M)),
    is.null(colSums(M)),
    is.function(colSums(M)),
    inherits(crossprod(M), "matrix"),
    typeof(crossprod(M)),
    mode(crossprod(M)),
    class(crossprod(M)),
    is.double(crossprod(M)),
    is.environment(crossprod(M)),
    is.list(crossprod(M)),
    is.atomic(crossprod(M)),
    NROW(crossprod(M)),
    NCOL(crossprod(M)),
    length(crossprod(M)),
    nchar(paste(sum(M %*% beta))),
    hc(M, y),
    which.max(crossprod(M, y)),
    order(crossprod(M, y)),
    sort(drop(crossprod(M, y))),
    which(colSums(M) > 0),
    cumsum(colSums(M)),
    rev(colSums(M)),
    head(colSums(M), 2),
    tail(colSums(M), 1),
    seq_along(colSums(M)),
    do.call(cbind, list(a = colSums(M), b = colMeans(M))),
    do.call(sum, list(M %*% beta)),
    Reduce(`+`, list(crossprod(M), crossprod(M))),
    Recall,
    sapply(1:2, function(k) sum(M %*% beta) * k),
    vapply(1:2, function(k) sum(M %*% beta) * k, 0),
    mapply(function(a, b) a + b, sum(M %*% beta), 1),
    Map(function(a) a, list(colSums(M))),
    data.frame(b = drop(crossprod(M, y))),
    data.frame(b = colSums(M)),
    matrix(colSums(M), 1),
    as.vector(crossprod(M)),
    array(crossprod(M), c(3, 12)),
    lm.fit(as.matrix(M), y)$coefficients,
    svd(crossprod(M))$d,
    qr.solve(crossprod(M), crossprod(M, y)),
    backsolve(chol(crossprod(M)), crossprod(M, y)),
    chol2inv(chol(crossprod(M))),
    kronecker(crossprod(M), diag(2)),
    upper.tri(crossprod(M)),
    scale(crossprod(M)),
    aperm(crossprod(M)),
    norm(crossprod(M)),
    determinant(crossprod(M))$modulus,
    switch(1, crossprod(M)),
    min(M %*% beta, 1),
    range(M %*% beta),
    prod(colSums(M)),
    pnorm(crossprod(M, y)),
    pt(crossprod(M, y), 10),
    format(sum(M %*% beta)),
    as.character(sum(M %*% beta)),
    as.integer(sum(M %*% beta)),
    is.character(sum(M %*% beta)),
    abs(sum(M %*% beta)) < 1e+09 && TRUE,
    !is.null(crossprod(M)),
    nlevels(crossprod(M)),
    sum(y * (M %*% beta)),
    mean((y - M %*% beta)^2),
    sd(M %*% beta),
    median(M %*% beta),
    max(0, M %*% beta),
    stopifnot(is.numeric(crossprod(M))),
    { x <- crossprod(M); x == x },
    tcrossprod(crossprod(M)),
    crossprod(crossprod(M)),
    as.data.frame(crossprod(M)),
    split(colSums(M), c(1, 1, 2, 2, 2, 2)),
    tapply(as.vector(M %*% beta), d$f, sum),
    rowsum(M %*% beta, d$f),
    cor(M %*% beta, y),
    replace(colSums(M), 1, 0),
    append(colSums(M), 1),
    setNames(colSums(M), 1:6),
    unlist(list(a = colSums(M))),
    rapply(list(colSums(M)), sum),
    nrow(M %*% beta),
    identical(dim(crossprod(M)), c(6L, 6L)),
    all.equal(sum(y), sum(y)),
    isFALSE(sum(M %*% beta) < 0),
    mean(M %*% beta),
    xor(sum(M %*% beta) > 0, TRUE),
    sum(M %*% beta) > 0 || FALSE,
    while (sum(M %*% beta) < 0) 1,
    for (k in crossprod(M, y)) k,
    utils::capture.output(utils::str(crossprod(M))),
    toString(colSums(M)),
    utils::capture.output(dput(sum(M %*% beta)))
)
expect_identical(length(expressions), 190L)
for (e in expressions) same(e)

## ---------------------------------------------------------------------------
## Assignments
## ---------------------------------------------------------------------------

for (e in alist(
    { a <- NULL; a$fit <- crossprod(M); a$n <- 3; a },
    { a <- list(); a[["b"]] <- colSums(M); a[["b"]][["x"]] <- 0; a },
    { a <- list(b = colSums(M)); a$b["x"] <- 0; a$c$d <- sum(M %*% beta); a },
    { a <- list(colSums(M), 2); a[2] <- list(colMeans(M)); a },
    { a <- list(colSums(M), 2); a[[1]] <- NULL; a },
    { a <- numeric(3); a[2] <- sum(M %*% beta); a[[3]] <- sum(y); a },
    { a <- numeric(2); a[sum(M %*% beta) < Inf] <- 1; a },
    { a <- colSums(M); a[a > 0] <- 0; a },
    { a <- colSums(M); b <- a; b[1] <- 0; list(a, b) },
    { a <- crossprod(M); a[upper.tri(a)] <- 0; a },
    { a <- crossprod(M); diag(a) <- diag(a) + colSums(M); a },
    { a <- colSums(M); names(a) <- toupper(names(a)); a },
    { a <- colSums(M); names(a)[2] <- "new"; a },
    { a <- crossprod(M); colnames(a) <- NULL; a },
    { a <- crossprod(M); a[] <- 0; a },
    { a <- data.frame(j = seq_len(ncol(M))); a$b <- drop(crossprod(M, y)); a },
    { a <- new.env(); a$b <- colSums(M); mget("b", envir = a) },
    { a <- structure(list(b = colSums(M)), class = "thing"); a$v <- crossprod(M); unclass(a) },
    { a <- list(b = colSums(M)); class(a) <- "thing"; is.numeric(a$b) },
    { a <- 0; for (k in 1:3) a <- a + sum(M %*% (beta * k)); a },
    { a <- NULL; for (k in 1:3) a <- c(a, sum(M %*% (beta * k))); a },
    { a <- list(); for (k in 1:3) a[[k]] <- sum(M %*% (beta * k)); do.call(c, a) },
    { a <- list(); for (k in c("u", "v")) a[[k]] <- crossprod(M, y); vapply(a, sum, 0) },
    { colSums(M) -> a; assign("b", a * 2); get("b") + get("a") },
    { a <- b <- colSums(M); is.numeric(a) && is.numeric(b) },
    { a <- sum(M %*% beta); sapply(1:2, function(k) a <<- a + k); a },
    { a <- list(); invisible(lapply(1:2, function(k) a[[k]] <<- colSums(M) * k)); a }
)) same(e)

## ---------------------------------------------------------------------------
## Control flow, and names that are both a variable and a function
## ---------------------------------------------------------------------------

for (e in alist(
    { a <- 0; while (a < sum((M %*% beta)^2)) a <- a + 50; a },
    { a <- 0; repeat { a <- a + abs(sum(M %*% beta)); if (a > 100) break }; a },
    { if (all(eigen(crossprod(M))$values > 0) && ncol(M) > 2) "yes" else "no" },
    { switch(if (sum(M %*% beta) > 0) "a" else "b", a = , c = colSums(M), b = 2) },
    { for (A in list(crossprod(M), colSums(M))) if (is.matrix(A)) next else break; A },
    { t <- colSums(M); t(t) },
    { c <- colSums(M); c(c, 1) },
    { max <- sum(M %*% beta); max(0, max) },
    { diag <- diag(crossprod(M)); diag(diag) },
    { names <- colSums(M); names(names) },
    { sum <- function(...) "mine"; sum(crossprod(M)) },
    { f <- exp; f(sum(M %*% beta) / 100) },
    { f <- unlist; f(list(sum(M %*% beta), 1)) },
    { f <- if (sum(y) > 0) sum else max; f(0, crossprod(M)) },
    { base::max(0, crossprod(M)) },
    { stats::setNames(colSums(M), letters[1:6]) },
    { (function(v) is.numeric(v))(colSums(M)) },
    { colSums(M) |> is.numeric() },
    tryCatch(solve(crossprod(M) * 0), error = function(e) "singular"),
    { a <- crossprod(M) * 0; tryCatch({ solve(a); "no error" }, error = function(e) "singular") },
    withCallingHandlers(sqrt(colSums(M)), warning = function(w) invokeRestart("muffleWarning")),
    suppressWarnings(is.nan(log(colSums(M)))),
    local({ a <- colSums(M); is.numeric(a) }),
    { a <- colSums(M); local({ a <- a * 2; is.numeric(a) }) },
    { a <- colSums(M); eval(quote(is.numeric(a))) },
    { a <- colSums(M); is.numeric(get("a")) },
    { a <- colSums(M); is.numeric(environment()$a) },
    { a <- colSums(M); with(list(b = 2), is.numeric(a * b)) },
    { a <- colSums(M); bquote(.(a) + 1) },
    { a <- colSums(M); substitute(b + 1, list(b = a)) },
    { a <- sum(M %*% beta); glue <- sprintf("%.3f and %.3f", a, sum(y)); nchar(glue) },
    { a <- sum(M %*% beta); y[abs(y) < abs(a)] },
    { a <- drop(M %*% beta); y[a > 0] },
    { a <- crossprod(M); k <- 2; a[, seq_len(k)] },
    { a <- colSums(M); d[d$x > a[["x"]], c("x", "y")] },
    { a <- crossprod(M); a[a[, 1] > 0, , drop = FALSE] },
    { a <- list(colSums(M), b = list(crossprod(M))); is.numeric(a$b[[1]]) && is.numeric(unlist(a)) },
    { a <- M %*% beta; coef(lm(y ~ a)) },
    { a <- drop(M %*% beta); coef(glm(d$y > 0 ~ 1, family = binomial, offset = a)) },
    { a <- drop(M %*% beta); model.matrix(~ a)[1:3, ] },
    { a <- colSums(M); optimize(function(b) sum((a - b)^2), c(-100, 1000))$minimum },
    { a <- drop(M %*% beta); integrate(function(v) v * mean(a), 0, 1)$value },
    { a <- colSums(M); Reduce(function(u, v) u + sum(a) * v, 1:3, accumulate = TRUE) },
    lapply(list(crossprod(M), colSums(M)), dim),
    lapply(list(crossprod(M), colSums(M)), class),
    lapply(crossprod(M, y), identity),
    lapply(1:3, function(k) crossprod(M, y^k)),
    Map(function(k, b) crossprod(M, y * k) * b, 1:2, 3:4),
    qr.coef(qr(M), y) + colMeans(M),
    { q <- qr(M); list(qr.fitted(q, y), q$rank, crossprod(M)) },
    anova(lm(y ~ x, d))$Df
)) same(e)

## ---------------------------------------------------------------------------
## Functions: of the user, of a block, of other packages
## ---------------------------------------------------------------------------

scale_by <- function(v, by = max(abs(v))) v / by
relabel <- function(v) {
    nm <- deparse(substitute(v))
    names(v)[1] <- nm
    v
}
optional <- function(v, k) if (missing(k)) is.numeric(v) else v[k]
outer_optional <- function(v, k) list(optional(v, k), is.numeric(v))
solved <- function(a, b, digits) round(base::solve(a, b), digits)
kept <- function(D, b = colSums(D)) list(is.numeric(b), missing(b))
through <- function(...) paste(..., sep = "-")
second <- function(...) is.numeric(..2)
sizes <- function(...) vapply(list(...), length, 0L)
generic <- function(v) UseMethod("generic")
generic.default <- function(v) is.numeric(v)
again <- function(v, k) if (k == 0) is.numeric(v) else again(v * 2, k - 1)
recalled <- function(v, k) if (k == 0) sum(v) else Recall(v * 2, k - 1)
even <- function(v, k) if (k == 0) is.numeric(v) else odd(v, k - 1)
odd <- function(v, k) if (k == 0) "odd" else even(v, k - 1)
early <- function(v) {
    if (any(v > 0)) return(list(is.numeric(v), v))
    stop("negative")
}
`%plus%` <- function(a, b) if (is.numeric(a)) a + b else "wrong"
`corner<-` <- function(x, value) {
    x[1] <- value * is.numeric(x)
    x
}
apply_to <- function(f, v) f(v)
in_list <- list(f = function(v) is.numeric(v))
adder <- function(k) function(v) if (is.numeric(v)) v + k else "wrong"
add <- adder(2)
cleaned <- function(v) {
    on.exit(NULL)
    if (is.numeric(v)) v else "wrong"
}
nested <- function(D) design_fuse({
    a <- colSums(D)
    list(is.numeric(a), a)
})
for (e in alist(
    scale_by(colSums(M)), scale_by(colSums(M), 2),
    { a <- colSums(M); relabel(a) },
    optional(colSums(M)), optional(colSums(M), 2), outer_optional(colSums(M)), outer_optional(colSums(M), 2),
    solved(crossprod(M)), solved(crossprod(M), crossprod(M, y)), solved(crossprod(M), crossprod(M, y), 1),
    kept(M), kept(M, colMeans(M)),
    { a <- colSums(M); f <- function(v) { nm <- deparse(substitute(v)); paste(nm, is.numeric(a)) }; f(a) },
    { a <- sum(M %*% beta); through(a > 0, "b", length(a)) },
    second(1, colSums(M)), second(colSums(M), "a"), sizes(crossprod(M), colSums(M), 1),
    pick(crossprod(M), , 2), pick(crossprod(M), i, , drop = FALSE), pick(crossprod(M), -1, i),
    generic(colSums(M)), again(colSums(M), 3), recalled(colSums(M), 2), even(colSums(M), 4), even(colSums(M), 3),
    early(colSums(M)), early(-abs(colSums(M))),
    colSums(M) %plus% 1,
    { a <- colSums(M); corner(a) <- 2; a },
    apply_to(is.numeric, colSums(M)), apply_to(sum, crossprod(M)), apply_to(hc, M), apply_to(function(v) class(v), colSums(M)),
    in_list$f(colSums(M)), in_list[["f"]](colSums(M)), add(colSums(M)), adder(3)(colSums(M)), cleaned(colSums(M)),
    { f <- function(v, k = is.numeric(v)) list(k, v * 2); f(colSums(M)) },
    { f <- function(v) { nm <- deparse(substitute(v)); nm }; a <- colSums(M); f(a) },
    { a <- colSums(M); f <- function(k) if (is.numeric(a)) a[[k]] else "wrong"; c(f(1), sapply(1:3, f)) },
    { a <- colSums(M); f <- function(k) a * k; lapply(1:2, f) },
    { a <- colSums(M); f <- function(k) a * k; Map(f, 1:2) },
    { f <- function(n) if (n <= 1) sum(y) else n + f(n - 1); f(4) + sum(crossprod(M)) },
    { f <- function(k) k; f <- function(v) is.numeric(v); f(colSums(M)) },
    { a <- colSums(M); list(nested(M), a) },
    { a <- colSums(M); design_fuse({ list(is.numeric(a), a, crossprod(M)) }) },
    { a <- colSums(M); design_fuse(b = is.numeric(a), v = a) },
    Matrix::crossprod(M, y), Matrix::solve(crossprod(M), crossprod(M, y)), Matrix::nnzero(crossprod(M)),
    as(crossprod(M), "CsparseMatrix"), stats::cov2cor(crossprod(M)), utils::head(crossprod(M), 1),
    { a <- crossprod(M); stats::pchisq(drop(crossprod(y)), 2) + a[1, 1] },
    tools::toTitleCase(names(colSums(M))),
    drop(design_statistic(M, "mean", by = g)[1, ]), c(design_statistic(M, "mean", by = g), sum(y)),
    unname(design_statistic(M, "sum", by = g)), as.vector(rowsum(M, g)), mean(design_statistic(M, "mean", by = g))
)) same(e)

## A function that the block returns keeps the values
f <- design_fuse({
    a <- colSums(M)
    function(k) if (is.numeric(a)) a * k else "wrong"
})
expect_equal(f(2), colSums(M) * 2)

## The code of a helper is found again when it changes, and with other data
twice <- function(v) if (is.numeric(v)) v * 2 else "wrong"
run <- function(M) design_fuse({ twice(colSums(M)) })
expect_equal(run(M), colSums(M) * 2)
twice <- function(v) if (is.numeric(v)) v * 3 else "wrong"
expect_equal(run(M), colSums(M) * 3)
twice <- cumsum
expect_equal(run(M), cumsum(colSums(M)))
sum_of <- function(M, k) {
    h <- function(v) if (is.numeric(v)) sum(v) * k else "wrong"
    design_fuse({ h(colSums(M)) })
}
expect_equal(c(sum_of(M, 1), sum_of(M, 2), sum_of(M[, 1:2], 3)), sum(colSums(M)) * c(1, 2, 0) + c(0, 0, 3 * sum(colSums(M)[1:2])))

## The names of the arguments of the user are not those of our functions
for (e in alist(
    c(f = 1, op = 2), { a <- colSums(M); c(f = a[["x"]], op = 2, o = a[["z"]]) }, c(.x = sum(M %*% beta), .xtx = 1),
    { g <- c; a <- sum(M %*% beta); g(f = a, own = 2, nm = 3) }, max(f = 1, op = sum(M %*% beta)),
    c(x = sum(y), call = 1, vars = 2, root = 3, target = sum(M %*% beta)), diag(x = colSums(M), n = 6),
    unlist(list(call = sum(M %*% beta), x = 1)), sapply(X = list(f = colSums(M), op = 1), FUN = sum),
    round(x = colSums(M), digits = 1), drop(x = crossprod(M, y))
)) same(e)

## A function given as an argument is not looked at before the block calls it
unused <- function(fn = stop("unused"), go = FALSE) design_fuse({ if (go) fn(colSums(M)) else 1 })
expect_equal(list(unused(), unused(), unused(is.numeric, TRUE), unused(sum, TRUE)), list(1, 1, TRUE, sum(colSums(M))))
expect_error(unused(go = TRUE), "unused")
unused_in <- function(fn = stop("unused")) {
    h <- function(v, go) if (go) fn(v) else is.numeric(v)
    design_fuse({ list(h(colSums(M), FALSE), if (FALSE) fn(1)) })
}
expect_equal(list(unused_in(), unused_in()), list(list(TRUE, NULL), list(TRUE, NULL)))
linked <- function(link) design_fuse({ link(M %*% beta) })
expect_equal(linked(plogis), plogis(M %*% beta))
expect_equal(linked(exp), exp(M %*% beta))
expect_equal(linked(function(v) if (is.numeric(v)) v * 2 else "wrong"), 2 * (M %*% beta))
named <- function(sum) design_fuse({ sum(M %*% beta) })
expect_equal(named(3), sum(M %*% beta))

## Also in a list, an object, an attribute, a formula, an environment, or made by a helper
maker <- function(D, never = stop("not used")) {
    a <- colSums(D)
    function() a
}
passed <- function(a) function() a
r <- design_fuse({
    a <- colSums(M)
    e <- new.env()
    e$f <- function() a
    list(
        inner = list(fun = function() a), object = structure(list(fun = function() a), class = "thing"),
        attribute = structure(1, fun = function() a), formula = y ~ a, frame = environment(), env = e,
        made = list(maker(M)), passed = passed(colSums(M)), a = a
    )
})
want <- colSums(M)
expect_equal(r$inner$fun(), want)
expect_equal(r$object$fun(), want)
expect_equal(attr(r$attribute, "fun")(), want)
expect_equal(get("a", environment(r$formula)), want)
expect_equal(r$frame$a, want)
expect_equal(r$env$f(), want)
expect_equal(r$made[[1]](), want)
expect_equal(r$passed(), want)
expect_equal(r$a, want)
f <- design_fuse({ a <- colSums(M); y ~ a })
expect_equal(get("a", environment(f)), want)

## A loop rewrites its block once. Code with data in it is not kept
cache <- XtX:::xtx_block_cache
kept <- function(expr) {
    cache$entries <- list()
    force(expr)
    length(cache$entries)
}
expect_identical(kept(for (k in 1:3) design_fuse({ list(k, sum(M %*% beta)) })), 1L)
expect_identical(kept(eval(bquote(design_fuse({ sum(.(numeric(2e5)) * 2) })))), 0L)

## An argument that nothing has used yet is evaluated as outside of the block, and stays an ordinary value
late <- function(q, A, never = stop("not used")) {
    r <- design_fuse({ list(q$rank, solve(A), if (FALSE) never) })
    list(r, is.numeric(A), A)
}
expect_equal(late(qr(M), crossprod(M)), list(list(6L, solve(crossprod(M)), NULL), TRUE, crossprod(M)))
shadow <- function(D) {
    inner <- function(D) design_fuse({ colSums(D) })
    inner(D)
}
expect_equal(shadow(M[, 1:2]), colSums(M)[1:2])

## An error leaves nothing behind
expect_error(design_fuse({ a <- colSums(M); stop("problem ", is.numeric(a)) }), "problem TRUE")
expect_error(design_fuse({ a <- colSums(M); is.numeric(a); early(-abs(a)) }), "negative")
expect_error(design_fuse({ a <- colSums(M); sapply(1, function(k) stop("inside")) }), "inside")
expect_null(XtX:::xtx_graph_context$current)
expect_null(XtX:::xtx_graph_context$paused)

## An argument or a default that nothing has used is not evaluated, neither by a plain call of the
## block nor when a function outlives the block, which then finds the values of the block
hit <- 0
once <- function(call, count = 1) {
    hit <<- 0
    f <- call
    expect_equal(hit, 0)
    out <- f()
    expect_equal(hit, count)
    out
}
total <- colSums(M)
unused_around <- function(X, unused = {hit <<- hit + 1; 5}) design_fuse({ function() unused })
expect_equal(once(unused_around(M)), 5)
unused_around <- function(X, unused = {hit <<- hit + 1; 5}) design_fuse({ a <- colSums(X); function() a + unused })
expect_equal(once(unused_around(M)), total + 5)
unused_helper <- function(X, unused = {hit <<- hit + 1; 5}) { a <- colSums(X); function() a + unused }
expect_equal(once(design_fuse({ unused_helper(M) })), total + 5)
expect_equal(once(design_fuse({ s <- colSums(M); unused_helper(M, {hit <<- hit + 1; s}) })), 2 * total)
unused_maker <- function(unused = hit <<- hit + 1) function(X) { a <- colSums(X); function() a }
made <- unused_maker()
expect_equal(once(design_fuse({ made(M) }), 0), total)
unused_dots <- function(...) function() sum(...)
expect_equal(once(design_fuse({ s <- colSums(M); unused_dots(s, {hit <<- hit + 1; 0}) })), sum(total))
ignores <- function(a, b) UseMethod("ignores")
ignores.default <- function(a, b) "ignored"
plain_call <- function(X, unused) { a <- colSums(X); ignores(1, unused) }
plain_dots <- function(X, ...) { a <- colSums(X); ignores(1, ...) }
plain_local <- function(X, unused) design_fuse({ a <- colSums(X); unused <- 1; ignores(1, unused) })
hit <- 0
expect_equal(design_fuse({ plain_call(M, hit <<- hit + 1) }), "ignored")
expect_equal(design_fuse({ plain_dots(M, hit <<- hit + 1) }), "ignored")
expect_equal(plain_dots(M, hit <<- hit + 1), "ignored")
expect_equal(plain_local(M, hit <<- hit + 1), "ignored")
expect_equal(design_fuse({ plain_call(M, stop("never")) }), "ignored")
expect_equal(hit, 0)
## ... and a plain call that does use it sees a value
uses <- function(a) UseMethod("uses")
uses.default <- function(a) paste(is.environment(a), sum(a))
plain_used <- function(X, given) { a <- colSums(X); uses(given) }
expect_equal(design_fuse({ s <- colSums(M); plain_used(M, s) }), paste(FALSE, sum(total)))
expect_equal(design_fuse({ s <- colSums(M); plain_used(M, {hit <<- hit + 1; s}) }), paste(FALSE, sum(total)))
expect_equal(design_fuse({ s <- colSums(M); g <- function() s; plain_used(M, {hit <<- hit + 1; g()}) }), paste(FALSE, sum(total)))
expect_equal(hit, 2)
## a function that another function or an environment keeps
keeps <- function(a) { force(a); function() a }
expect_equal(design_fuse({ s <- colSums(M); g <- keeps(s); function() g() })(), total)
expect_equal(design_fuse({ s <- colSums(M); e <- new.env(); e$g <- keeps(s); function() e$g() })(), total)
## `...`: a plain call reads one element, and the values of the others stay unused
second <- function(...) is.numeric(..2)
expect_true(design_fuse({ s <- colSums(M); second(stop("never"), s) }))
ignores_rest <- function(a, ...) UseMethod("ignores_rest")
ignores_rest.default <- function(a, ...) "ignored"
rest <- function(...) ignores_rest(1, ...)
expect_equal(design_fuse({ s <- colSums(M); rest(s, stop("never")) }), "ignored")
kept_dots <- function(...) { force(..1); function() ..1 }
expect_equal(design_fuse({ s <- colSums(M); kept_dots(s, stop("never")) })(), total)
kept_dots <- function(...) { force(..1); list(last = function() ..3, all = function() list(...), names = function() ...names()) }
hit <- 0
out <- design_fuse({ s <- colSums(M); kept_dots(s, b = {hit <<- hit + 1; s * 2}, list(s, 1)) })
expect_equal(hit, 0)
expect_equal(out$last(), list(total, 1))
expect_equal(out$all(), list(total, b = 2 * total, list(total, 1)))
expect_equal(out$names(), c("", "b", ""))
expect_equal(hit, 1)
## Nothing is evaluated early because it looks harmless: a warning, an active binding, a method
active <- new.env()
makeActiveBinding("field", function() hit <<- hit + 1, active)
"+.counted" <- function(e1, e2) hit <<- hit + 1
counted <- structure(1, class = "counted")
hit <- 0
expect_silent(design_fuse({ plain_call(M, sqrt(-1)) }))
expect_silent(design_fuse({ plain_dots(M, sqrt(-1)) }))
expect_equal(design_fuse({ plain_call(M, active$field) }), "ignored")
expect_equal(design_fuse({ plain_dots(M, active$field) }), "ignored")
expect_equal(design_fuse({ plain_call(M, counted + 1) }), "ignored")
expect_equal(hit, 0)
## Arguments and environments that refer to each other in a circle
circle <- function(X, x = x + 1) { a <- colSums(X); ignores(a, x) }
expect_equal(design_fuse({ circle(M) }), "ignored")
circle <- function(X, x = c(y, 1), y = list(x)) { a <- colSums(X); ignores(a, x) }
expect_equal(design_fuse({ circle(M) }), "ignored")
circle <- function(X, x = x + 1) { a <- colSums(X); e <- new.env(); e$self <- e; e$f <- function() a; function() e$self$f() }
expect_equal(design_fuse({ circle(M) })(), total)
## Arguments can have any name
expect_equal(design_fuse({ c(.xtx_f = 1, .xtx_op = 2) }), c(.xtx_f = 1, .xtx_op = 2))
taken <- unique(unlist(lapply(ls(asNamespace("XtX"), all.names = TRUE, pattern = "^[.]?xtx_(block|graph|defer|fuse)"), function(n) {
    f <- get(n, envir = asNamespace("XtX"))
    if (is.function(f)) names(formals(f))
})))
for (n in setdiff(c(taken, "f", "op", ".xtx_f", ".xtx_op"), "...")) {
    code <- as.call(list(quote(c), quote(s), 2))
    names(code)[3L] <- n
    s <- total
    expect_equal(eval(bquote(design_fuse({ s <- colSums(M); .(code) }))), eval(code), info = n)
}

## ---------------------------------------------------------------------------
## On a database: the same values, and the operations of the block still share queries
## ---------------------------------------------------------------------------

if (!attached) detach("package:Matrix")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "d", d)
D <- design_matrix(~ x + z + f, con, table = "d")
y <- with(D, y)
w <- with(D, w)
g <- design_groups(D, "f")
A <- crossprod(D)
for (e in alist(
    { s <- colSums(D); s[["x"]] <- 0; s }, { s <- colSums(D); s["x"] <- 0; s }, { G <- crossprod(D); G[1, 1] <- 9; G },
    names(colSums(D)), colSums(D)[["x"]], isTRUE(sum(D %*% beta) > 0), is.numeric(crossprod(D)), is.na(colSums(D)),
    hc(D, y), max(0, D %*% beta), tcrossprod(crossprod(D)), drop(crossprod(D, y)), c(crossprod(D, y)), nrow(D), dim(D),
    seq_len(nrow(D)), if (nrow(D) > 5) "many" else "few", length(D %*% beta), sum(D %*% beta) / nrow(D),
    { e <- y - D %*% beta; c(rss = sum(e^2), n = nrow(D)) },
    { m <- design_statistic(D, "mean", by = g); m[1, ] }, { m <- design_statistic(D, "mean", by = g); m[[1]] },
    c(design_statistic(D, "mean", by = g)), drop(design_statistic(D, "mean", by = g)),
    unname(design_statistic(D, "mean", by = g)), mean(design_statistic(D, "mean", by = g)),
    as.vector(design_statistic(D, "mean", by = g)), design_statistic(D, "mean", by = g) %*% beta,
    diag(crossprod(design_statistic(D, "mean", by = g))), names(design_statistic(D, "mean", by = g)[1, ]),
    dim(design_statistic(D, "mean", by = g)), t(design_statistic(D, "mean", by = g)),
    round(design_statistic(D, "mean", by = g), 1), rownames(design_statistic(D, "mean", by = g)), c(g$G, 2L), g$G + 1,
    { m <- colMeans(D); crossprod(design_sweep(D, m)) }, crossprod(D[with(D, x) > 0, ]), crossprod(D, D * w),
    { q <- qr(D); list(q$rank, qr.coef(q, y)) }, colSums(w * D), quadratic_diagonal(diag(6), solve(crossprod(D)))
)) same(e)

log <- new.env()
old <- options(xtx.sql_log = log)
queries <- function(expr) {
    log$sql <- NULL
    force(expr)
    length(log$sql)
}
## Scalar sums need their own statement. Regrouping by the design's
## factors before adding would change the summation order.
wls <- function(D, y) list(A = crossprod(D), b = crossprod(D, y))
expect_identical(queries(design_fuse({ list(crossprod(D), drop(crossprod(D, y)), c(yy = sum(y^2))) })), 2L)
expect_identical(queries(design_fuse({ drop(solve(crossprod(D), crossprod(D, y))) })), 1L)
expect_identical(queries(design_fuse({ m <- wls(D, y); solve(m$A, m$b) })), 1L)
expect_identical(queries(design_fuse({ out <- list(A = crossprod(D)); out$b <- crossprod(D, y); out })), 1L)
expect_identical(queries(design_fuse({ lapply(1:3, function(k) sum(y^k)) })), 1L)
expect_identical(queries(design_fuse({ f <- function(k) sum(y^k); list(f(1), f(2), colSums(D)) })), 2L)
expect_identical(queries(design_fuse({ a <- colSums(D); is.numeric(a); is.na(a); a })), 1L)
options(old)
DBI::dbDisconnect(con)

# ... and the arguments around the block that it does not use stay lazy
hit <- 0
lazy_around <- function(X, unused = hit <<- hit + 1) design_fuse({ a <- colSums(X); function() a })
expect_equal(lazy_around(design_matrix(~wt, mtcars))(), colSums(design_matrix(~wt, mtcars)))
expect_equal(hit, 0)
