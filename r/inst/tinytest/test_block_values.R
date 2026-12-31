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

## Operations that were once rewritten implicitly belong in the caller.
## Check refusals separately so an unexpected rejection cannot pass same().
refused <- function(e, env = parent.frame()) {
    block <- if (is.call(e) && identical(e[[1L]], quote(`{`))) e else call("{", e)
    expect_error(eval(call("design_fuse", block), env),
                 "outside design_fuse|simple local assignments|direct function call|Masked function",
                 info = paste(deparse(e), collapse = " "))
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

for (e in alist(
    crossprod(M),
    crossprod(M, y),
    crossprod(M, weights = w),
    crossprod(w * M, y),
    M %*% beta,
    colSums(M),
    colMeans(M),
    tcrossprod(t(M)),
    t(M) %*% y,
    quadratic_diagonal(M, V),
    gram_diagonal(M),
    rowsum(M, d$f),
    design_statistic(M, "mean", by = g),
    design_statistic(g, "counts"),
    g %*% design_statistic(y, "mean", by = g),
    crossprod(g, M),
    M[1:10, ],
    crossprod(M[, 2:3]),
    solve(crossprod(M)),
    chol(crossprod(M)),
    diag(crossprod(M)),
    design_sweep(M, crossprod(M)),
    crossprod(M, by = d$f),
    cbind(M, y),
    dim(M),
    M - M,
    sum(M %*% beta),
    max(M %*% beta),
    round(crossprod(M), 2),
    crossprod(M)[2, 2],
    crossprod(M) %*% beta,
    rownames(crossprod(M)),
    nrow(crossprod(M)),
    length(colSums(M)),
    colSums(M)[["x"]],
    unname(colSums(M)),
    as.numeric(crossprod(M)),
    max(abs(crossprod(M))),
    crossprod(M) == t(crossprod(M)),
    drop(crossprod(M, y)),
    c(a = sum(M %*% beta), b = 1),
    { A <- crossprod(M); A$x },
    { s <- colSums(M); s$x },
    is.matrix(crossprod(M, y)),
    NROW(crossprod(M)),
    NCOL(crossprod(M)),
    length(crossprod(M)),
    cumsum(colSums(M)),
    Recall,
    as.vector(crossprod(M)),
    min(M %*% beta, 1),
    range(M %*% beta),
    prod(colSums(M)),
    sum(y * (M %*% beta)),
    mean((y - M %*% beta)^2),
    max(0, M %*% beta),
    { x <- crossprod(M); x == x },
    tcrossprod(crossprod(M)),
    crossprod(crossprod(M)),
    rowsum(M %*% beta, d$f),
    nrow(M %*% beta),
    mean(M %*% beta)
)) same(e)
for (e in alist(
    rowSums(M),
    rowMeans(M),
    qr(M)$rank,
    qr.coef(qr(M), y),
    qr.fitted(qr(M), y),
    gram_operator(M)$mult(beta),
    design_finite(M),
    design_reduce(M, function(X, y) list(a = crossprod(X), b = crossprod(X, y)), y = y),
    design_reduce(s, function(X) crossprod(X)),
    design_reduce(M, compress = TRUE)$rows,
    as.matrix(M),
    as(M, "CsparseMatrix"),
    as.ts(M),
    with(M, x),
    design_matrices(y ~ x, d)$response,
    outer(colSums(M), colSums(M)),
    sweep(as.matrix(M), 2, colMeans(M)),
    eigen(crossprod(M))$values,
    det(crossprod(M)),
    names(colSums(M)),
    is.numeric(crossprod(M)),
    rev(colSums(M)),
    rbind(colSums(M), colMeans(M)),
    pmax(colSums(M), 0),
    ifelse(colSums(M) > 0, 1, 0),
    apply(crossprod(M), 1, sum),
    var(M %*% beta),
    quantile(M %*% beta),
    all.equal(crossprod(M), crossprod(M)),
    identical(crossprod(M), crossprod(M)),
    isTRUE(sum(M %*% beta) > 0),
    kappa(crossprod(M)),
    sprintf("%f", sum(M %*% beta)),
    paste(sum(M %*% beta)),
    if (sum(M %*% beta) > 0) 1 else 2,
    seq_len(nrow(crossprod(M))),
    unlist(lapply(1:2, function(i) sum(M %*% beta))),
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
    pick(crossprod(M), i, i),
    any(is.na(colMeans(N))),
    anyNA(colMeans(N)),
    is.na(colSums(M)),
    is.finite(sum(M %*% beta)),
    all(is.finite(crossprod(M))),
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
    nchar(paste(sum(M %*% beta))),
    hc(M, y),
    which.max(crossprod(M, y)),
    order(crossprod(M, y)),
    sort(drop(crossprod(M, y))),
    which(colSums(M) > 0),
    rev(colSums(M)),
    head(colSums(M), 2),
    tail(colSums(M), 1),
    seq_along(colSums(M)),
    do.call(cbind, list(a = colSums(M), b = colMeans(M))),
    do.call(sum, list(M %*% beta)),
    Reduce(`+`, list(crossprod(M), crossprod(M))),
    sapply(1:2, function(k) sum(M %*% beta) * k),
    vapply(1:2, function(k) sum(M %*% beta) * k, 0),
    mapply(function(a, b) a + b, sum(M %*% beta), 1),
    Map(function(a) a, list(colSums(M))),
    data.frame(b = drop(crossprod(M, y))),
    data.frame(b = colSums(M)),
    matrix(colSums(M), 1),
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
    pnorm(crossprod(M, y)),
    pt(crossprod(M, y), 10),
    format(sum(M %*% beta)),
    as.character(sum(M %*% beta)),
    as.integer(sum(M %*% beta)),
    is.character(sum(M %*% beta)),
    abs(sum(M %*% beta)) < 1e+09 && TRUE,
    !is.null(crossprod(M)),
    nlevels(crossprod(M)),
    sd(M %*% beta),
    median(M %*% beta),
    stopifnot(is.numeric(crossprod(M))),
    as.data.frame(crossprod(M)),
    split(colSums(M), c(1, 1, 2, 2, 2, 2)),
    tapply(as.vector(M %*% beta), d$f, sum),
    cor(M %*% beta, y),
    replace(colSums(M), 1, 0),
    append(colSums(M), 1),
    setNames(colSums(M), 1:6),
    unlist(list(a = colSums(M))),
    rapply(list(colSums(M)), sum),
    identical(dim(crossprod(M)), c(6L, 6L)),
    all.equal(sum(y), sum(y)),
    isFALSE(sum(M %*% beta) < 0),
    xor(sum(M %*% beta) > 0, TRUE),
    sum(M %*% beta) > 0 || FALSE,
    while (sum(M %*% beta) < 0) 1,
    for (k in crossprod(M, y)) k,
    utils::capture.output(utils::str(crossprod(M))),
    toString(colSums(M)),
    utils::capture.output(dput(sum(M %*% beta)))
)) refused(e)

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
)) refused(e)

## ---------------------------------------------------------------------------
## Control flow, and names that are both a variable and a function
## ---------------------------------------------------------------------------

for (e in alist(
    { t <- colSums(M); t(t) },
    { c <- colSums(M); c(c, 1) },
    { max <- sum(M %*% beta); max(0, max) },
    { diag <- diag(crossprod(M)); diag(diag) },
    { a <- sum(M %*% beta); y[abs(y) < abs(a)] },
    { a <- drop(M %*% beta); y[a > 0] },
    { a <- colSums(M); d[d$x > a[["x"]], c("x", "y")] },
    { a <- crossprod(M); a[a[, 1] > 0, , drop = FALSE] }
)) same(e)
for (e in alist(
    { a <- 0; while (a < sum((M %*% beta)^2)) a <- a + 50; a },
    { a <- 0; repeat { a <- a + abs(sum(M %*% beta)); if (a > 100) break }; a },
    { if (all(eigen(crossprod(M))$values > 0) && ncol(M) > 2) "yes" else "no" },
    { switch(if (sum(M %*% beta) > 0) "a" else "b", a = , c = colSums(M), b = 2) },
    { for (A in list(crossprod(M), colSums(M))) if (is.matrix(A)) next else break; A },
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
    { a <- crossprod(M); k <- 2; a[, seq_len(k)] },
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
)) refused(e)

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
    drop(design_statistic(M, "mean", by = g)[1, ]),
    c(design_statistic(M, "mean", by = g), sum(y)),
    unname(design_statistic(M, "sum", by = g)),
    as.vector(rowsum(M, g)),
    mean(design_statistic(M, "mean", by = g))
)) same(e)
for (e in alist(
    scale_by(colSums(M)),
    scale_by(colSums(M), 2),
    { a <- colSums(M); relabel(a) },
    optional(colSums(M)),
    optional(colSums(M), 2),
    outer_optional(colSums(M)),
    outer_optional(colSums(M), 2),
    solved(crossprod(M)),
    solved(crossprod(M), crossprod(M, y)),
    solved(crossprod(M), crossprod(M, y), 1),
    kept(M),
    kept(M, colMeans(M)),
    { a <- colSums(M); f <- function(v) { nm <- deparse(substitute(v)); paste(nm, is.numeric(a)) }; f(a) },
    { a <- sum(M %*% beta); through(a > 0, "b", length(a)) },
    second(1, colSums(M)),
    second(colSums(M), "a"),
    sizes(crossprod(M), colSums(M), 1),
    pick(crossprod(M), , 2),
    pick(crossprod(M), i, , drop = FALSE),
    pick(crossprod(M), -1, i),
    generic(colSums(M)),
    again(colSums(M), 3),
    recalled(colSums(M), 2),
    even(colSums(M), 4),
    even(colSums(M), 3),
    early(colSums(M)),
    early(-abs(colSums(M))),
    colSums(M) %plus% 1,
    { a <- colSums(M); corner(a) <- 2; a },
    apply_to(is.numeric, colSums(M)),
    apply_to(sum, crossprod(M)),
    apply_to(hc, M),
    apply_to(function(v) class(v), colSums(M)),
    in_list$f(colSums(M)),
    in_list[["f"]](colSums(M)),
    add(colSums(M)),
    adder(3)(colSums(M)),
    cleaned(colSums(M)),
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
    Matrix::crossprod(M, y),
    Matrix::solve(crossprod(M), crossprod(M, y)),
    Matrix::nnzero(crossprod(M)),
    as(crossprod(M), "CsparseMatrix"),
    stats::cov2cor(crossprod(M)),
    utils::head(crossprod(M), 1),
    { a <- crossprod(M); stats::pchisq(drop(crossprod(y)), 2) + a[1, 1] },
    tools::toTitleCase(names(colSums(M)))
)) refused(e)

## Close over returned values in the caller, where other R functions run.
make <- function(D) {
    a <- design_fuse({ colSums(D) })
    function(k) a * k
}
expect_equal(make(M)(2), 2 * colSums(M))
run <- function(M) twice(design_fuse({ colSums(M) }))
twice <- function(v) v * 2
expect_equal(run(M), colSums(M) * 2)
twice <- cumsum
expect_equal(run(M), cumsum(colSums(M)))

## The names of the arguments of the user are not those of our functions
for (e in alist(
    c(f = 1, op = 2),
    { a <- colSums(M); c(f = a[["x"]], op = 2, o = a[["z"]]) },
    c(.x = sum(M %*% beta), .xtx = 1),
    max(f = 1, op = sum(M %*% beta)),
    c(x = sum(y), call = 1, vars = 2, root = 3, target = sum(M %*% beta)),
    diag(x = colSums(M), n = 6),
    round(x = colSums(M), digits = 1),
    drop(x = crossprod(M, y))
)) same(e)
for (e in alist(
    { g <- c; a <- sum(M %*% beta); g(f = a, own = 2, nm = 3) },
    unlist(list(call = sum(M %*% beta), x = 1)),
    sapply(X = list(f = colSums(M), op = 1), FUN = sum)
)) refused(e)

## The complete grammar is checked before forcing inputs, including
## promises and active bindings that mask a supported name.
hit <- 0L
masked <- function(sum) design_fuse({ sum(M %*% beta) })
expect_error(masked({ hit <<- hit + 1L; base::sum }), "Masked function")
active <- new.env()
makeActiveBinding("sum", function() { hit <<- hit + 1L; base::sum }, active)
expect_error(eval(quote(design_fuse({ sum(y) })), active), "Masked function")
late <- function(x) design_fuse({ a <- crossprod(x); if (TRUE) a })
expect_error(late({ hit <<- hit + 1L; M }), "straight-line")
expect_identical(hit, 0L)
expect_null(XtX:::xtx_graph_context$current)
unused <- function(X, arg = stop("unused")) design_fuse({ colSums(X) })
total <- colSums(M)
expect_equal(unused(M), total)
expect_equal(unused(M, stop("unused")), total)
expect_equal(unused(M[, 1:2]), total[1:2])

## Helpers consume the result after the block. Their arguments keep R's
## evaluation rules, and never receive a graph node.
ignore <- function(x, ...) x
expect_equal(ignore(design_fuse({ colSums(M) }), stop("unused")), total)
expect_equal(lapply(design_fuse({ list(colSums(M), colMeans(M)) }), is.numeric), list(TRUE, TRUE))
expect_equal(scale_by(design_fuse({ colSums(M) })), scale_by(total))
expect_equal(solved(design_fuse({ crossprod(M) }), digits = 6), round(solve(crossprod(M)), 6))
expect_equal(hc(M, y), setNames(design_fuse({ drop(solve(crossprod(M), crossprod(M, y))) }), colnames(M)))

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
## On a database: the same values, and one execution per requested reduction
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
x <- with(D, x)
expect_equal(design_fuse({ crossprod(D[x > 0, ]) }), crossprod(D[x > 0, ]))
for (e in alist(
    colSums(D)[["x"]],
    max(0, D %*% beta),
    tcrossprod(crossprod(D)),
    drop(crossprod(D, y)),
    c(crossprod(D, y)),
    nrow(D),
    dim(D),
    length(D %*% beta),
    sum(D %*% beta) / nrow(D),
    { e <- y - D %*% beta; c(rss = sum(e^2), n = nrow(D)) },
    { m <- design_statistic(D, "mean", by = g); m[1, ] },
    { m <- design_statistic(D, "mean", by = g); m[[1]] },
    c(design_statistic(D, "mean", by = g)),
    drop(design_statistic(D, "mean", by = g)),
    unname(design_statistic(D, "mean", by = g)),
    mean(design_statistic(D, "mean", by = g)),
    as.vector(design_statistic(D, "mean", by = g)),
    design_statistic(D, "mean", by = g) %*% beta,
    diag(crossprod(design_statistic(D, "mean", by = g))),
    dim(design_statistic(D, "mean", by = g)),
    t(design_statistic(D, "mean", by = g)),
    round(design_statistic(D, "mean", by = g), 1),
    rownames(design_statistic(D, "mean", by = g)),
    c(g$G, 2L),
    g$G + 1,
    { m <- colMeans(D); crossprod(design_sweep(D, m)) },
    crossprod(D, weights = w),
    colSums(w * D),
    quadratic_diagonal(diag(6), solve(crossprod(D)))
)) same(e)
for (e in alist(
    { s <- colSums(D); s[["x"]] <- 0; s },
    { s <- colSums(D); s["x"] <- 0; s },
    { G <- crossprod(D); G[1, 1] <- 9; G },
    names(colSums(D)),
    isTRUE(sum(D %*% beta) > 0),
    is.numeric(crossprod(D)),
    is.na(colSums(D)),
    hc(D, y),
    seq_len(nrow(D)),
    if (nrow(D) > 5) "many" else "few",
    names(design_statistic(D, "mean", by = g)[1, ]),
    crossprod(D[with(D, x) > 0, ]),
    { q <- qr(D); list(q$rank, qr.coef(q, y)) }
)) refused(e)

log <- new.env()
old <- options(xtx.sql_log = log)
queries <- function(expr) {
    log$sql <- NULL
    force(expr)
    length(log$sql)
}
for (e in alist(
    list(crossprod(D), drop(crossprod(D, y)), c(yy = sum(y^2))),
    drop(solve(crossprod(D), crossprod(D, y))),
    { m <- list(A = crossprod(D), b = crossprod(D, y)); solve(m$A, m$b) },
    { a <- crossprod(D); list(A = a, b = crossprod(D, y)) },
    list(sum(y^1), sum(y^2), sum(y^3)),
    list(sum(y), sum(y^2), colSums(D)),
    { a <- colSums(D); a }
)) {
    direct <- queries(want <- eval(e, new.env(parent = environment())))
    block <- if (identical(e[[1L]], quote(`{`))) e else call("{", e)
    count <- queries(got <- eval(call("design_fuse", block)))
    expect_equal(got, want)
    expect_identical(count, direct)
}
options(old)
DBI::dbDisconnect(con)

# ... and the arguments around the block that it does not use stay lazy
hit <- 0
lazy_around <- function(X, unused = hit <<- hit + 1) { a <- design_fuse({ colSums(X) }); function() a }
expect_equal(lazy_around(design_matrix(~wt, mtcars))(), colSums(design_matrix(~wt, mtcars)))
expect_equal(hit, 0)
