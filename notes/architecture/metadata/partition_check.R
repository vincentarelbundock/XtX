## Metadata acceptance 7. Run with an installed XtX and R memory profiling.
## ulimit -c 0; Rscript --vanilla notes/architecture/metadata/partition_check.R
threads <- as.integer(Sys.getenv("XTX_THREADS", "1"))
stopifnot(threads %in% c(1L, 4L))
Sys.setenv(OPENBLAS_NUM_THREADS = threads, OMP_NUM_THREADS = threads, MKL_NUM_THREADS = threads)
options(xtx.threads = threads, contrasts = c("contr.treatment", "contr.poly"))
suppressPackageStartupMessages(library(XtX))
if (!capabilities("profmem")) stop("This audit needs R configured with memory profiling.")

## The two local group kernels allocate scratch through R_alloc in
## r/src/host.c. Count all recorded vector bytes, including native scratch,
## even if an operation releases it before returning. Each complete int32
## list of row positions would itself require at least 4*n bytes.
allocated <- function(fn) {
    path <- tempfile("partition-")
    on.exit(unlink(path))
    utils::Rprofmem(path)
    result <- tryCatch(fn(), finally = utils::Rprofmem(NULL))
    records <- grep("^[0-9]+", readLines(path), value = TRUE)
    list(value = result, bytes = sum(as.numeric(sub(" .*", "", records))))
}

same <- function(x, y) stopifnot(identical(dim(x), dim(y)), length(x) == length(y), all(x == y))
reject <- function(call) {
    err <- tryCatch({ force(call); NULL }, error = identity)
    stopifnot(inherits(err, "error"), grepl("row selections", conditionMessage(err)))
}

scores <- function(X, Z, M, u) list(sx = crossprod(X, u), sz = crossprod(Z, u), sm = crossprod(M, u))
bind <- design_compile(scores, designs = c("X", "Z", "M"), coefficients = NULL, rows = "u")

fixture <- function(n) {
    i <- seq_len(n)
    d <- data.frame(x = as.double(i %% 11L - 5L), f = factor(LETTERS[1L + i %% 3L]))
    ## A genuine selection with a nontrivial order and an omitted row.
    take <- rev(i[-1L])
    X <- design_matrix(~ x * f, d)[take, ]
    Z <- design_matrix(~ 0 + f, d)[take, ]
    x <- d$x[take]
    B <- diag(3)[as.integer(d$f[take]), ]
    A <- cbind(1, x, B[, 2:3], x * B[, 2:3])
    M <- cbind(x, -x)
    key <- c(9L, 2L, 7L)[1L + (take %/% 3L) %% 3L]
    keys <- c(unique(key), 11L)
    g <- design_groups(X, data.frame(key), levels = data.frame(key = keys))
    G <- outer(key, keys, "==") * 1
    list(inputs = list(X = X, Z = Z, M = M), expected = list(X = A, Z = B, M = M),
         g = g, G = G, keys = keys, u = rep(1, length(take)))
}

## Inspect the arguments sent to the alignment check. They must contain
## scalar source/view tokens only. R row names on plain matrices are
## positional labels and are not proof of shared selection.
.xtx_audit <- new.env(parent = emptyenv())
.xtx_audit$checks <- 0L
audit <- function(f) {
    ns <- asNamespace("XtX")
    trace("xtx_row_views", where = ns, print = FALSE, tracer = quote({
        tally <- get(".xtx_audit", envir = .GlobalEnv)
        for (a in alignments) if (!is.null(a)) {
            stopifnot(is.character(a$source), is.character(a$view),
                      length(a$source) == 1L, length(a$view) == 1L)
        }
        tally$checks <- tally$checks + 1L
    }))
    on.exit(untrace("xtx_row_views", where = ns), add = TRUE)
    trace("xtx_key_groups", where = ns, print = FALSE, tracer = quote(stop("Recoded a known grouping")))
    on.exit(untrace("xtx_key_groups", where = ns), add = TRUE)

    g <- f$g
    n <- nrow(f$G)
    limit <- 4 * n
    stopifnot(allocated(function() integer(n))$bytes >= limit)
    ## The small fixture warms the instrumented functions, never the
    ## membership or the inputs used for the allocation check.
    for (D in warm$inputs) invisible(design_statistic(D, "sum", by = warm$g))
    invisible(bind(design_own(warm$inputs), by = warm$g))

    for (k in names(f$inputs)) {
        D <- f$inputs[[k]]
        ref <- crossprod(f$G, f$expected[[k]])
        call <- function() design_statistic(D, "sum", by = g)
        read <- allocated(call)
        cat(k, "first sum allocated", read$bytes, "bytes. One row list requires", limit, "\n")
        stopifnot(read$bytes < limit, identical(rownames(read$value), as.character(f$keys)))
        same(read$value, ref)
        same(g %*% read$value, f$G %*% ref)
    }
    same(design_statistic(g, "counts"), colSums(f$G))
    owned <- design_own(f$inputs)
    first <- bind(owned, by = g)
    before <- .xtx_audit$checks
    again <- allocated(function() bind(owned, by = g))
    cat("Rebinding allocated", again$bytes, "bytes\n")
    stopifnot(again$bytes < limit, .xtx_audit$checks > before)
    owner <- .subset2(g, "codes")
    stopifnot(typeof(owner) == "externalptr")
    for (step in list(first, again$value)) {
        ## An unchanged private handle avoids copying or comparing codes.
        stopifnot(identical(environment(step)$data$by$codes, owner, extptr.as.ref = TRUE))
        got <- step(u = f$u)
        same(got$keys, f$keys)
        for (j in seq_along(f$expected)) same(got[[j + 1L]], crossprod(f$G, f$expected[[j]]))
    }
    bad <- f$inputs
    bad$X <- bad$X[n:1L, ]
    reject(design_statistic(bad$X, "sum", by = g))
    reject(bind(design_own(bad), by = g))
    cat("PASS. Checked grouping order, empty groups, broadcasts, selection and binding.\n")
}

## The same factor in two terms has a declared order different from
## first occurrence. Inspect storage independently of numerical equality.
named_keys <- function() {
    domain <- c("c", "a", "b")
    f <- c("b", "c", "a", "b", "a", "c")
    x <- c(3, -1, 4, 0, 7, 2)
    d <- data.frame(x, f = factor(f, levels = domain))
    X <- design_matrix(~ x * f, d)
    A <- cbind(1, x, f == "a", f == "b", x * (f == "a"), x * (f == "b"))
    score <- design_compile(function(X, u) list(s = crossprod(X, u)), coefficients = NULL, rows = "u")
    g0 <- design_groups(X, "f")
    selections <- list(original = 1:6, reordered = c(3L, 1L, 2L, 6L, 4L, 5L), absent = c(4L, 6L, 1L, 2L))
    for (case in names(selections)) {
        take <- selections[[case]]
        D <- if (case == "original") X else X[take, ]
        if (case == "reordered") reject(score(D, by = g0))
        ids <- f[take]
        native <- XtX:::xtx_vars(D)$f
        same(as.integer(native), match(ids, domain))
        same(as.matrix(D), A[take, ])
        for (order in c("named", "first")) {
            keys <- if (order == "named") domain[domain %in% ids] else c(unique(ids), "empty")
            g <- if (order == "named") design_groups(D, "f") else design_groups(D, "f", levels = data.frame(f = keys))
            shared <- .Call(XtX:::C_xtx_same_storage, list(native), list(XtX:::xtx_membership(g, native = TRUE)))
            cat("R formula", case, order, "shares membership", shared, "\n")
            stopifnot(shared == (order == "named" && length(keys) == length(domain)))
            G <- outer(ids, keys, "==") * 1
            same(g$levels$f, keys)
            same(g$codes, match(ids, keys))
            same(design_statistic(g, "counts"), colSums(G))
            same(crossprod(g, D), crossprod(G, A[take, ]))
            step <- score(D, by = g)
            got <- step(u = x[take])
            same(got$keys, keys)
            same(got$s, crossprod(G, A[take, ] * x[take]))
            same(g %*% got$s, G %*% got$s)
        }
    }
}

named_keys()
warm <- fixture(31L)
inputs <- fixture(2^18L + 1L)
audit(inputs)
