## R worker for products.py. Use the same small integer streams in both hosts.
suppressPackageStartupMessages(library(XtX))
threads <- as.integer(Sys.getenv("XTX_THREADS"))
reps <- as.integer(commandArgs(TRUE)[1L])
options(xtx.threads = threads, contrasts = c("contr.treatment", "contr.poly"))
stopifnot(threads %in% c(1L, 4L), reps > 0L, XtX:::design_threads() == threads,
          startsWith(find.package("XtX"), paste0(Sys.getenv("XTX_EXPECT"), "/")))
now <- microbenchmark::get_nanotime
gram <- function(X, w) list(value = crossprod(X, X * w))
score <- function(X, u) list(value = crossprod(X, u))

n <- 100000L
i <- as.double(seq_len(n))
column <- function(j) {
    z <- (7919 * i + 1237 * j) %% 1000003
    (((z * z) %% 1000003) %% 255 - 127) / 128
}
u <- column(40)
w <- column(41)
neg <- -((i %% 4 + 1) / 4)^2
y <- as.integer(u * 128)
data <- data.frame(x = column(0), f = factor(((i * 37) %% 100003) %% 16, levels = 0:15))

bench <- function(layout) {
    if (layout == "dense") {
        M <- vapply(1:32, column, numeric(n))
        X <- design_matrix(M)
    } else {
        formula <- if (layout == "mixed") ~ x + f else ~ x * f
        X <- design_matrix(formula, data)
        M <- model.matrix(formula, data)
    }
    stopifnot(identical(dim(X), dim(M)), identical(as.double(as.matrix(X)), as.double(M)))
    p <- ncol(M)
    B <- matrix((((seq_len(p * 8) - 1) * 13) %% 31 - 15) / 16, p, 8L)
    b <- B[, 1L]
    j <- c(p, 2L, 3L)
    S <- X[, j]
    A <- M[, j]
    compiled <- "design_compile" %in% getNamespaceExports("XtX")
    if (compiled) {
        owner <- design_own(X)
        prepared <- design_prepare(gram, owner, coefficients = NULL, rows = "w")
        bind <- design_compile(score, coefficients = NULL, fixed = "u")
    }

    measure <- function(op, fn, ref, rows = NULL) {
        ## Products and all partial sums on these dyadic values fit in a double.
        ref <- as.double(ref)
        actual <- as.double(fn())
        if (!is.null(rows)) {
            stopifnot(length(actual) == n)
            actual <- actual[rows]
        }
        if (!identical(actual, ref)) stop("Incorrect result for ", layout, " ", op)
        actual <- NULL
        ms <- numeric(reps)
        for (k in seq_len(reps)) {
            start <- now()
            result <- fn()
            ms[k] <- (now() - start) / 1e6
            result <- NULL
        }
        cat(paste(c(layout, n, p, op, sprintf("%.17g", sum(ref)), sprintf("%.6f", ms)),
                  collapse = "\t"), "\n", sep = "")
    }

    measure("score", function() crossprod(X, u), crossprod(M, u))
    measure("sums", function() colSums(X), colSums(M))
    for (label in c("signed", "negative")) {
        weight <- if (label == "signed") w else neg
        G <- crossprod(M, M * weight)
        measure(paste0(label, "_gram"), function() crossprod(X, X * weight), G)
        if (compiled) measure(paste0(label, "_prepared"), function() prepared(w = weight)$value, G)
    }
    measure("score3", function() crossprod(S, u), crossprod(A, u))
    measure("signed_gram3", function() crossprod(S, S * w), crossprod(A, A * w))
    measure("predict1", function() X %*% b, M %*% b)
    measure("predict8", function() X %*% B, M %*% B)
    if (compiled) for (label in c("int", "double")) {
        response <- if (label == "int") y else as.double(y)
        step <- bind(owner, fixed = list(u = response))
        measure(paste0("fixed_", label), function() step()$value, crossprod(M, y))
    }

    ## Form the reference only on the sample, but time every row.
    V <- tcrossprod(B) + diag(p)
    V3 <- V[j, j]
    rows <- (0:512 * (n - 1L)) %/% 512L + 1L
    sample <- M[rows, ]
    ref <- rowSums((sample %*% V) * sample)
    narrow <- sample[, j]
    ref3 <- rowSums((narrow %*% V3) * narrow)
    measure("quad_raw", function() quadratic_diagonal(M, V), ref, rows)
    measure("quad", function() quadratic_diagonal(X, V), ref, rows)
    measure("quad3", function() quadratic_diagonal(S, V3), ref3, rows)
}

for (layout in c("dense", "mixed", "interaction")) bench(layout)
