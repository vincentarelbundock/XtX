# Compare one R installation per process. REVISION labels the output.
# Time execution including SQL construction and retrieval, excluding binding.
options(xtx.threads = 4L)
library(XtX)
run <- function() {
    con <- DBI::dbConnect(duckdb::duckdb())
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    DBI::dbExecute(con, "SET threads = 4")
    i <- seq_len(200000L)
    d <- data.frame(x = sin(i / 37), z = cos(i / 11), u = sin(i / 51),
                    w = cos(i / 29) - 0.1, g = i %% 3000L)
    DBI::dbWriteTable(con, "obs", d)
    X <- design_matrix(~ x + z, con, table = "obs")
    M <- model.matrix(~ x + z, d)
    products <- function(X, u, w) list(g = crossprod(X, u), H = crossprod(X, X * w))
    finish <- function(g) list(meat = crossprod(g))
    bind <- design_compile(products, fixed = c("u", "w"), coefficients = NULL)
    fixed <- list(u = "u", w = "w")
    step <- bind(X, fixed = fixed)
    outer <- bind(X, fixed = fixed, by = "g", then = finish)
    score <- crossprod(M, d$u)
    gram <- crossprod(M, M * d$w)
    meat <- crossprod(rowsum(M * d$u, d$g))
    measure <- function(label, f, reference) {
        got <- f()
        error <- max(abs(unlist(got) - reference) / (1 + abs(reference)))
        stopifnot(length(unlist(got)) == length(reference), error < 1e-10)
        ms <- replicate(11, {
            start <- Sys.time()
            result <- f()
            1000 * as.numeric(difftime(Sys.time(), start, units = "secs"))
        })
        cat(paste(Sys.getenv("REVISION"), label, median(ms), error,
                  paste(ms, collapse = ","), sep = "\t"), "\n", sep = "")
    }
    measure("score", function() step(outputs = "g"), c(score))
    measure("score_and_gram", function() step(), c(score, gram))
    measure("cluster_meat", function() outer(), c(meat))
}
run()
